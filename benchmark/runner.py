"""Sandboxed execution of a (possibly untrusted) benchmark solver.

``verify.py`` imports and runs ``solver.py`` in-process. That is fine for the
vetted pipeline solvers, but the one-shot baseline runs *untrusted*
LLM-generated code that may hang, allocate without bound, spin forever, or import
libraries the pipeline solvers are forbidden (scipy, etc.) -- which would also be
an unfair numerical advantage (``scipy.linalg.expm`` would trivialise the
log-Heston / multichannel moment problems). This module runs a solver in a fresh
subprocess with:

  * a wall-clock timeout -- the hard guarantee that a runaway is killed;
  * a best-effort address-space / CPU rlimit -- reliable on Linux, commonly
    ignored on macOS;
  * a resident-set watchdog, which is what actually bounds memory-blowing code on
    macOS: the parent samples the child's whole process tree four times a second
    and kills it at the same ``mem_mb`` the rlimit declares, so an allocation the
    rlimit lets through fails as ``oom`` in a second instead of swapping for the
    full wall-clock budget. The ceiling is shared with the kernel's sandbox
    (``verifylib.kernel.sandbox.supervise``), since a solver graded under one
    ceiling and evaluated under another is not being told the truth about where it
    fits;
  * an import blocker enforcing the same "numpy + Python stdlib only" rule the
    pipeline solvers follow, plus a few never-needed network / subprocess modules.

Only numeric arrays / scalars cross the process boundary (never a pickled solver
object): the child extracts exactly the fields the solver contract promises and
writes them to an ``.npz`` + a ``.meta.json`` sidecar, so the parent scores the
same data whether it ran inline or sandboxed. "Exactly the fields" is a claim the
two paths' verdicts depend on, so it is pinned by a test rather than trusted:
``grid``, ``fields`` / ``numerical_solution``, ``t_final`` for a PDE,
``terminal_paths`` / ``empirical_mean`` / ``empirical_variance`` for an SDE, and
``functionals`` for either -- the whole set ``verify.py`` and ``verifylib.audit``
read off a result. Every failure mode -- missing
function, wrong signature, exception, out-of-memory, timeout, a blocked import,
or a return value that does not match the schema -- comes back as a structured
``crashed`` result with a ``reason``. Crucially, non-finite output is *not* a
crash: a NaN/Inf terminal state is a legitimate signal (a stability blow-up), so
it is passed through faithfully for the verifier to judge.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))

# The import blocker enforces *library parity* with the pipeline -- it is the one
# thing that must match, or the numerical comparison is confounded. It is NOT a
# security boundary (dynamically imported / ctypes-loaded code can bypass any
# meta-path finder); safety for untrusted one-shot code comes from the subprocess
# isolation + wall-clock timeout + best-effort rlimits, not from this list.
#
# The pipeline's own import rule is asymmetric by type:
#   * SDE solvers (solver-sde.md): "numpy and Python stdlib -- no scipy".
#   * PDE solvers (solver-pde.md): "numpy, scipy.sparse, scipy.sparse.linalg".
# The one-shot baseline must get the SAME grant, so scipy is denied for SDE and
# allowed for PDE (blocking it for a PDE would hand the pipeline a strictly better
# toolkit -- 38/55 pipeline PDE solvers use scipy.sparse). For PDE we allow *all*
# of scipy rather than partially blocking it: partial blocking is fragile
# (scipy.sparse.linalg pulls in scipy.linalg) and the extra modules are generous to
# the baseline (conservative for the "structure wins" thesis) without trivialising
# the hard PDEs (no scipy one-liner solves a shock, a boundary layer, a Caputo
# derivative, or KS chaos).
#
# Blocked for BOTH types: heavyweight ML / symbolic / dataframe libraries the
# pipeline never uses (a symbolic solver like sympy could also shortcut a derivation
# the benchmark means to test numerically). Network/process modules are deliberately
# NOT blocked: numpy and scipy transitively import ``subprocess`` and ``urllib`` at
# init, so blocking them breaks the scientific stack -- and, per above, this list is
# not the security boundary anyway.
_COMMON_DENY = (
    "pandas", "sklearn", "statsmodels", "sympy", "numba", "cupy",
    "torch", "jax", "jaxlib", "tensorflow", "cvxpy", "networkx",
)


def deny_imports(kind_type):
    """The blocked top-level modules for a problem type. SDE additionally blocks
    scipy (parity with solver-sde.md); PDE allows it (parity with solver-pde.md)."""
    if kind_type == "sde":
        return ("scipy", *_COMMON_DENY)
    return _COMMON_DENY

CRASH_REASONS = (
    "no_solve_fn",     # solver.py missing / has no solve_sde|solve_pde
    "bad_signature",   # function present but does not accept the contract args
    "blocked_import",  # tried to import a denied module (scipy, etc.)
    "oom",             # MemoryError (or rlimit kill)
    "timeout",         # exceeded the wall-clock budget
    "bad_schema",      # returned value missing required keys / not coercible
    "exception",       # any other exception raised while running
)


# --- child process ----------------------------------------------------------


class BlockedImport(ImportError):
    """Raised by the import blocker when denied module is imported."""


def _install_import_blocker(denied):
    """Insert a meta-path finder that refuses the denied top-level modules."""
    denied = set(denied)

    class _Blocker:
        def find_spec(self, fullname, path=None, target=None):
            top = fullname.split(".", 1)[0]
            if top in denied:
                raise BlockedImport(
                    f"import of '{fullname}' is blocked in the benchmark sandbox "
                    f"(numpy + Python stdlib only)")
            return None  # defer to the normal finders

    sys.meta_path.insert(0, _Blocker())


def _apply_rlimits(mem_mb, cpu_s):
    """Best-effort address-space and CPU limits. Silently degrades where the OS
    does not honor a given limit (macOS ignores RLIMIT_AS in practice)."""
    try:
        import resource
    except ImportError:
        return
    if cpu_s:
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_s), int(cpu_s) + 1))
    if mem_mb:
        nbytes = int(mem_mb) * 1024 * 1024
        for name in ("RLIMIT_AS", "RLIMIT_DATA"):
            lim = getattr(resource, name, None)
            if lim is None:
                continue
            try:
                resource.setrlimit(lim, (nbytes, nbytes))
            except (ValueError, OSError):
                continue


def _supervise(proc, timeout_s, mem_mb):
    """Wait for ``proc`` under both ceilings. See ``verifylib.kernel.sandbox.supervise``.

    Imported here, by the same path dance ``_scan_for_leakage`` uses below, for the
    same reason: this module is also executed as a script with ``benchmark/`` as
    ``sys.path[0]``, where the repo root is not importable yet. The direction of the
    dependency is deliberate -- ``benchmark/`` may read ``verifylib/``, never the
    reverse, because ``verifylib/`` is what ships in the plugin.
    """
    repo_root = os.path.dirname(HERE)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from verifylib.kernel.sandbox import supervise

    return supervise(proc, timeout_s, mem_mb)


def _scan_for_leakage(solver_path):
    """The sandbox half of the leakage gate. The import blocker stops a solver
    *importing* the answer key; this stops it reading the files by path, and stops
    a transcribed oracle citing where it came from."""
    repo_root = os.path.dirname(HERE)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from verifylib.leakage import leakage_findings

    with open(solver_path) as fh:
        findings = leakage_findings(fh.read(), path=os.path.basename(solver_path))
    hard = [f.message for f in findings if f.severity == "error"]
    if hard:
        raise BlockedImport("answer-key leakage: " + "; ".join(hard))


def _import_solver(solver_path):
    import importlib.util
    _scan_for_leakage(solver_path)
    spec = importlib.util.spec_from_file_location("_sandbox_solver", solver_path)
    mod = importlib.util.module_from_spec(spec)
    # F8. A module executed from a file and never registered in `sys.modules` has no
    # importable name, so anything that pickles a reference to it -- a top-level
    # function handed to `multiprocessing.Pool`, which is what B07's solver was
    # doing when it crashed -- raises `PicklingError: Can't pickle <function ...>:
    # import of module '_sandbox_solver' failed`. Registering it before
    # `exec_module` is the documented order: the module has to be findable while its
    # own body is still running, because that is when it defines the functions a
    # worker will later import by name.
    #
    # And it stays registered. Removing it in a `finally` would reinstate the bug
    # one call later, when the pool forks and the child looks the name up again.
    sys.modules[spec.name] = mod
    plan_dir = os.path.dirname(solver_path)
    sys.path.insert(0, plan_dir)
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(spec.name, None)   # a module that never finished importing
        raise
    finally:
        sys.path.remove(plan_dir)
    return mod


def _coerce_scalar_or_list(v):
    import numpy as np
    if np.ndim(v) == 0:
        return float(v)
    return [float(x) for x in np.asarray(v, dtype=float).ravel()]


def _coerce_functional(v):
    """Carry one scalar quantity of interest across the boundary without deciding
    its fate.

    ``verify._functional_errs`` distinguishes three outcomes -- a real number, a
    value that is present but is not one (``inconclusive``), and a name that is
    missing altogether (``contract``) -- and that decision is the parent's to make,
    on both execution paths, or the sandboxed and inline verdicts diverge. So the
    rule here is exactly the parent's rule: whatever ``float()`` accepts travels as
    a float (NaN and Inf included -- ``json`` round-trips both, and a non-finite
    functional is a verdict the parent owns), and whatever it refuses travels as its
    repr, which keeps the value present and still non-numeric.
    """
    try:
        return float(v)
    except (TypeError, ValueError):
        return repr(v)


def _crn_increments(payload):
    """Rebuild one CRN level from a seed-and-shape payload (manual §18).

    A byte-for-byte copy of ``verify.crn_increments``, deliberately duplicated: the
    child imports **numpy and the standard library only**, which is what makes the
    sandbox a sandbox, and reaching back into ``verify`` would both break that and
    put the answer key on the child's import path. ``benchmark/tests`` holds the two
    to equality, which is the cheaper way to stop them drifting.
    """
    import numpy as np
    rng = np.random.default_rng(int(payload["seed"]))
    paths, fine = int(payload["num_paths"]), int(payload["Nt_fine"])
    T, agg = float(payload["T"]), max(int(payload["aggregate"]), 1)
    m = int(payload["m"]) if payload.get("m") else None
    tail = (m,) if m else ()
    dW = rng.standard_normal((paths, fine) + tail)
    dW *= np.sqrt(T / fine)
    if agg > 1:
        dW = dW.reshape(paths, -1, agg, *tail).sum(axis=2)
    return dW


def _crn_increments_sub(payload):
    """``(dW, dW_sub)`` -- the child's copy of ``verify.crn_increments_sub`` (H-N1):
    the fine grid aggregated into ``payload["substeps"]`` sub-increments per step, and
    ``dW`` summed over the whole step, which is bit-identical to
    ``_crn_increments(payload)``. The count defaults to ``aggregate``, which is what
    it always was before it became a declarable number."""
    agg = max(int(payload["aggregate"]), 1)
    k = int(payload.get("substeps") or 0) or agg
    if k < 1 or agg % k:
        raise ValueError(f"{k} sub-increments do not divide an aggregate of {agg}")
    fine = _crn_increments(dict(payload, aggregate=1))
    paths, nf = fine.shape[0], fine.shape[1]
    nt = nf // agg
    sub = fine.reshape(paths, nt, k, agg // k, *fine.shape[2:]).sum(axis=3)
    dW = fine.reshape(paths, nt, agg, *fine.shape[2:]).sum(axis=2)
    return dW, sub


def _extract_sde(res):
    """Pull the contract fields out of an SDE solver's return dict.

    Returns (scalars, arrays) or raises ValueError for a schema violation.
    Prefers `terminal_paths`; if the scalar moments are absent but paths are
    present, fills them (so a solver that returned only paths is judged on its
    simulation rather than failed on bookkeeping) -- the multi-D and stability
    verifiers recompute from paths anyway, so this only affects the scalar case
    and keeps the parent's scoring path identical to the inline one."""
    import numpy as np
    if not isinstance(res, dict):
        raise ValueError(f"solve_sde returned {type(res).__name__}, expected dict")
    arrays, scalars = {}, {}
    has_paths = "terminal_paths" in res and res["terminal_paths"] is not None
    if has_paths:
        arrays["terminal_paths"] = np.asarray(res["terminal_paths"], dtype=float)
    for k in ("empirical_mean", "empirical_variance"):
        if k in res and res[k] is not None:
            scalars[k] = _coerce_scalar_or_list(res[k])
    if not has_paths and ("empirical_mean" not in scalars or "empirical_variance" not in scalars):
        raise ValueError("must return `terminal_paths` or both `empirical_mean` "
                         "and `empirical_variance`")
    # Fill missing scalar moments from paths (scalar state only; ddof=1).
    if has_paths:
        tp = arrays["terminal_paths"]
        if tp.ndim == 1:
            scalars.setdefault("empirical_mean", float(tp.mean()))
            scalars.setdefault("empirical_variance", float(tp.var(ddof=1)))
    # The saved path history of a `pathwise` problem (H1). Optional, and silently
    # absent for every other problem: it exists to carry SciML's timeseries `:l2`
    # axis, which is a comparator and never a gate, so a solver that does not return
    # it must lose the axis and nothing else.
    if res.get("path_values") is not None:
        arrays["path_values"] = np.asarray(res["path_values"], dtype=float)
    # A quantity of interest travels on this path too, by exactly the PDE rule. The
    # SDE contract gained one in plan-benchop-slv.md §6 step 5, and a boundary that
    # carried it for one problem type and dropped it for the other is the defect
    # step 2 already had to fix once: a dropped `functionals` does not read as
    # missing data downstream, it reads as a solver that refused the contract.
    _extract_functionals(res, scalars)
    return scalars, arrays


def _extract_functionals(res, scalars):
    """Move ``res["functionals"]`` into ``scalars`` if it is a dict. Shared by both
    result shapes so the two can never drift apart."""
    func = res.get("functionals")
    if isinstance(func, dict):
        scalars["functionals"] = {str(k): _coerce_functional(v) for k, v in func.items()}


def _pde_mode(fn):
    """'N' if solve_pde takes a resolution arg, 'noarg' for legacy solve_pde(),
    else None (unusable signature)."""
    sig = inspect.signature(fn)

    def binds(*a, **k):
        try:
            sig.bind(*a, **k)
            return True
        except TypeError:
            return False

    if binds(N=1) or binds(1):
        return "N"
    if binds():
        return "noarg"
    return None


def _extract_pde(res):
    """Pull the contract fields out of a PDE solver's return dict.

    A scalar problem returns ``numerical_solution`` (one array); a multi-field
    (systems) problem returns ``fields`` (a dict of named field arrays). Either is
    accepted, plus the ``grid`` (an ordered dict of 1-D axis arrays, for any number
    of spatial dimensions) and ``t_final``. Only numeric arrays cross the process
    boundary, so each field / axis is dumped under a namespaced key that the parent
    reconstructs."""
    import numpy as np
    if not isinstance(res, dict):
        raise ValueError(f"solve_pde returned {type(res).__name__}, expected dict")
    grid = res.get("grid")
    if not isinstance(grid, dict) or not grid:
        raise ValueError("must return `grid` as a non-empty dict of axis arrays")

    # Both shapes are carried when a solver returns both, which many do: `fields`
    # is the systems contract and `numerical_solution` the scalar one, and a solver
    # that fills in each costs nothing. Keeping only `fields` -- as this did until
    # 2026-10-17 -- silently drops the key a *scalar* problem is scored on, and
    # `_field_num` then raises KeyError and the verdict is `inconclusive` for a
    # solver that is in fact correct. Measured over the 34 solved workspaces: 5 of
    # them (wave_1d, laplace_2d, anisotropic_diffusion, and both Cahn-Hilliards)
    # passed 10/10 inline and came back inconclusive sandboxed, every one for this
    # reason. The boundary transports; the parent decides which shape it wants.
    arrays, field_keys = {}, []
    fields = res.get("fields")
    if isinstance(fields, dict) and fields:
        for name, arr in fields.items():
            arrays[f"field__{name}"] = np.asarray(arr, dtype=float)
            field_keys.append(name)
    has_scalar = "numerical_solution" in res
    if has_scalar:
        arrays["numerical_solution"] = np.asarray(res["numerical_solution"], dtype=float)
    if not field_keys and not has_scalar:
        raise ValueError("must return `numerical_solution` (scalar) or `fields` (systems)")

    grid_keys = []
    for key, axis in grid.items():
        if np.ndim(axis) == 1:
            arrays[f"grid__{key}"] = np.asarray(axis, dtype=float)
            grid_keys.append(key)
    if not grid_keys:
        raise ValueError("`grid` has no 1-D axis arrays")
    scalars = {"grid_keys": grid_keys, "field_keys": field_keys}
    tf = res.get("t_final")
    scalars["t_final"] = None if tf is None else float(tf)
    # The quantity of interest for a functional-scored problem (an eigenvalue, an
    # option price). Without this the sandbox dropped it and the parent failed the
    # solver for not returning what it had in fact returned -- measured 2026-10-17
    # on `pde_schrodinger_eigen_2d`, where both archived C0 baselines returned
    # `lambda_1` and both were recorded `contract` / FAIL. Only a dict is carried:
    # anything else is not the contract, and the parent calls that `contract` too.
    _extract_functionals(res, scalars)
    return scalars, arrays


def _timed(fn, *args, **kwargs):
    """Call ``fn`` and return ``(result, seconds)``.

    The clock covers the solve and nothing else: it starts after the solver module
    has been imported and its signature probed, so interpreter startup, the numpy
    import and the solver's own module-level code all fall outside it. That is
    exactly the difference between this number and ``run_solver``'s ``wall_s``,
    which is what makes the pair readable as (solve, harness overhead) instead of
    one opaque total -- and what makes a work-precision diagram measure the scheme
    rather than the process. ``perf_counter`` rather than ``monotonic``: the same
    monotonicity guarantee at finer resolution, and a coarse grid can solve in well
    under a millisecond.

    Rounded to the microsecond, not the previous tenth of a millisecond: the coarse
    end of a work-precision ladder (step 3) really does solve in tens of
    microseconds, and 4 decimals recorded those as ``0.0`` -- a time that cannot be
    plotted on a log axis and reads as "instant" rather than "below the clock's
    recorded resolution". 6 decimals is still far above ``perf_counter``'s own
    resolution, so nothing here claims precision the clock does not have.
    """
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    return res, round(time.perf_counter() - t0, 6)


def _child_main(spec_path):
    """Runs in the subprocess: import the solver, call it, dump results."""
    with open(spec_path) as fh:
        spec = json.load(fh)
    out_base = spec["out_base"]
    meta = {"status": "crashed", "reason": "exception", "error": None,
            "traceback": None, "scalars": {}, "array_keys": [], "run_meta": {}}

    _install_import_blocker(spec.get("deny_imports") or _COMMON_DENY)
    _apply_rlimits(spec.get("mem_mb"), spec.get("cpu_s"))

    try:
        import numpy as np  # noqa: F401  (also surfaces a broken env early)

        fn_name = "solve_sde" if spec["kind_type"] == "sde" else "solve_pde"
        try:
            mod = _import_solver(spec["solver_path"])
        except BlockedImport as exc:
            meta.update(reason="blocked_import", error=str(exc))
            _write_meta(out_base, meta)
            return 3
        if not hasattr(mod, fn_name):
            meta.update(reason="no_solve_fn", error=f"solver.py has no {fn_name}()")
            _write_meta(out_base, meta)
            return 3

        fn = getattr(mod, fn_name)
        call = spec.get("call", {})

        if spec["kind_type"] == "pde":
            # Contract is solve_pde(N); legacy solve_pde() is accepted (single-grid).
            mode = _pde_mode(fn)
            if mode is None:
                meta.update(reason="bad_signature",
                            error="solve_pde is neither solve_pde(N) nor solve_pde()")
                _write_meta(out_base, meta)
                return 3
            N = call.get("N")
            if mode == "N":
                try:
                    res, solve_s = _timed(fn, N=N)
                except TypeError:
                    res, solve_s = _timed(fn, N)
                accepted = True
            else:
                res, solve_s = _timed(fn)
                accepted = False
            scalars, arrays = _extract_pde(res)
            meta["run_meta"] = {"N": N, "accepted_resolution": accepted,
                                "solve_s": solve_s}
        else:
            # The supplied Brownian increments are rebuilt here rather than shipped:
            # the finest level of a ladder is large, and a seed crosses the boundary
            # for free. Identical to the parent's reconstruction from the identical
            # payload, which is what lets the harness evaluate its own truth on the
            # very path the solver was handed.
            if spec.get("crn"):
                if spec["crn"].get("substeps"):
                    call["dW"], call["dW_sub"] = _crn_increments_sub(spec["crn"])
                else:
                    call["dW"] = _crn_increments(spec["crn"])
            # Distinguish a wrong signature from an internal error.
            try:
                inspect.signature(fn).bind(**call)
            except TypeError as exc:
                meta.update(reason="bad_signature", error=f"{fn_name}{tuple(call)}: {exc}")
                _write_meta(out_base, meta)
                return 3
            res, solve_s = _timed(fn, **call)
            scalars, arrays = _extract_sde(res)
            meta["run_meta"] = {"num_paths": int(call["num_paths"]),
                                "dt": float(call["dt"]), "T": float(call["T"]),
                                "seed": int(call["seed"]), "solve_s": solve_s}
            if spec.get("crn"):
                meta["run_meta"]["crn"] = {
                    k: spec["crn"][k] for k in ("seed", "Nt_fine", "aggregate", "m")}
                # The sub-increment count, where there is one: it is a number the
                # statement promises the solver, and a record that does not carry it
                # cannot show which number was handed over.
                if spec["crn"].get("substeps"):
                    meta["run_meta"]["crn"]["substeps"] = int(spec["crn"]["substeps"])

        np.savez(out_base + ".npz", **arrays)
        meta.update(status="ok", reason=None, scalars=scalars,
                    array_keys=list(arrays.keys()))
        _write_meta(out_base, meta)
        return 0

    except BlockedImport as exc:
        meta.update(reason="blocked_import", error=str(exc),
                    traceback=traceback.format_exc())
    except MemoryError as exc:
        meta.update(reason="oom", error=str(exc))
    except ValueError as exc:
        # Raised by the _extract_* schema validators.
        meta.update(reason="bad_schema", error=str(exc),
                    traceback=traceback.format_exc())
    except BaseException as exc:  # noqa: BLE001 -- report everything as a crash
        meta.update(reason="exception", error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc())
    _write_meta(out_base, meta)
    return 3


def _write_meta(out_base, meta):
    with open(out_base + ".meta.json", "w") as fh:
        json.dump(meta, fh)


# --- parent API -------------------------------------------------------------


def run_solver(plan_dir, problem, timeout_s=120, mem_mb=4096, scratch_dir=None, pde_N=None,
               sde_num_paths=None, sde_dt=None, sde_crn=None, sde_seed=None):
    """Run ``plan_dir/solver.py`` in a sandboxed subprocess.

    Returns a dict:
        {"status": "ok",      "result": <dict>, "run_meta": <dict>,
         "wall_s": ..., "solve_s": ...}
        {"status": "crashed", "reason": <str>,  "error": <str>,     "wall_s": ...}
    ``result`` mirrors the fields the solver contract promises (``terminal_paths``
    / ``empirical_mean`` / ``empirical_variance`` for SDE; ``numerical_solution``
    / ``grid`` / ``t_final`` for PDE), so it can be handed straight to verify.py's
    scoring functions.

    Two clocks come back, and they measure different things. ``wall_s`` is the whole
    subprocess -- interpreter startup, the numpy/scipy import, the solver module's
    top-level code and the solve -- which is the number that must bound a runaway,
    and is the one the timeout is applied to. ``solve_s`` (also carried in
    ``run_meta``) is the ``solve_pde`` / ``solve_sde`` call alone, measured in the
    child. Their difference is the harness's own overhead, which on a fast problem
    is most of ``wall_s`` and would otherwise swamp an error-vs-time comparison.
    ``solve_s`` is absent on a crash, since there is no completed solve to time.

    ``sde_crn`` is a ``pathwise`` problem's increment payload: a seed and a shape
    (``verify.sde_pathwise_crn``), from which the child rebuilds the ``dW`` the
    contract's §18 extension promises. It is the one argument that changes what the
    solver is *given* rather than how much of it, and it is passed only for the route
    that grades a path -- every other problem's call is unchanged, which is what keeps
    the existing suites' records comparable.

    ``pde_N`` / ``sde_num_paths`` / ``sde_dt`` override the configuration the problem
    declares. The graded call never passes them -- it is the problem's own
    resolution, or ``2 * grid_N`` for the order check -- so they exist for the
    work-precision sweep, which re-solves the same problem at other points on the
    cost axis (plan-benchop-slv.md §6, step 3).

    ``sde_seed`` overrides the sample, and is the exact mirror image: the
    work-precision sweep moves the work and must hold the seed, so the curve measures
    only cost; the **seed study** (``verify.sde_seed_study``) moves the seed and must
    hold the work, so its spread measures only sampling. Each is sound because it
    varies one axis, and passing both at once would measure neither -- which is why
    the seed stayed un-overridable until there was a caller that holds everything
    else fixed. Nothing in the graded path passes it.
    """
    import uuid

    import numpy as np

    # Absolute, because the child is launched with ``cwd=HERE`` (benchmark/) while
    # the parent may have been called from anywhere: a relative ``plan_dir`` that
    # imports fine inline resolves against the wrong directory in the child. The
    # plan's own directory goes on the child's ``sys.path`` from this same string,
    # so absolutising here fixes sibling imports too.
    solver_path = os.path.abspath(os.path.join(plan_dir, "solver.py"))
    if not os.path.exists(solver_path):
        return {"status": "crashed", "reason": "no_solve_fn",
                "error": f"no solver.py in {plan_dir}", "wall_s": 0.0}

    scratch_dir = scratch_dir or os.environ.get("TMPDIR", "/tmp")
    os.makedirs(scratch_dir, exist_ok=True)
    out_base = os.path.join(scratch_dir, f"sandbox_{uuid.uuid4().hex}")
    spec = {
        "solver_path": solver_path,
        "kind_type": problem["type"],
        "out_base": out_base,
        "deny_imports": list(deny_imports(problem["type"])),
        "mem_mb": mem_mb,
        "cpu_s": int(timeout_s) + 5,
    }
    if problem["type"] == "sde":
        import verify as _V  # local import to avoid a cycle at module load
        # `is None`, not falsity: a sweep level of 0 paths or dt=0 is a caller bug and
        # must reach the solver as itself rather than be silently replaced by the
        # graded configuration, which would record a wrong level against a real time.
        npaths = problem["num_paths"] if sde_num_paths is None else sde_num_paths
        dt = _V.sde_verify_dt(problem) if sde_dt is None else sde_dt
        seed = problem["seed"] if sde_seed is None else sde_seed
        spec["call"] = {"num_paths": int(npaths), "dt": float(dt),
                        "T": float(problem["T"]), "seed": int(seed)}
        if sde_crn is not None:
            spec["crn"] = dict(sde_crn)
    else:
        spec["call"] = {"N": pde_N}

    spec_path = out_base + ".spec.json"
    with open(spec_path, "w") as fh:
        json.dump(spec, fh)

    cmd = [sys.executable, os.path.abspath(__file__), "--child", spec_path]
    t0 = time.monotonic()
    stderr_tail = ""
    err_path = out_base + ".err"
    # The resident-set watchdog, shared with the kernel's sandbox rather than
    # written twice (`verifylib/kernel/sandbox.py`; the dependency runs this way
    # round already -- `_scan_for_leakage` imports `verifylib.leakage`). This is the
    # side the docstring's own caveat was about: "on macOS the address-space limit
    # is commonly ignored, so the wall-clock timeout is what actually bounds
    # memory-blowing code there". A wall clock does not bound memory. It bounds how
    # long the machine spends swapping before the run is recorded as a timeout,
    # which is why a 16 GB allocation on `sde_heston_call_feller` looked like a slow
    # solver instead of one that could not run at the graded size.
    #
    # stderr goes to a file, not a pipe: the parent polls now instead of waiting in
    # one call, and an undrained pipe would deadlock a solver that writes enough to
    # fill it.
    with open(err_path, "w") as errfh:
        proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.DEVNULL,
                                stderr=errfh, text=True)
        # The third element is the supervisor's own sampling CPU, which the kernel
        # subtracts from its `cpu_s`. Nothing here reads CPU -- `wall_s` and
        # `solve_s` are the two clocks this module reports -- so it is dropped.
        verdict, watchdog_peak, _sampling_cpu = _supervise(proc, timeout_s, mem_mb)
    with contextlib.suppress(OSError), open(err_path, errors="replace") as fh:
        stderr_tail = fh.read()[-2000:]
    timed_out = verdict == "timeout"
    wall = round(time.monotonic() - t0, 2)

    meta_path = out_base + ".meta.json"
    npz_path = out_base + ".npz"
    try:
        if verdict == "oom":
            return {"status": "crashed", "reason": "oom",
                    "error": (f"solver's resident set reached {watchdog_peak:.0f} MB "
                              f"against a {mem_mb} MB ceiling and it was killed at "
                              f"{wall}s (sampled resident set, not the rlimit -- "
                              f"the rlimit is not enforced on macOS)"),
                    "wall_s": wall,
                    # `sampled_peak_mem_mb`, not `peak_mem_mb`: parent-side sampling
                    # must not reach the drivers' `mem_fraction_used`, which is a
                    # scoring input fed by the child's own `getrusage`.
                    "sampled_peak_mem_mb": round(watchdog_peak, 1)}
        if timed_out:
            return {"status": "crashed", "reason": "timeout",
                    "error": f"solver exceeded {timeout_s}s wall-clock budget",
                    "wall_s": wall,
                    "sampled_peak_mem_mb": (round(watchdog_peak, 1)
                                            if watchdog_peak is not None else None)}
        if not os.path.exists(meta_path):
            reason = "oom" if "MemoryError" in stderr_tail else "exception"
            return {"status": "crashed", "reason": reason,
                    "error": f"child exited without writing results; stderr:\n{stderr_tail}",
                    "wall_s": wall}
        with open(meta_path) as fh:
            meta = json.load(fh)
        if meta.get("status") != "ok":
            return {"status": "crashed", "reason": meta.get("reason", "exception"),
                    "error": meta.get("error"), "wall_s": wall}

        arrays = {}
        if meta.get("array_keys"):
            with np.load(npz_path) as npz:
                arrays = {k: npz[k] for k in meta["array_keys"]}
        result = _reconstruct(problem["type"], meta["scalars"], arrays)
        run_meta = meta.get("run_meta", {})
        return {"status": "ok", "result": result, "run_meta": run_meta, "wall_s": wall,
                "solve_s": run_meta.get("solve_s"),
                "accepted_resolution": run_meta.get("accepted_resolution")}
    finally:
        for p in (spec_path, meta_path, npz_path, err_path):
            with contextlib.suppress(OSError):
                os.remove(p)


def _reconstruct(kind_type, scalars, arrays):
    """Rebuild a solver-style result dict from the dumped scalars + arrays."""
    if kind_type == "sde":
        result = {}
        if "terminal_paths" in arrays:
            result["terminal_paths"] = arrays["terminal_paths"]
        if "path_values" in arrays:
            result["path_values"] = arrays["path_values"]
        for k in ("empirical_mean", "empirical_variance"):
            if k in scalars:
                result[k] = scalars[k]
        if "functionals" in scalars:
            result["functionals"] = scalars["functionals"]
        return result
    grid = {k: arrays[f"grid__{k}"] for k in scalars.get("grid_keys", [])}
    out = {"grid": grid, "t_final": scalars.get("t_final")}
    if "functionals" in scalars:
        out["functionals"] = scalars["functionals"]
    field_keys = scalars.get("field_keys") or []
    if field_keys:
        out["fields"] = {k: arrays[f"field__{k}"] for k in field_keys}
    if "numerical_solution" in arrays:
        out["numerical_solution"] = arrays["numerical_solution"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Sandboxed solver execution (child entrypoint).")
    ap.add_argument("--child", metavar="SPEC", help="internal: run as the sandbox child")
    args = ap.parse_args(argv)
    if args.child:
        sys.exit(_child_main(args.child))
    ap.error("runner.py is a library; the parent API is run_solver(). "
             "The --child flag is used internally by that API.")


if __name__ == "__main__":
    main()
