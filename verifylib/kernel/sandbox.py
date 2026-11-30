#!/usr/bin/env python3
"""Run a plan's ``solver.py`` in a subprocess, speaking the whole solver contract.

The kernel imports and executes solver code up a three-level ladder -- in 3-D the
top level is 32x the base -- so it runs behind the same isolation
``benchmark/runner.py`` gives the one-shot baseline: a wall-clock timeout, a
best-effort address-space/CPU rlimit, a resident-set watchdog that enforces the
same ceiling where the rlimit does not (``supervise``, which ``runner.py`` now
imports from here), an import policy matching what the solver agents are allowed,
and a leakage scan before import. A hung top-level solve
otherwise burns the whole turn budget with nothing to show for it, which is the
measured failure the guardrails work already hit once with an unbounded Stop hook.

**Why this is not ``benchmark/runner.py`` itself**, which plan §2b assumed it could
be. Three reasons, each independently sufficient:

* ``runner.py`` calls ``solve_pde(N)`` and nothing else. It has no way to pass
  ``override`` -- so MMS, degenerate limits, temporal isolation and
  translation-invariance, four of the five things the kernel exists to run, are
  all unreachable through it.
* It extracts ``numerical_solution`` / ``fields`` / ``grid`` / ``t_final`` and
  drops everything else, including ``invariant_trace``, ``snapshots``,
  ``path_integrals`` and ``functionals`` -- respectively D2's trace invariants,
  D1's time term, Dynkin, and a declared scalar quantity of interest.
* It lives in ``benchmark/``, which does not ship with the plugin. On a user's own
  problem ``${CLAUDE_PLUGIN_ROOT}`` holds ``verifylib/`` and nothing else, so a
  kernel that imports it works in this repo and nowhere else.

The isolation *properties* are what §2b is actually asking for, and they are
reproduced here rather than imported. ``benchmark/`` is untouched, per §8d.

**Callables cannot cross a process boundary**, so ``override``'s ``ic`` / ``source``
/ ``bc`` are sent as the spec expressions they are built from and rebuilt in the
child -- which is what they already are: ``mms_probe.exact``,
``mms_probe.source``, ``degenerate_limit.exact``. An override that is genuinely an
array (a shifted initial condition, for translation invariance) travels through the
same ``.npz`` the results come back in.
"""

from __future__ import annotations

import os
import sys

# Same trap cli.py documents: run as a script, sys.path[0] is this directory, and
# the package directory above it holds operator.py, which shadows the stdlib
# `operator` module for the whole interpreter the moment anything imports
# functools. Drop it and add the repo root before importing anything else.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if __name__ == "__main__":
    sys.path[:] = [p for p in sys.path
                   if os.path.abspath(p or ".") not in (_HERE, os.path.dirname(_HERE))]
    sys.path.insert(0, _ROOT)

import contextlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import uuid  # noqa: E402

#: Wall-clock budget for one solve. The ladder's top level dominates everything
#: else, so this is deliberately generous -- it is the guarantee that a runaway
#: dies, not a performance target.
DEFAULT_TIMEOUT_S = 300

#: Address-space ceiling for one solve, and it is **the grader's ceiling, not a
#: generous one**. `benchmark/run.py` verifies every solver under `mem_mb: 4096`; the
#: kernel sat at 8192, so there was a band in which a plan passed its own evaluation
#: and could not run where it was graded, and nothing in the kernel's output hinted
#: at it.
#:
#: Measured on `sde_heston_call_feller` (B03, Sonnet, 2026-10-31): the winning plan
#: pre-allocated its whole noise block as `(num_paths, Nt, 2)`. At the spec's declared
#: 500k paths that is 4.0 GB -- inside 8192, so the kernel scored it 3 with
#: `solve_time_s: 49.7` -- and at the 2M paths the problem is graded on it is 16 GB,
#: where the harness spent its entire 300 s budget thrashing and returned `crashed`.
#: The plan's own `__main__` ran at 500k too, so no one involved ever saw it.
#:
#: Lowering this cannot fail a solver the grader would have accepted, which is the
#: direction that makes it safe to change: anything that fits in the harness fits
#: here. It does newly fail solvers that were passing the kernel and failing the
#: harness, which is the point -- the finding arrives as `reason: "oom"` from the
#: plan's own evaluation, where the solver agent can act on it.
DEFAULT_MEM_MB = 4096

#: How often the parent samples the child's resident set, in seconds.
#:
#: `DEFAULT_MEM_MB` above is set through `RLIMIT_AS`/`RLIMIT_DATA`, and **on Darwin
#: neither is enforced** for the allocations numpy makes -- the comment at
#: `_crn_increments` records the measurement: `sde_sabr_cev_call_i`'s finest ladder
#: level asked for 5.12 GB on a 17.2 GB machine and nothing failed fast. It swapped,
#: took the entire 300 s budget, returned `unavailable`, and made every *other*
#: process on the machine slow for the duration. That is the failure this samples
#: for: a declared ceiling that only Linux honours is not a ceiling, and the
#: observed symptom is the machine freezing rather than the solve failing.
#:
#: Four samples a second is a `ps` call each. That is cheap in wall time and *not*
#: cheap in CPU relative to a cheap solve -- measured here 2026-11-28, 12 calls cost
#: 0.175 CPU seconds, against the 0.114 s a 3 s sleeping solver spends on its own
#: interpreter and numpy import. Hence `supervise` returning its own cost and `run`
#: subtracting it: left in, the sampling would have been 60% of the recorded cost of
#: a solve that did nothing, and `cost` is a ranking axis. It is also why this is
#: 0.25 and not 0.05.
#:
#: What the interval buys is a bound on the *overshoot*, roughly the allocation rate
#: times the interval: a solver filling memory at ~6 GB/s (a `np.ones` loop, measured)
#: crosses a 64 MB ceiling and is first seen at ~1.5 GB. So the ceiling is not a
#: hard wall, and this does not claim to be one -- it converts a 300-second swap
#: into a sub-second spike, which is the difference between a machine that freezes
#: and a solve that fails.
#:
#: What this is *not*: a replacement for the child's own `_self_peak_mb`. A sampled
#: high-water mark can miss a spike between two polls, so the number reported on a
#: successful run is still the child's `getrusage`, and the watchdog's figure is
#: reported only where the child never got to write one -- under its own key,
#: `sampled_peak_mem_mb`, and **not** under `peak_mem_mb`. That separation is
#: load-bearing rather than tidy: `peak_mem_mb` is what the two drivers accumulate
#: into `mem_fraction_used`, which is a scoring input (`score.py`'s memory cap), and
#: they read it off crashed runs as well as completed ones. Writing a sampled figure
#: there would have changed what that cap fires on without anyone registering the
#: change -- an oom-killed run would newly cap itself at 4 by a number measured from
#: outside the process. The diagnosis is in the error string, where it is read by a
#: human and a solver agent rather than by an axis.
RSS_POLL_S = 0.25

#: Library parity with the solver agents, so the kernel measures the same code the
#: pipeline runs. ``solver-pde.md`` grants numpy + scipy.sparse; ``solver-sde.md``
#: grants numpy only. This is not a security boundary (ctypes bypasses any
#: meta-path finder) -- isolation comes from the subprocess and the timeout.
_COMMON_DENY = ("pandas", "sklearn", "statsmodels", "sympy", "numba", "cupy",
                "torch", "jax", "jaxlib", "tensorflow", "cvxpy", "networkx")

CRASH_REASONS = ("no_solve_fn", "bad_signature", "blocked_import", "oom", "timeout",
                 "bad_schema", "exception", "leakage")


def deny_imports(kind):
    return ("scipy", *_COMMON_DENY) if kind == "sde" else _COMMON_DENY


# --- child ------------------------------------------------------------------

class BlockedImport(ImportError):
    pass


def _install_import_blocker(denied):
    denied = set(denied)

    class _Blocker:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".", 1)[0] in denied:
                raise BlockedImport(f"import of {fullname!r} is blocked in the kernel sandbox")
            return None

    sys.meta_path.insert(0, _Blocker())


def _apply_rlimits(mem_mb, cpu_s):
    try:
        import resource
    except ImportError:
        return
    if cpu_s:
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_s), int(cpu_s) + 1))
    if mem_mb:
        for name in ("RLIMIT_AS", "RLIMIT_DATA"):
            limit = getattr(resource, name, None)
            if limit is not None:
                with contextlib.suppress(ValueError, OSError):
                    resource.setrlimit(limit, (int(mem_mb) * 1024 * 1024,) * 2)


def _import_solver(path):
    import importlib.util
    # The plan directory goes on sys.path so a solver may import a helper module
    # beside it -- which is what the generated evaluate.py used to give for free by
    # running from inside that directory.
    directory = os.path.dirname(os.path.abspath(path))
    if directory not in sys.path:
        sys.path.insert(0, directory)
    spec = importlib.util.spec_from_file_location("plan_solver", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["plan_solver"] = module
    spec.loader.exec_module(module)
    return module


def _make_field_fn(payload, arrays):
    """Rebuild one ``override`` callable in the child."""
    import numpy as np

    from verifylib.operator import coord_aliases, evaluate

    if payload is None:
        return None
    if payload["kind"] == "array":
        value = arrays[payload["key"]]
        return lambda *_args, **_kw: value
    exprs, params = payload["exprs"], payload.get("params") or {}
    axes = payload["spatial_variables"]
    # A similarity solution states its data at t0, not at 0, and a backward
    # parabolic problem states it at maturity. `fixed_t` pins the evaluation time
    # for an initial condition; a source or a BC is a function of t and leaves it
    # unset.
    fixed_t = payload.get("fixed_t")

    def fn(coords, t=None):
        grids = coords if isinstance(coords, (tuple, list)) else (coords,)
        names = coord_aliases(dict(zip(axes, grids, strict=False)))
        ones = np.ones_like(np.asarray(grids[0], dtype=float))
        when = fixed_t if fixed_t is not None else (0.0 if t is None else t)
        ns = {**params, **names, "t": float(when)}
        out = {k: np.asarray(evaluate(e, ns), dtype=float) * ones for k, e in exprs.items()}
        return out if payload.get("multi") else next(iter(out.values()))

    return fn


def _build_override(payload, arrays):
    if not payload:
        return None
    override = {}
    for key in ("ic", "source", "bc"):
        fn = _make_field_fn(payload.get(key), arrays)
        if fn is not None:
            override[key] = (lambda coords, _f=fn: _f(coords)) if key == "ic" else fn
    if payload.get("params"):
        override["params"] = payload["params"]
    if payload.get("dt_factor") is not None:
        override["dt_factor"] = float(payload["dt_factor"])
    return override or None


#: How much of one CRN level to hold at a time, in bytes, while it is being built.
#:
#: Not a correctness knob -- any value gives bit-identical increments -- so it is set
#: for the allocator rather than for the mathematics: large enough that the per-block
#: Python overhead is lost against the draw (a 256 MB block of float64 normals is
#: ~32M values, tens of milliseconds of numpy), small enough that a coarse level
#: never has the fine array resident. The finest level still has to return its whole
#: array, because the solver is handed all of it at once; what this bounds is the
#: *extra* copy on top of it.
CRN_BLOCK_BYTES = 256 * 1024 ** 2


def _crn_increments_sub(crn):
    """``(dW, dW_sub)`` for one level of a ladder the spec gave sub-increments.

    ``dW_sub`` has shape ``(paths, Nt, aggregate[, m])``: for each of the level's
    ``Nt`` steps, the ``aggregate`` fine increments of the shared Brownian path
    that make it up, each scaled by the square root of the fine sub-step. ``dW`` is
    their sum over that axis, so the two are one path at two resolutions -- the
    same contract the harness's ``crn_increments_sub`` states to the solver.

    Drawn as one array rather than in path blocks: the solver is handed the whole
    fine grid, so blocking would save nothing, and the parent caps its size
    (``crn.SUB_INCREMENT_MAX_BYTES``) before the payload is sent.
    """
    import numpy as np
    rng = np.random.default_rng(int(crn["seed"]))
    paths, fine, T = int(crn["num_paths"]), int(crn["Nt_fine"]), float(crn["T"])
    m = int(crn["m"]) if crn.get("m") else None
    tail = (m,) if m else ()
    aggregate = int(crn["aggregate"])
    if fine % aggregate:
        raise ValueError(f"Nt_fine={fine} is not a multiple of aggregate={aggregate}")
    sub = rng.standard_normal((paths, fine) + tail)
    sub *= np.sqrt(T / fine)
    dW_sub = sub.reshape((paths, fine // aggregate, aggregate) + tail)
    return dW_sub.sum(axis=2), dW_sub


def _crn_increments(crn):
    """Rebuild one level of the §18 CRN ladder from its seed, not from a 160 MB
    array shipped through a file. Deterministic, so the child's increments are the
    coarsening of the same Brownian path every other level saw."""
    import numpy as np
    rng = np.random.default_rng(int(crn["seed"]))
    paths, fine, T = int(crn["num_paths"]), int(crn["Nt_fine"]), float(crn["T"])
    m = int(crn["m"]) if crn.get("m") else None
    tail = (m,) if m else ()
    aggregate = int(crn["aggregate"])
    scale = np.sqrt(T / fine)

    # Built in **path blocks**, not as one array.
    #
    # The ladder's finest level is `num_paths * Nt_fine * m * 8` bytes, and the old
    # form -- `np.sqrt(T / fine) * rng.standard_normal(shape)` -- held it twice at
    # once, because the draw and the scaled product are separate arrays. Measured on
    # `sde_sabr_cev_call_i` (B01, 2026-11-05), whose finest level is 200 000 paths x
    # 1600 steps x 2 channels = 5.12 GB: the three levels took 74 s / 148 s / >300 s
    # on a 17.2 GB machine and the finest tripped the 300 s solver budget, so
    # `dynkin_ok` returned `unavailable` on two of three plans *after* spending the
    # whole budget. `RLIMIT_AS` is not enforced on Darwin, so nothing failed fast --
    # it swapped, which also makes the failure depend on what else is resident.
    #
    # Blocking is exact rather than an approximation of the monolithic draw. Paths
    # are the outermost axis, and `standard_normal` fills C-order, so consuming the
    # stream one path block at a time consumes it in precisely the order one whole
    # draw would. The values are bit-identical; only the high-water mark changes.
    # The aggregation is applied per block, so a coarse level never materialises the
    # fine array at all.
    out_steps, remainder = divmod(fine, max(aggregate, 1))
    if remainder:
        # `ladder_spec` makes `fine` a power-of-two multiple of the level's step
        # count, so this cannot happen from the ladder; a hand-built payload could.
        dW = rng.standard_normal((paths, fine) + tail)
        dW *= scale
        if aggregate > 1:
            dW = dW.reshape(paths, -1, aggregate, *tail).sum(axis=2)
        return dW

    block = max(1, int(CRN_BLOCK_BYTES // (fine * (m or 1) * 8)))
    out = np.empty((paths, out_steps) + tail, dtype=float)
    for lo in range(0, paths, block):
        hi = min(lo + block, paths)
        chunk = rng.standard_normal((hi - lo, fine) + tail)
        chunk *= scale
        if aggregate > 1:
            out[lo:hi] = chunk.reshape(hi - lo, out_steps, aggregate, *tail).sum(axis=2)
        else:
            out[lo:hi] = chunk
        del chunk
    return out


def _generator_nd(item, phi, np, evaluate):
    """``L phi = sum_i f_i d_i phi + 0.5 sum_ij (G G^T)_ij d_ij phi`` on a
    ``(num_paths, d)`` state.

    Only expressions cross the process boundary, so every derivative is a central
    difference -- the scalar branch's reasoning, one dimension up. ``h = 1e-4 * (1 +
    |X|)`` per coordinate balances truncation against cancellation for the second
    derivative at ``eps^(1/4)``.

    The noise dimension never appears: ``G G^T`` is ``d x d`` whatever ``m`` is, so
    ``sde_multichannel_stiff_m13``'s 13 channels cost exactly what 2 cost.
    """
    params = item.get("params") or {}
    drift, matrix = item["drift"], item["diffusion_matrix"]
    d = int(item.get("state_dimension") or len(drift))

    def per_path(out, Y, what):
        """``out`` as ``(M,)``, or a ValueError naming what was wrong.

        Every quantity in ``L phi`` is one number per path: the test function, each
        drift component, each entry of the diffusion matrix. The state here is
        ``(M, d)`` -- unlike the scalar branch, where it is ``(M,)`` -- so an
        expression that *returns its argument* comes back carrying the state's own
        trailing axis.

        At ``d = 1`` that axis is length 1, and `` * np.ones(M)`` or an ``(M,)``
        coefficient then broadcasts ``(M, 1)`` into **(M, M)**. Nothing returned a
        wrong answer: the sum rejects the shape. But it rejects it *after*
        materialising the intermediate, so at 1000 paths you get an instant
        ValueError and at the 200 000 this suite runs you get a **320 GB
        allocation** -- which is the Dynkin check timing out pool-wide on
        `sde_merton_jump_call`, and why that spec carries a workaround
        (`np.reshape(X, (X.shape[0], -1))[:, 0]` in every expression, with a
        `shape_note` explaining it) instead of a bare ``"X"``.

        Both the test function and the coefficients hit it, independently, which is
        why this is one helper rather than a fix at whichever call site was noticed
        first. At ``d > 1`` a vector-valued expression is a real error and is raised
        as one.
        """
        out = np.asarray(out, dtype=float)
        if out.ndim == 0:
            return out * np.ones(len(Y))          # a constant expression
        if out.ndim == 1:
            return out
        if out.ndim == 2 and out.shape[1] == 1:
            return out[:, 0]
        raise ValueError(
            f"{what} must be scalar-valued, one number per path, but it returned "
            f"shape {out.shape} on a state of shape {np.shape(Y)}. A component of a "
            f"multi-dimensional state has to be selected explicitly -- "
            f"'X[:, 0]' rather than 'X'.")

    def ev(expr, X):
        return per_path(evaluate(expr, {**params, "X": X}), X,
                        f"the generator coefficient {expr!r}")

    def scalar_phi(Y):
        return per_path(phi(Y), Y, "a generator test function")

    def generator(X):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        f = np.stack([ev(e, X) for e in drift], axis=1)                    # (M, d)
        G = np.stack([np.stack([ev(e, X) for e in row], axis=1)
                      for row in matrix], axis=1)                          # (M, d, m)
        A = np.einsum("nim,njm->nij", G, G)                                # (M, d, d)
        h = 1e-4 * (1.0 + np.abs(X))
        mid = scalar_phi(X)
        out = np.zeros(len(X), dtype=float)
        steps = []
        for i in range(d):
            step = np.zeros_like(X)
            step[:, i] = h[:, i]
            steps.append(step)
            up, down = scalar_phi(X + step), scalar_phi(X - step)
            out += f[:, i] * (up - down) / (2.0 * h[:, i])
            out += 0.5 * A[:, i, i] * (up - 2.0 * mid + down) / h[:, i] ** 2
        for i in range(d):
            for j in range(i + 1, d):
                mixed = (scalar_phi(X + steps[i] + steps[j])
                         - scalar_phi(X + steps[i] - steps[j])
                         - scalar_phi(X - steps[i] + steps[j])
                         + scalar_phi(X - steps[i] - steps[j]))
                # 0.5 * (A_ij + A_ji) * d_ij, and A is symmetric, so the 0.5 and the
                # double count cancel.
                out += A[:, i, j] * mixed / (4.0 * h[:, i] * h[:, j])
        return out

    return generator


def _dump_pde(res, out):
    import numpy as np
    arrays, scalars = {}, {}
    if not isinstance(res, dict):
        raise ValueError(f"solve_pde returned {type(res).__name__}, not a dict")
    fields = res.get("fields")
    if isinstance(fields, dict) and fields:
        scalars["field_keys"] = list(fields)
        for k, v in fields.items():
            arrays[f"field__{k}"] = np.asarray(v, dtype=float)
    elif res.get("numerical_solution") is not None:
        scalars["field_keys"] = ["u"]
        arrays["field__u"] = np.asarray(res["numerical_solution"], dtype=float)
    else:
        raise ValueError("solve_pde returned neither 'numerical_solution' nor 'fields'")
    grid = res.get("grid")
    if not isinstance(grid, dict) or not grid:
        raise ValueError("solve_pde returned no 'grid'")
    scalars["grid_keys"] = [k for k, v in grid.items() if np.ndim(v) == 1]
    for k in scalars["grid_keys"]:
        arrays[f"grid__{k}"] = np.asarray(grid[k], dtype=float)
    for key in ("t_final", "dt"):
        if res.get(key) is not None:
            scalars[key] = float(res[key])
    trace = res.get("invariant_trace")
    if isinstance(trace, dict):
        scalars["trace_keys"] = list(trace)
        for k, v in trace.items():
            arrays[f"trace__{k}"] = np.asarray(v, dtype=float).ravel()
    _carry_functionals(res, scalars)
    snaps = res.get("snapshots")
    if isinstance(snaps, (list, tuple)) and snaps:
        times, keys = [], []
        for i, snap in enumerate(snaps):
            if (not isinstance(snap, dict) or "fields" not in snap or "t" not in snap
                    or not isinstance(snap["fields"], dict)):
                raise ValueError(f"snapshot {i} must be {{'t': float, 'fields': {{name: "
                                 f"array}}}}; got keys {sorted(snap) if isinstance(snap, dict) else type(snap).__name__}")
            try:
                times.append(float(snap["t"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"snapshot {i}: 't' must be a float, got "
                                 f"{snap['t']!r}") from exc
            for name, value in snap["fields"].items():
                arrays[f"snap__{i}__{name}"] = np.asarray(value, dtype=float)
                keys.append([i, name])
        arrays["snap__t"] = np.asarray(times, dtype=float)
        scalars["snapshot_keys"] = keys
    _write(out, scalars, arrays)


def _carry_functionals(res, scalars):
    """Carry the declared quantities of interest, and their error bars, across.

    A declared scalar quantity of interest -- an eigenvalue, a drag coefficient, an
    option price. It rides back as a scalar rather than an array. A non-numeric,
    non-scalar or non-finite entry is dropped here rather than crashing the solve:
    the check that consumes it then reports `not_reported`, which is a measurement,
    where a raised exception would report `crashed` and blame the solver for the
    wrong thing.

    ``functional_se`` is the Monte-Carlo standard error of each returned functional
    (F12). It is optional and absent on a deterministic solve; a name present in it
    but not in ``functionals`` is dropped, because an error bar on a value that did
    not cross the boundary is not about anything.
    """
    import numpy as np
    for key in ("functionals", "functional_se"):
        block = res.get(key)
        if not isinstance(block, dict) or not block:
            continue
        kept = {}
        for name, value in block.items():
            try:
                if np.ndim(value) == 0 and np.isfinite(float(value)):
                    kept[str(name)] = float(value)
            except (TypeError, ValueError):
                continue
        if key == "functional_se":
            kept = {k: v for k, v in kept.items() if k in scalars.get("functionals", {})}
        if kept:
            scalars[key] = kept


def _dump_sde(res, out):
    import numpy as np
    if not isinstance(res, dict):
        raise ValueError(f"solve_sde returned {type(res).__name__}, not a dict")
    arrays, scalars = {}, {}
    if res.get("terminal_paths") is None:
        raise ValueError("solve_sde returned no 'terminal_paths'")
    arrays["terminal_paths"] = np.asarray(res["terminal_paths"], dtype=float)
    for key in ("empirical_mean", "empirical_variance"):
        value = res.get(key)
        if value is not None:
            scalars[key] = (float(value) if np.ndim(value) == 0
                            else [float(v) for v in np.ravel(value)])
    integrals = res.get("path_integrals")
    if isinstance(integrals, dict):
        scalars["integral_keys"] = list(integrals)
        for k, v in integrals.items():
            arrays[f"integral__{k}"] = np.asarray(v, dtype=float)
    _carry_functionals(res, scalars)
    _write(out, scalars, arrays)


def _self_peak_mb():
    """This process's own peak resident size in MB, or ``None``.

    Measured in the **child**, which is what makes it a per-solve number. The first
    cut read ``RUSAGE_CHILDREN`` in the parent instead, and that is a high-water mark
    over every child the parent has ever reaped -- so under pytest, where one process
    evaluates dozens of plans in sequence, it reported the largest solve in the whole
    session for every plan after it. Two Path-B tests with tiny solvers were capped
    for a 7.8 GB allocation in an unrelated test. A high-water mark is only a per-run
    figure in a process that performs exactly one run, and the child is that process.

    Linux reports kilobytes, macOS and the BSDs bytes.
    """
    try:
        import resource
        maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ImportError, OSError, ValueError):
        return None
    if maxrss <= 0.0:
        return None
    scale = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(maxrss / scale, 1)


def _write(out, scalars, arrays):
    import numpy as np
    np.savez(out + ".npz", **arrays)
    with open(out + ".meta.json", "w") as fh:
        json.dump({"status": "ok", "reason": None, "scalars": scalars,
                   "array_keys": list(arrays), "peak_mem_mb": _self_peak_mb()}, fh)


def _child_main(spec_path):
    import traceback
    with open(spec_path) as fh:
        spec = json.load(fh)
    out = spec["out_base"]
    meta = {"status": "crashed", "reason": "exception", "error": None, "traceback": None}

    _install_import_blocker(spec.get("deny_imports") or _COMMON_DENY)
    _apply_rlimits(spec.get("mem_mb"), spec.get("cpu_s"))
    try:
        import numpy as np

        arrays = {}
        if spec.get("in_arrays"):
            with np.load(spec["in_arrays"]) as npz:
                arrays = {k: npz[k] for k in npz.files}

        module = _import_solver(spec["solver_path"])
        name = "solve_sde" if spec["kind"] == "sde" else "solve_pde"
        if not hasattr(module, name):
            raise _Reason("no_solve_fn", f"solver.py has no {name}()")
        fn = getattr(module, name)

        if spec["kind"] == "pde":
            override = _build_override(spec.get("override"), arrays)
            try:
                res = fn(spec["call"]["N"], override=override) if override is not None \
                    else fn(spec["call"]["N"])
            except TypeError as exc:
                if "override" not in str(exc):
                    raise
                raise _Reason("bad_signature", f"solve_pde does not accept override: {exc}") from exc
            _dump_pde(res, out)
        else:
            call = dict(spec["call"])
            if spec.get("crn") and spec["crn"].get("substeps"):
                call["dW"], call["dW_sub"] = _crn_increments_sub(spec["crn"])
            elif spec.get("crn"):
                call["dW"] = _crn_increments(spec["crn"])
            if spec.get("observables"):
                call["observables"] = _make_observables(spec["observables"])
            res = fn(**call)
            _dump_sde(res, out)
        return 0
    except _Reason as exc:
        meta.update(reason=exc.reason, error=exc.detail)
    except BlockedImport as exc:
        meta.update(reason="blocked_import", error=str(exc))
    except MemoryError as exc:
        meta.update(reason="oom", error=str(exc))
    except ValueError as exc:
        meta.update(reason="bad_schema", error=str(exc), traceback=traceback.format_exc())
    except BaseException as exc:  # noqa: BLE001 -- everything is reported as a crash
        meta.update(reason="exception", error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc())
    with open(out + ".meta.json", "w") as fh:
        json.dump(meta, fh)
    return 3


class _Reason(Exception):
    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason, self.detail = reason, detail


def _make_observables(payload):
    """``{name: phi}`` for the solver's ``observables`` argument.

    ``kind: "generator"`` builds ``L phi = f phi' + 0.5 g^2 phi''`` from the spec's
    drift and diffusion expressions, differencing the test function centrally --
    only expressions cross the process boundary, so the derivative cannot be
    supplied symbolically. ``h = 1e-4 * (1 + |X|)`` balances truncation against
    cancellation for the second derivative (``eps^(1/4)``), giving ~1e-8 relative,
    five orders below the Monte Carlo standard error at the path counts in use.
    """
    import numpy as np

    from verifylib.operator import evaluate

    def make(item):
        params, expr = item.get("params") or {}, item["expr"]

        def phi(Y):
            return np.asarray(evaluate(expr, {**params, "X": Y}), dtype=float)

        if item.get("kind") == "generator_nd":
            return _generator_nd(item, phi, np, evaluate)
        if item.get("kind") != "generator":
            return lambda X: phi(np.asarray(X, dtype=float))

        def generator(X):
            X = np.asarray(X, dtype=float)
            h = 1e-4 * (1.0 + np.abs(X))
            up, mid, down = phi(X + h), phi(X), phi(X - h)
            d1 = (up - down) / (2.0 * h)
            d2 = (up - 2.0 * mid + down) / (h * h)
            f = np.asarray(evaluate(item["drift"], {**params, "X": X}), dtype=float)
            g = np.asarray(evaluate(item["diffusion"], {**params, "X": X}), dtype=float)
            return f * d1 + 0.5 * g * g * d2

        return generator

    return {name: make(item) for name, item in payload.items()}


# --- parent -----------------------------------------------------------------

def _scratch():
    return os.environ.get("VERIFYLIB_SCRATCH") or os.environ.get("TMPDIR") or "/tmp"


def _rss_table():
    """``{pid: (ppid, rss_mb)}`` for every process on the machine, or ``{}``.

    One ``ps`` call, because the quantity wanted is a *tree* total and the tree has
    to be walked from a consistent snapshot: sampling each pid separately lets a
    fork appear between two reads and be counted under neither parent. ``ps`` rather
    than ``/proc`` so there is one implementation for the two platforms this runs on
    -- Linux has ``/proc`` and Darwin does not, and the whole point of this watchdog
    is that the Darwin path is the one that was unprotected.

    ``rss=`` is kilobytes on both. Returns ``{}`` rather than raising on anything:
    a watchdog that can fail the run it is supervising is worse than no watchdog,
    and an empty table degrades the supervisor to the wall clock alone, which is
    exactly the behaviour that was there before it.
    """
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="],
                             capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return {}
    table = {}
    for line in (out.stdout or "").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            pid, ppid, rss_kb = int(parts[0]), int(parts[1]), float(parts[2])
        except ValueError:
            continue
        table[pid] = (ppid, rss_kb / 1024.0)
    return table


def _descendants(pid, table):
    """``pid`` and every process reachable from it through ``ppid``.

    Walked breadth-first with a visited set, because a ``ppid`` table read from a
    live machine is not guaranteed to be a tree: a pid can be reused and a reaped
    process reparented while the snapshot is being taken, and a cycle in the walk
    would hang the supervisor.
    """
    children = {}
    for child, (parent, _) in table.items():
        children.setdefault(parent, []).append(child)
    seen, queue = set(), [pid]
    while queue:
        node = queue.pop()
        if node in seen:
            continue
        seen.add(node)
        queue.extend(children.get(node, ()))
    return seen


def tree_rss_mb(pid, table=None):
    """Resident megabytes held by ``pid`` and its descendants, or None.

    Descendants are **summed**, which double-counts pages a forked worker still
    shares copy-on-write with the solver that forked it. That is deliberate and in
    the conservative direction: a solver that forks four workers over a 3 GB array
    is the case that takes a machine down, and over-counting it kills it sooner. The
    kernel's own children never fork, so this only ever matters for solver code.

    None, not 0.0, when the pid is not in the table -- the process exited between
    the poll and the sample, and a 0 would read as "it is using no memory".
    """
    table = _rss_table() if table is None else table
    if not table:
        return None
    pids = _descendants(pid, table) & set(table)
    if not pids:
        return None
    return sum(table[q][1] for q in pids)


def _kill_tree(proc):
    """SIGKILL ``proc`` and anything it spawned, then reap it.

    Descendants first and from a snapshot taken before the parent dies: killing the
    parent first orphans its children to pid 1, where nothing in this process knows
    their pids any more and an allocating grandchild would go on allocating after
    the run it belonged to was recorded as crashed.
    """
    import signal
    table = _rss_table()
    for pid in sorted(_descendants(proc.pid, table) - {proc.pid}):
        with contextlib.suppress(OSError, ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    with contextlib.suppress(OSError, ProcessLookupError):
        proc.kill()
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc.wait(timeout=10)


def supervise(proc, timeout_s, mem_mb, *, poll_s=RSS_POLL_S, rss=tree_rss_mb):
    """Wait for ``proc``, killing it if it outlives ``timeout_s`` or outgrows ``mem_mb``.

    Returns ``(verdict, peak_mb, overhead_cpu_s)``: verdict is None if the child
    exited on its own, ``"timeout"``, or ``"oom"``; ``peak_mb`` is the largest tree
    total sampled, or None where the resident set could not be measured at all.

    ``overhead_cpu_s`` is the **supervisor's own** CPU, and it exists because
    sampling is not free of the thing it is measured alongside: every ``ps`` call is
    a child of this process, so its CPU lands in ``RUSAGE_CHILDREN``, which is
    precisely where `_child_cpu` reads the solver's cost from. Four samples a second
    over a 300 s solve is ~1200 forks, and unsubtracted they would inflate the
    `cost` component every ranking reads -- by a few percent on a long solve and
    proportionally more on a short one, which is a bias in the direction of
    *penalising fast schemes*, the one direction that axis exists to reward. It is
    measured as a `RUSAGE_CHILDREN` delta around each sample, so it is zero with an
    injected sampler that forks nothing.

    The ceiling is the same ``mem_mb`` the rlimits declare, not a looser one, and
    that choice is what makes this safe to switch on: on Linux ``RLIMIT_AS`` already
    kills at ``mem_mb`` of *address space*, which a process reaches before it
    resides that much, so an RSS ceiling at the same number is strictly more
    permissive than the limit Linux has been enforcing all along. It cannot newly
    fail a solver that passes on Linux today; it can only newly fail one that was
    passing on Darwin *by swapping*, which is the solver this exists to stop.

    ``poll_s`` and ``rss`` are injectable so the two behaviours can be tested apart:
    the kill decision without waiting on a real 4 GB allocation, and the degraded
    path -- ``rss`` returning None, as it does where ``ps`` is absent -- without
    uninstalling ``ps``.
    """
    import time

    deadline = time.monotonic() + timeout_s
    peak = None
    overhead = 0.0

    def billed(call):
        """Run `call`, charging whatever it forked to the supervisor, not the solver."""
        nonlocal overhead
        before = _child_cpu()
        out = call()
        after = _child_cpu()
        if before is not None and after is not None:
            overhead += max(0.0, after - before)
        return out

    while True:
        try:
            proc.wait(timeout=poll_s)
            return None, peak, overhead
        except subprocess.TimeoutExpired:
            pass
        if time.monotonic() >= deadline:
            billed(lambda: _kill_tree(proc))
            return "timeout", peak, overhead
        if mem_mb:
            now = billed(lambda: rss(proc.pid))
            if now is not None:
                peak = now if peak is None else max(peak, now)
                if now > float(mem_mb):
                    billed(lambda: _kill_tree(proc))
                    return "oom", peak, overhead


def run(plan_dir, kind, call, *, override=None, crn=None, observables=None,
        in_arrays=None, timeout_s=DEFAULT_TIMEOUT_S, mem_mb=DEFAULT_MEM_MB,
        scan_leakage=True):
    """Run one solve. Returns ``{"status": "ok", "result": {...}, "wall_s": ...}``
    or ``{"status": "crashed", "reason": ..., "error": ..., "wall_s": ...}``.

    Never raises for anything the solver does. A crash is data.
    """
    import time

    import numpy as np

    solver_path = os.path.join(plan_dir, "solver.py")
    if not os.path.exists(solver_path):
        return {"status": "crashed", "reason": "no_solve_fn",
                "error": f"no solver.py in {plan_dir}", "wall_s": 0.0}
    if scan_leakage:
        from ..findings import errors as _errors
        from ..gate import check_solver_file
        found = _errors(check_solver_file(solver_path))
        if found:
            return {"status": "crashed", "reason": "leakage",
                    "error": "; ".join(f.message for f in found), "wall_s": 0.0}

    scratch = _scratch()
    os.makedirs(scratch, exist_ok=True)
    base = os.path.join(scratch, f"kernel_{uuid.uuid4().hex}")
    err_path = base + ".err"
    paths = [base + ".spec.json", base + ".meta.json", base + ".npz", err_path]

    if in_arrays:
        paths.append(base + ".in.npz")
        np.savez(base + ".in.npz", **in_arrays)

    spec = {"solver_path": os.path.abspath(solver_path), "kind": kind, "out_base": base,
            "call": call, "override": override, "crn": crn, "observables": observables,
            "in_arrays": base + ".in.npz" if in_arrays else None,
            "deny_imports": list(deny_imports(kind)),
            "mem_mb": mem_mb, "cpu_s": int(timeout_s) + 5}
    with open(paths[0], "w") as fh:
        json.dump(spec, fh)

    started = time.monotonic()
    cpu_before = _child_cpu()
    # stderr to a file rather than a pipe, because the parent no longer waits in a
    # single call: `supervise` polls, and a pipe nobody is draining fills its buffer
    # and blocks the child forever -- a chatty solver would hang here and be
    # recorded as a timeout it did not cause. stdout is discarded, as it was before
    # (nothing has ever read it), and keeping the two apart is what lets the
    # `MemoryError` test below stay a test of the child's traceback rather than of
    # anything the solver chose to print.
    with open(err_path, "w") as errfh:
        proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--child", paths[0]],
            stdout=subprocess.DEVNULL, stderr=errfh, text=True)
        verdict, watchdog_peak, watchdog_cpu = supervise(proc, timeout_s, mem_mb)
    stderr = ""
    with contextlib.suppress(OSError), open(err_path, errors="replace") as fh:
        stderr = fh.read()[-2000:]
    wall = round(time.monotonic() - started, 3)
    cpu = _child_cpu()
    # Minus the supervisor's own sampling: `RUSAGE_CHILDREN` counts every child this
    # process reaped in the window, and since the watchdog arrived that includes
    # ~4 `ps` calls a second as well as the solver. `max(0.0, ...)` because the two
    # getrusage reads bracketing a sample are not atomic, so the subtraction can
    # overshoot by a scheduler tick on a solve whose own CPU is near zero.
    cpu = (round(max(0.0, cpu - cpu_before - watchdog_cpu), 3)
           if (cpu is not None and cpu_before is not None) else None)

    try:
        if verdict == "oom":
            return {"status": "crashed", "reason": "oom",
                    "error": (f"solver's resident set reached "
                              f"{watchdog_peak:.0f} MB against a {mem_mb} MB ceiling "
                              f"and it was killed at {wall}s. The address-space "
                              f"rlimit did not stop it, which is expected on macOS; "
                              f"this is the sampled resident set, not the rlimit."),
                    "wall_s": wall, "cpu_s": cpu, "mem_mb_limit": mem_mb,
                    "sampled_peak_mem_mb": round(watchdog_peak, 1)}
        if verdict == "timeout":
            return {"status": "crashed", "reason": "timeout",
                    "error": f"solver exceeded the {timeout_s}s wall-clock budget",
                    "wall_s": wall, "cpu_s": cpu, "mem_mb_limit": mem_mb,
                    "sampled_peak_mem_mb": (round(watchdog_peak, 1)
                                            if watchdog_peak is not None else None)}
        if not os.path.exists(paths[1]):
            return {"status": "crashed",
                    "reason": "oom" if "MemoryError" in stderr else "exception",
                    "error": f"child exited without writing results; stderr:\n{stderr}",
                    "wall_s": wall, "cpu_s": cpu, "mem_mb_limit": mem_mb}
        with open(paths[1]) as fh:
            meta = json.load(fh)
        if meta.get("status") != "ok":
            return {"status": "crashed", "reason": meta.get("reason", "exception"),
                    "error": meta.get("error"), "traceback": meta.get("traceback"),
                    "wall_s": wall, "cpu_s": cpu, "mem_mb_limit": mem_mb}
        with np.load(paths[2]) as npz:
            arrays = {k: npz[k] for k in meta["array_keys"]}
        return {"status": "ok", "result": _reconstruct(kind, meta["scalars"], arrays),
                "wall_s": wall, "cpu_s": cpu,
                "peak_mem_mb": meta.get("peak_mem_mb"), "mem_mb_limit": mem_mb}
    finally:
        for path in paths:
            with contextlib.suppress(OSError):
                os.remove(path)


def _restore_functionals(scalars, out):
    for key in ("functionals", "functional_se"):
        if scalars.get(key):
            out[key] = dict(scalars[key])


def _child_cpu():
    """Cumulative user+system CPU seconds of all reaped children, or None.

    The cost field every ranking reads was wall time (F4), which three things
    corrupt and all three are live here: plans in a pool are evaluated at
    `parallelism = 3` and contend for CPU, so a slowdown is not uniform and the
    log-scale pool-relative form does not cancel it; a solver that forks workers
    divides its wall time by its worker count, which turns the cost component into
    a reward for parallelism the moment F8 lets a forking solver run at all; and
    the machine's other load is in it. CPU time is immune to all three and is what
    "this scheme costs more" was always meant to say.

    Measured as a delta over `RUSAGE_CHILDREN`, which the parent already has and
    which counts the child's own forks. It is a delta over *all* children reaped in
    the window, so it is only this solve while solves are sequential, which they
    are: one `run()` call, one child, and the kernel does not overlap them within a
    plan.
    """
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    except (ImportError, OSError, ValueError):
        return None
    return float(usage.ru_utime) + float(usage.ru_stime)


def _reconstruct(kind, scalars, arrays):
    if kind == "sde":
        out = {"terminal_paths": arrays["terminal_paths"]}
        for key in ("empirical_mean", "empirical_variance"):
            if key in scalars:
                out[key] = scalars[key]
        if scalars.get("integral_keys"):
            out["path_integrals"] = {k: arrays[f"integral__{k}"]
                                     for k in scalars["integral_keys"]}
        _restore_functionals(scalars, out)
        return out
    out = {"grid": {k: arrays[f"grid__{k}"] for k in scalars.get("grid_keys", [])},
           "fields": {k: arrays[f"field__{k}"] for k in scalars.get("field_keys", [])}}
    for key in ("t_final", "dt"):
        if key in scalars:
            out[key] = scalars[key]
    if scalars.get("trace_keys"):
        out["invariant_trace"] = {k: arrays[f"trace__{k}"] for k in scalars["trace_keys"]}
    _restore_functionals(scalars, out)
    if scalars.get("snapshot_keys"):
        times = arrays["snap__t"]
        snaps = [{"t": float(t), "fields": {}} for t in times]
        for index, name in scalars["snapshot_keys"]:
            snaps[int(index)]["fields"][name] = arrays[f"snap__{index}__{name}"]
        out["snapshots"] = snaps
    return out


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        sys.exit(_child_main(sys.argv[2]))
    print(__doc__, file=sys.stderr)
    sys.exit(1)
