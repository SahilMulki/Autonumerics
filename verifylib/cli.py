#!/usr/bin/env python3
"""The single entry point. Invoked by absolute path so it works from any cwd.

    ${CLAUDE_PLUGIN_ROOT}/verifylib/cli.py check-spec <path>
    ${CLAUDE_PLUGIN_ROOT}/verifylib/cli.py hook post-tool-use     # payload on stdin
    ${CLAUDE_PLUGIN_ROOT}/verifylib/cli.py hook pre-tool-use
    ${CLAUDE_PLUGIN_ROOT}/verifylib/cli.py hook stop
    ${CLAUDE_PLUGIN_ROOT}/verifylib/cli.py gate <workspace_dir> [--json]
    ${CLAUDE_PLUGIN_ROOT}/verifylib/cli.py evaluate <plan_dir> [--json]
    ${CLAUDE_PLUGIN_ROOT}/verifylib/cli.py compare <plan_a> <plan_b> [--N=<int>] [--no-record] [--json]
    ${CLAUDE_PLUGIN_ROOT}/verifylib/cli.py rank <workspace_dir> [--json]
    ${CLAUDE_PLUGIN_ROOT}/verifylib/cli.py spec-vocabulary [--json]

Exit codes follow the hook contract measured in ``tests/hookprobe/FINDINGS.md``:
2 is the blocking/feedback code the agent sees on stderr, 0 is pass. Only
``PreToolUse`` and ``Stop`` actually block on 2; ``PostToolUse`` exit 2 delivers
stderr to the agent but leaves the file on disk, which is why nothing depends on
it alone.
"""

from __future__ import annotations

import os
import sys

# Run as a script, sys.path[0] is *this* directory -- which contains operator.py and
# would therefore shadow the stdlib `operator` module for the whole interpreter.
# collections imports operator, functools imports collections, re imports functools,
# json imports re: the failure surfaces as a circular-import error inside stdlib
# json, with nothing pointing at the real cause. Drop this directory and add the
# package root before importing anything else. `sys` and `os` are safe to import
# first; neither reaches operator.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
sys.path.insert(0, os.path.dirname(_HERE))

import json  # noqa: E402
import re  # noqa: E402

from verifylib import gate  # noqa: E402
from verifylib.findings import errors, render  # noqa: E402

BLOCK = 2
PASS = 0
#: `compare` only. A moment-space difference carries Monte-Carlo noise, so its
#: confidence interval can straddle the tolerance: neither an agreement that could
#: be priced as a circularity break, nor a disagreement that caps both plans at 8.
#: Distinct from FAIL (1), which means a plan crashed and nothing was measured.
INCONCLUSIVE = 3
#: A plan crashed: nothing was measured.
FAIL = 1

#: `matcher` is tool-name only -- a path glob never fires -- so path filtering
#: happens here, and the matcher must include Bash or a heredoc walks past it.
_REDIRECT_RE = re.compile(r">>?\s*([^\s|&;<>]+)")
_HEREDOC_RE = re.compile(r"<<-?\s*'?\"?(\w+)")


def _targets_from_bash(command: str) -> list[str]:
    """Files a Bash command writes to. ``cat > problem_spec.json`` fires no
    Write|Edit hook at all, and the file lands unvalidated."""
    return [m.group(1) for m in _REDIRECT_RE.finditer(command or "")]


def hook_targets(payload: dict) -> list[str]:
    tool = payload.get("tool_name") or ""
    tool_input = payload.get("tool_input") or {}
    if tool == "Bash":
        return _targets_from_bash(tool_input.get("command", ""))
    path = tool_input.get("file_path") or tool_input.get("path")
    return [path] if path else []


def _resolve(path, payload):
    if os.path.isabs(path):
        return path
    root = payload.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    return os.path.join(root, path)


def _read_payload():
    try:
        return json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError:
        return {}


# --- hook entry points -------------------------------------------------------

def hook_post_tool_use(payload) -> int:
    """Feedback after a write. Cannot block (measured), so this is an optimisation
    over the out-of-band gate, never a replacement for it."""
    found = []
    for target in hook_targets(payload):
        path = _resolve(target, payload)
        # with_reference=False: the schema half is instant; the residual check
        # evaluates a formula on up to 1025^d points and belongs at the gate.
        found.extend(gate.check_path(path, with_reference=False))
    if not errors(found):
        return PASS
    print(render(errors(found)), file=sys.stderr)
    return BLOCK


def hook_pre_tool_use(payload) -> int:
    """The only hook that actually blocks. Used where blocking matters: leakage
    into ``solver.py`` / ``evaluate.py``, where a ``Write`` carries the whole
    content and can be checked before it exists.

    An ``Edit`` carries only ``old_string``/``new_string``, so the finished file
    cannot be reconstructed here -- those fall through to the gate rather than
    being validated against a fragment.
    """
    tool_input = payload.get("tool_input") or {}
    content = tool_input.get("content")
    found = []
    for target in hook_targets(payload):
        if os.path.basename(target) not in gate.SOLVER_FILES:
            continue
        if isinstance(content, str):
            found.extend(gate.check_solver_text(content, path=target))
        else:
            found.extend(gate.check_path(_resolve(target, payload), with_reference=False))
    if not errors(found):
        return PASS
    print(render(errors(found)), file=sys.stderr)
    return BLOCK


def hook_stop(payload) -> int:
    """The gate that works everywhere -- including a user's own problem, where
    ``benchmark/verify.py`` does not exist.

    Bounded on purpose. Measured, an unbounded Stop hook fired 8 times and killed
    the run at max-turns, so the attempt counter is mandatory rather than
    defensive: on the 3rd firing for the same finding it records the reason and
    lets the session end.
    """
    root = payload.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    workspace = os.path.join(root, "workspace")
    target = gate.active_problem(workspace if os.path.isdir(workspace) else root)

    found = errors(gate.check_workspace(target))
    if not found:
        gate.clear_stop_attempts(target)
        return PASS

    attempt = gate.record_stop_attempt(target, gate.fingerprint(found))
    if attempt >= gate.MAX_STOP_ATTEMPTS:
        marker = gate.write_unsatisfied_marker(target, found)
        print(f"{gate.UNSATISFIED_MARKER}: {len(found)} finding(s) still outstanding "
              f"after {attempt} attempts. Recorded in {marker}; ending the session.",
              file=sys.stderr)
        gate.clear_stop_attempts(target)
        return PASS
    print(f"Guardrail findings must be fixed before this session ends "
          f"(attempt {attempt} of {gate.MAX_STOP_ATTEMPTS}):\n{render(found)}",
          file=sys.stderr)
    return BLOCK


HOOKS = {"post-tool-use": hook_post_tool_use,
         "pre-tool-use": hook_pre_tool_use,
         "stop": hook_stop}


# --- direct entry points -----------------------------------------------------

def _report(found, as_json):
    if as_json:
        print(json.dumps([f.as_dict() for f in found], indent=2))
    elif found:
        print(render(found))
    else:
        print("ok: no findings")
    return BLOCK if errors(found) else PASS


#: Where :func:`_evaluate` leaves the kernel's own dict, next to the plan it graded.
#: Read by nothing in the pipeline -- it exists so that a question about what the
#: kernel measured can be answered by a ``grep`` instead of by re-running a solver.
EVALUATION_JSON = "evaluation.json"


def _persist_evaluation(plan_dir, metrics) -> str | None:
    """Write the kernel's full metrics dict into the plan directory.

    ``render_block`` keeps only the keys of :data:`~verifylib.kernel.metrics.BLOCK_KEYS`
    and everything else the kernel measured is discarded when the evaluator's turn
    ends. That is the same defect as the block being a whitelist the ranker reads
    through (``docs/improving-autonumerics/11-sde-accuracy-fixes.md`` §1): information
    thrown away at a reporting boundary. Three documents in that folder have since
    failed to reproduce against ``workspace/``, and none of the three could be
    attributed, because nothing on disk recorded what the kernel had seen.

    Best-effort by design. A read-only or vanished plan directory is a perfectly good
    reason not to have a record, and never a reason to fail an evaluation that
    already ran -- the block on stdout is the deliverable.
    """
    path = os.path.join(plan_dir, EVALUATION_JSON)
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2, default=_jsonable, sort_keys=True)
            fh.write("\n")
    except OSError as exc:
        print(f"note: could not write {path}: {exc}", file=sys.stderr)
        return None
    return path


def _evaluate(plan_dir, as_json) -> int:
    """Run the numerical kernel on one plan directory.

    This is the entry point that replaces a generated ``evaluate.py``. It is a CLI
    subcommand rather than a ``verifylib.run(...)`` call inside a generated script
    for three reasons: ``import verifylib`` only resolves inside this repo, while on
    a user's own problem the package lives at ``${CLAUDE_PLUGIN_ROOT}``; this module
    already does the ``sys.path`` surgery that stops ``verifylib/operator.py``
    shadowing the stdlib ``operator`` module for the whole interpreter, which the
    kernel would hit the moment it imported ``functools``; and "no ``evaluate.py``
    contains numerical logic" is not a checkable criterion while "no ``evaluate.py``
    exists" is.
    """
    from verifylib import gate as _gate
    from verifylib.kernel import run

    plan_dir = os.path.abspath(plan_dir)
    spec = _gate._sibling_spec(os.path.join(plan_dir, "SOLUTION.md"))
    if spec is None:
        print(f"no problem_spec.json above {plan_dir}", file=sys.stderr)
        return 1

    config = {}
    override = os.environ.get("VERIFYLIB_EVAL_CONFIG")
    if override:
        try:
            config = json.loads(override)
        except json.JSONDecodeError as exc:
            print(f"VERIFYLIB_EVAL_CONFIG is not valid JSON: {exc}", file=sys.stderr)
            return 1

    metrics = run(spec, plan_dir, config)
    recorded = _persist_evaluation(plan_dir, metrics)
    if as_json:
        print(json.dumps(metrics, indent=2, default=_jsonable))
    else:
        from verifylib.kernel.metrics import render_block
        print(render_block(metrics))
        print()
        print(f"bound by: {metrics['certification']['bound_by']} -- "
              f"{metrics['certification']['reason']}")
        for name, outcome in sorted(metrics.get("checks", {}).items()):
            print(f"  {name:26s} {outcome}")
        for line in metrics.get("notes", []):
            print(f"  note: {line}")
        if recorded:
            print(f"full metrics: {recorded}")
    # 0 whatever the score: a low score is a measurement, not a tool failure. Only a
    # kernel that could not run at all is an error, and that raises.
    return PASS


def _compare(plan_a, plan_b, *, N=None, no_record=False, as_json=False) -> int:
    """Findings F2: difference two plans' answers and record whether they agree.

    **PDE** -- solves both at the top ladder level (or ``--N``), restricts onto the
    common grid, and reports the relative field difference against the spec's
    ``rel_l2_err_max``.

    **SDE** -- differences the *moments* at the graded ``(num_paths, dt, T, seed)``
    against ``mean_rel_err_max`` / ``variance_rel_err_max``. There is no field to
    difference, and until 2026-09-26 this path did not exist at all: ``compare``
    solved every plan as a PDE and exited 1 with "solver.py has no solve_pde()", so
    on *every* SDE Path-B run the conductor's agreement gate could not fire and the
    second circularity break had to come from a clean Dynkin check. Found on the
    first no-closed-form SDE (`sde_double_well_langevin`, 2026-09-26).

    A moment difference carries Monte-Carlo noise that a field difference does not,
    so the SDE path reports **three** outcomes rather than two, and the noise decides
    which: agreement only when the difference is inside the tolerance *including* its
    confidence interval, disagreement only when it is outside *excluding* it, and
    ``inconclusive`` when the interval straddles the tolerance. Inconclusive records
    ``agree: null``, which is neither a break nor a cap -- the alternative is to grant
    a circularity break, or cap two plans at 8, on the strength of sampling noise.

    Unless ``--no-record`` the result goes to ``<workspace>/agreements.json`` with
    both solver hashes, which the kernel reads back on the next ``evaluate`` of
    either plan: agreement between different scheme families is priced as a
    circularity break, disagreement caps both plans at 8. Exit 0 on agreement, 2 on
    disagreement, 3 on inconclusive, 1 on a crash.
    """
    from verifylib import gate as _gate
    from verifylib.kernel import agreement, ladder, plan_meta, sandbox
    from verifylib.kernel.driver import solver_sha256
    from verifylib.kernel.metrics import Config

    plan_a, plan_b = os.path.abspath(plan_a), os.path.abspath(plan_b)
    if agreement.workspace_of(plan_a) != agreement.workspace_of(plan_b):
        print("compare takes two plans of the same workspace", file=sys.stderr)
        return 1
    spec = _gate._sibling_spec(os.path.join(plan_a, "SOLUTION.md"))
    if spec is None:
        print(f"no problem_spec.json above {plan_a}", file=sys.stderr)
        return 1
    thresholds = spec.get("evaluation_thresholds") or {}
    cfg = Config()
    if (spec.get("equation_type") or "").strip().upper() == "SDE":
        return _compare_sde(spec, thresholds, cfg, plan_a, plan_b,
                            no_record=no_record, as_json=as_json)
    grid_N = int(cfg.pick("grid_N", None, thresholds.get("grid_N"), 64))
    tol = float(cfg.pick("rel_l2_err_max", None, thresholds.get("rel_l2_err_max"), 0.01))
    metric = cfg.pick("metric", None, thresholds.get("metric"), "l2")
    levels = int(cfg.pick("refinement_levels", None, thresholds.get("refinement_levels"), 3))
    axis_names = list(thresholds.get("axes") or spec.get("spatial_variables") or ["x", "y", "z"])
    primary = thresholds.get("primary_field")
    bounds = ((spec.get("domain") or {}).get("bounds") or {})

    def solve(plan, n):
        return sandbox.run(plan, "pde", {"N": int(n)})

    graded = thresholds.get("graded_N")
    if N is None and isinstance(graded, (int, float)) and not isinstance(graded, bool) \
            and graded > 0:
        # F4: the grid the statement grades at is the grid the answer is judged on.
        N = int(graded)
    if N is None:
        # Otherwise the ladder's top level, detected the way the driver detects it.
        probe = solve(plan_a, grid_N)
        if probe["status"] != "ok":
            print(f"{os.path.basename(plan_a)} crashed at N={grid_N}: {probe.get('error')}",
                  file=sys.stderr)
            return 1
        axes = ladder.axes_of(probe["result"], axis_names)
        exclusive = (ladder.detect_periodic(axes[0], bounds[axis_names[0]])
                     if axis_names[0] in bounds else False)
        N = ladder.build_ladder(grid_N, exclusive, levels=levels)[-1]
    runs = {}
    for plan in (plan_a, plan_b):
        got = solve(plan, N)
        if got["status"] != "ok":
            print(f"{os.path.basename(plan)} crashed at N={N}: {got.get('reason')}: "
                  f"{got.get('error')}", file=sys.stderr)
            return 1
        runs[plan] = got["result"]
    ua = ladder.primary_of(runs[plan_a], primary)
    ub = ladder.primary_of(runs[plan_b], primary)
    axes_a = ladder.axes_of(runs[plan_a], axis_names)
    axes_b = ladder.axes_of(runs[plan_b], axis_names)
    interpolated = False
    if ua.shape == ub.shape and all(len(x) == len(y) and abs(float(x[-1]) - float(y[-1])) < 1e-9
                                   for x, y in zip(axes_a, axes_b, strict=False)):
        a_on, b_on = ua, ub
    else:
        # Restrict the finer onto the coarser; interpolate only if they do not nest,
        # and say so -- an interpolated agreement is not a circularity break.
        coarse_first = ua.size <= ub.size
        u_c, ax_c = (ua, axes_a) if coarse_first else (ub, axes_b)
        u_f, ax_f = (ub, axes_b) if coarse_first else (ua, axes_a)
        f_on_c = ladder.restrict(u_f, ax_f, ax_c)
        if f_on_c is None:
            f_on_c, interpolated = ladder.interpolate_to(u_f, ax_f, ax_c), True
        a_on, b_on = (u_c, f_on_c) if coarse_first else (f_on_c, u_c)
    import numpy as np
    diff = np.asarray(a_on, dtype=float) - np.asarray(b_on, dtype=float)
    if metric == "l1":
        rel = float(np.mean(np.abs(diff)) / (0.5 * (np.mean(np.abs(a_on))
                                                    + np.mean(np.abs(b_on))) + 1e-14))
    else:
        rel = float(np.sqrt(np.mean(diff ** 2))
                    / (0.5 * (ladder.rms(a_on) + ladder.rms(b_on)) + 1e-14))
    meta_a, meta_b = plan_meta.read(plan_a), plan_meta.read(plan_b)
    fam_a, fam_b = meta_a.get("scheme_family"), meta_b.get("scheme_family")
    entry = {"a": os.path.basename(plan_a), "b": os.path.basename(plan_b), "N": int(N),
             "t_final": runs[plan_a].get("t_final"), "rel_diff": rel, "tol": tol,
             "metric": metric, "agree": bool(np.isfinite(rel) and rel < tol),
             "family_a": fam_a, "family_b": fam_b,
             "different_family": bool(fam_a and fam_b and fam_a != fam_b),
             "sha_a": solver_sha256(plan_a), "sha_b": solver_sha256(plan_b),
             "interpolated": interpolated}
    if not no_record:
        agreement.record(agreement.workspace_of(plan_a), entry)
        entry["recorded_in"] = agreement.path_for(plan_a)
    if as_json:
        print(json.dumps(entry, indent=2, default=_jsonable))
    else:
        verdict = "AGREE" if entry["agree"] else "DISAGREE"
        print(f"{verdict}: {entry['a']} vs {entry['b']} differ by {rel:.3e} at N={N} "
              f"(tol {tol:g}, t_final {entry['t_final']}); families {fam_a} / {fam_b}"
              f"{' -- different, counts as a circularity break' if entry['different_family'] and entry['agree'] else ''}"
              f"{' -- interpolated, not a break' if interpolated else ''}")
        if not no_record:
            print(f"recorded in {entry['recorded_in']}")
    return PASS if entry["agree"] else BLOCK


#: Sigmas of separation on the graded quantity past which two plans are not
#: confirming each other (F1). Three, which is the bar a cross-family circularity
#: break is worth withdrawing over and is comfortably past what a pair of
#: 50 000-path estimators produces by chance.
FUNCTIONAL_Z_BAR = 3.0


def _compare_sde(spec, thresholds, cfg, plan_a, plan_b, *, no_record=False, as_json=False):
    """The SDE half of ``compare``: a difference in moment space, with the
    Monte-Carlo interval deciding between agree / disagree / inconclusive.

    **Both seedings run** (plan §10 D6). ``verification_manual.md`` §22 says the
    comparison must use independent seeds and the code used the same ``seed`` for
    both plans, and each is right about a different question:

    * **Shared seed, for detecting disagreement.** Two schemes that consume the
      increments the same way share a Brownian path, so the difference is nearly
      noise-free and a real discrepancy shows at a fraction of the paths. This is
      the sensitive test, and it is what may *cap* both plans.
    * **Independent seeds, for earning the circularity break.** Agreement under a
      shared path is partly an artifact of the shared path -- two solvers with the
      same bug driven by the same noise agree beautifully. Only the independent-seed
      comparison may set ``cross_plan_agreement``, which is the field
      ``score.agreement_is_break`` reads for a 10.

    Four solves instead of two, accepted: ``compare`` is already the slowest CLI
    path on an SDE and the alternative is a break that was not earned.

    The interval is formed conservatively in both, as if the two runs were
    independent -- correlation can only make the true error bar smaller, and the
    conservative bar is the one that refuses to call a break it has not earned.
    """
    import numpy as np

    from verifylib.kernel import agreement, plan_meta, sandbox
    from verifylib.kernel.driver import solver_sha256

    num_paths = int(cfg.pick("num_paths", None, thresholds.get("num_paths"), 50000))
    seed = int(cfg.pick("seed", None, thresholds.get("seed"), 42))
    dt = float(cfg.pick("dt", None, thresholds.get("dt"), 0.01))
    T = float((spec.get("time_interval") or {}).get("T", 1.0))
    var_tol = float(cfg.pick("variance_rel_err_max", None,
                             thresholds.get("variance_rel_err_max"), 0.1))
    mean_tol = float(cfg.pick("mean_rel_err_max", None,
                              thresholds.get("mean_rel_err_max"), 0.05))
    near_zero = float(cfg.pick("near_zero_mean_threshold", None,
                               thresholds.get("near_zero_mean_threshold"), 0.01))
    ci_mult = float(cfg.pick("ci_mult", None, thresholds.get("ci_mult"), 2.0))

    def moments_of(plan, plan_seed):
        got = sandbox.run(plan, "sde", {"num_paths": num_paths, "dt": dt, "T": T,
                                        "seed": int(plan_seed)})
        if got["status"] != "ok":
            print(f"{os.path.basename(plan)} crashed at dt={dt:g}: {got.get('reason')}: "
                  f"{got.get('error')}", file=sys.stderr)
            return None
        X = np.asarray(got["result"]["terminal_paths"], dtype=float)
        X = X.reshape(X.shape[0], -1) if X.ndim > 1 else X.reshape(-1, 1)
        n = X.shape[0]
        return {
            # F1: the declared quantity of interest and its own error bar, which
            # cross the sandbox boundary since F0/F12 and are what the problem is
            # scored on. `{}` where the solver declares none, which is a no-op.
            "functionals": dict((got["result"].get("functionals") or {})),
            "functional_se": dict((got["result"].get("functional_se") or {})),
            "mean": X.mean(axis=0), "variance": X.var(axis=0, ddof=1),
            "se_mean": X.std(axis=0, ddof=1) / np.sqrt(n),
            # se of a variance estimate, from the fourth central moment.
            "se_variance": np.sqrt(np.maximum(
                ((X - X.mean(axis=0)) ** 4).mean(axis=0) - X.var(axis=0, ddof=1) ** 2, 0.0) / n),
            "num_paths": n}

    def compare_pair(sa, sb):
        """``(per-moment rows, agree, worst row)`` -- §14's three-way outcome.

        Per moment and component: the relative difference, its interval, and the
        tolerance it is judged against. The worst component decides, as in the
        driver -- "worst" by ``rel_diff / tol``, not by ``rel_diff``, because the
        mean and the variance are judged against different tolerances and the raw
        difference does not say which is closer to failing.
        """
        rows, bits = [], []
        for name, tol_k in (("mean", mean_tol), ("variance", var_tol)):
            for i in range(len(sa[name])):
                a, b = float(sa[name][i]), float(sb[name][i])
                scale = 0.5 * (abs(a) + abs(b))
                if name == "mean" and scale < near_zero:
                    rows.append({"moment": name, "component": i, "a": a, "b": b,
                                 "skipped": "both means are within the near-zero threshold"})
                    continue
                se = float(np.hypot(sa[f"se_{name}"][i], sb[f"se_{name}"][i]))
                d = abs(a - b) / (scale + 1e-300)
                d_se = se / (scale + 1e-300)
                rows.append({"moment": name, "component": i, "a": a, "b": b,
                             "rel_diff": d, "rel_se": d_se, "tol": tol_k,
                             "agree": bool(d + ci_mult * d_se < tol_k),
                             "disagree": bool(d - ci_mult * d_se > tol_k)})
                bits.append(rows[-1])
        if not bits:
            return rows, "empty", None
        if any(p["disagree"] for p in bits):
            outcome = False
        elif all(p["agree"] for p in bits):
            outcome = True
        else:
            outcome = None
        return rows, outcome, max(bits, key=lambda p: p["rel_diff"] / (p["tol"] or 1.0))

    def compare_functionals(sa, sb):
        """F1. The graded quantity, compared **at the combined sampling error**.

        `compare_pair` above judges the moments against the tolerance, and on a
        suite where every plan passes the external gate two plans' values are within
        `2 x tol` of each other by construction -- so a comparison at the gate cannot
        disagree, and on BENCHOP-SLV it never did. The signal it cannot see is
        below the gate: on `sde_dupire_local_vol_dnt` the two plans agree on both
        moments **to fourteen digits** and differ on the graded price at 3.4 to 4.5
        sigma. Fourteen digits of moment agreement is two schemes getting for free
        what the problem does not score, and the thing it does score is where they
        part.

        `z = |a - b| / hypot(se_a, se_b)`, conservatively as if the two runs were
        independent -- the same discipline the moment rows use, applied to the
        quantity of interest. The worst functional decides.

        This **removes** confidence from a pool; it does not order one. An agreement
        verdict is symmetric and says nothing about which plan to ship, and ranking
        a plan on its distance from its siblings is the pool-dependence `sqi`'s
        docstring forbids. What it does is refuse a circularity break that two plans
        disagreeing on the graded price have not earned.
        """
        rows, zs = [], []
        names = sorted(set(sa["functionals"]) & set(sb["functionals"]))
        for name in names:
            a, b = float(sa["functionals"][name]), float(sb["functionals"][name])
            se_a, se_b = sa["functional_se"].get(name), sb["functional_se"].get(name)
            row = {"functional": name, "a": a, "b": b,
                   "rel_diff": abs(a - b) / (0.5 * (abs(a) + abs(b)) + 1e-300)}
            if se_a is None or se_b is None:
                # F12: a value with no error bar cannot be compared at one. Reported
                # rather than silently treated as exact, which is the direction that
                # turns a missing measurement into a pass.
                row["z"] = None
                row["reason"] = "the solver reported no functional_se for this name"
            else:
                se = float(np.hypot(float(se_a), float(se_b)))
                row["se"] = se
                row["z"] = abs(a - b) / se if se > 0.0 else None
                if row["z"] is not None:
                    zs.append(row["z"])
            rows.append(row)
        return rows, (max(zs) if zs else None)

    # An independent seed for plan B, derived from the graded one so the comparison
    # is reproducible: a SeedSequence child, not `seed + 1`.
    seed_b = int(np.random.SeedSequence(seed).generate_state(1, dtype=np.uint32)[0])
    runs = {("a", seed): moments_of(plan_a, seed), ("b", seed): moments_of(plan_b, seed),
            ("b", seed_b): moments_of(plan_b, seed_b)}
    if any(v is None for v in runs.values()):
        return FAIL
    sa, sb = runs[("a", seed)], runs[("b", seed)]
    per, shared, worst_shared = compare_pair(sa, sb)
    indep_per, agree, worst = compare_pair(sa, runs[("b", seed_b)])
    if shared == "empty" or agree == "empty":
        print("every declared moment was skipped as near-zero; nothing to compare",
              file=sys.stderr)
        return FAIL
    rel, worst_tol = worst["rel_diff"], worst["tol"]

    # D6: the **shared-seed** comparison is the sensitive one and is what may cap;
    # the **independent-seed** one is the only one that may grant the break. A
    # disagreement under either is a disagreement.
    if shared is False or agree is False:
        verdict, code = "DISAGREE", BLOCK
        agree = False
    elif agree is True:
        verdict, code = "AGREE", PASS
    else:
        verdict, code = "INCONCLUSIVE", INCONCLUSIVE

    # F1, on the independent-seed pair -- the one that would have granted the break.
    fn_rows, fn_z = compare_functionals(sa, runs[("b", seed_b)])
    fn_disagree = fn_z is not None and fn_z > FUNCTIONAL_Z_BAR
    if fn_disagree and agree is True:
        # Both facts, and they are different facts: the plans agree at the gate and
        # disagree at the sampling error on the quantity the problem is scored on.
        # The gate verdict stands -- it is a true statement about the tolerance --
        # and the circularity break does not, because two plans several sigma apart
        # on the graded price are not confirming each other on it.
        agree, verdict, code = None, "AGREE AT THE GATE, DISAGREE AT THE SAMPLING ERROR", \
            INCONCLUSIVE

    # Two plans whose shared-seed difference is at roundoff are one map, and an
    # agreement between them confirms nothing. This is the signal `compare_functionals`
    # above already names ("fourteen digits of moment agreement is two schemes getting
    # for free what the problem does not score") promoted from an observation about one
    # problem into a check. The gate verdict stands -- the plans do agree within the
    # tolerance, which is a true statement -- and the break does not.
    shared_diff = (worst_shared or {}).get("rel_diff")
    duplicate = agreement.is_duplicate_pair({"rel_diff_shared_seed": shared_diff})
    if duplicate and agree is not False:
        agree, verdict, code = None, "AGREE, BUT THE TWO PLANS ARE ONE MAP", INCONCLUSIVE

    meta_a, meta_b = plan_meta.read(plan_a), plan_meta.read(plan_b)
    fam_a, fam_b = meta_a.get("scheme_family"), meta_b.get("scheme_family")
    entry = {"a": os.path.basename(plan_a), "b": os.path.basename(plan_b), "N": None,
             "t_final": T, "rel_diff": rel, "tol": worst_tol, "metric": "moments",
             "functional_z": fn_z, "functional_z_bar": FUNCTIONAL_Z_BAR,
             "functional_disagreement": bool(fn_disagree),
             # The measurement, and the verdict read off it. Recorded even when
             # false, so `agreement.is_duplicate_pair` prefers this to re-deriving
             # the bar from `rel_diff_shared_seed` on a later read.
             "duplicate_pair": bool(duplicate),
             "duplicate_rel_diff_bar": agreement.DUPLICATE_REL_DIFF_BAR,
             "per_functional": fn_rows,
             "agree": agree, "family_a": fam_a, "family_b": fam_b,
             "different_family": bool(fam_a and fam_b and fam_a != fam_b),
             "sha_a": solver_sha256(plan_a), "sha_b": solver_sha256(plan_b),
             "interpolated": False,
             "config": {"num_paths": num_paths, "dt": dt, "T": T, "seed": seed,
                        "seed_b_independent": seed_b, "ci_mult": ci_mult},
             # `agree` is the independent-seed verdict, because that is the field
             # `agreement.for_plan` reads for the circularity break. The shared-seed
             # verdict is recorded beside it: it is the sensitive detector, and a
             # disagreement there has already been folded into `agree` above.
             "agree_shared_seed": shared,
             "rel_diff_shared_seed": (worst_shared or {}).get("rel_diff"),
             "seeding": "both (D6): shared seed detects, independent seed earns the break",
             "per_moment": per, "per_moment_independent": indep_per}
    if not no_record:
        agreement.record(agreement.workspace_of(plan_a), entry)
        entry["recorded_in"] = agreement.path_for(plan_a)
    if as_json:
        print(json.dumps(entry, indent=2, default=_jsonable))
    else:
        print(f"{verdict}: {entry['a']} vs {entry['b']} differ by {rel:.3e} in moment space "
              f"on independent seeds and "
              f"{(worst_shared or {}).get('rel_diff', float('nan')):.3e} on the shared "
              f"seed (worst tol {worst_tol:g}) at num_paths={num_paths}, dt={dt:g}, "
              f"seeds {seed} / {seed_b}; families {fam_a} / {fam_b}"
              f"{' -- different, counts as a circularity break' if entry['different_family'] and agree else ''}"
              f"{' -- but the shared-seed difference is at roundoff, so these are two implementations of one map and the agreement is not evidence' if duplicate else ''}"
              # `agree is None` has three causes now and only one of them is a
              # straddled interval. The other two say so in the verdict already, and
              # printing the straddle beside them states a reason that is not the
              # reason.
              f"{' -- the Monte-Carlo interval straddles the tolerance, so this is neither a break nor a cap' if (agree is None and not duplicate and not fn_disagree) else ''}")
        if fn_z is not None:
            worst_fn = max((r for r in fn_rows if r.get("z") is not None),
                           key=lambda r: r["z"])
            print(f"  functionals: worst {worst_fn['functional']} differs by "
                  f"{worst_fn['rel_diff']:.3e} relative = {fn_z:.2f} sigma"
                  + (f" -- above the {FUNCTIONAL_Z_BAR:g}-sigma bar, so no "
                     "circularity break is earned on the graded quantity"
                     if fn_disagree else " -- within the sampling error"))
        elif fn_rows:
            print("  functionals: no functional_se reported, so the graded quantity "
                  "could not be compared at its sampling error (F12)")
        if not no_record:
            print(f"recorded in {entry['recorded_in']}")
    return code


def _jsonable(value):
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer, np.bool_)):
            return value.item()
    except ImportError:
        pass
    return str(value)


def _rank(workspace, *, as_json=False) -> int:
    """Rank a workspace's plans the way `commands/conductor.md` Phase 3 does.

    Reads each plan's ``<metrics>`` block -- never re-running a solver -- and applies
    :func:`verifylib.ranking.rank_key`. The conductor used to apply the key by hand
    from the blocks, which meant the rule lived in prose in one place and in code in
    ``benchmark/baseline_select.py`` in another; they had already drifted. This is
    the one implementation both read.
    """
    from verifylib import ranking
    from verifylib.review import parse_metrics

    plans_root = os.path.join(workspace, "plans")
    if not os.path.isdir(plans_root):
        print(f"no plans/ under {workspace}", file=sys.stderr)
        return 1
    entries = []
    for name in sorted(os.listdir(plans_root)):
        path = os.path.join(plans_root, name, "SOLUTION.md")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            block = parse_metrics(fh.read())
        if not block:
            continue
        # The kernel's own record, beside the agent's block. `<metrics>` carries the
        # pre-cap rubric score and no agreement field, so a pool the kernel refused
        # to name a winner in reaches this function looking unanimous and unremarkable.
        evaluation = {}
        eval_path = os.path.join(plans_root, name, "evaluation.json")
        if os.path.exists(eval_path):
            try:
                with open(eval_path, encoding="utf-8") as fh:
                    evaluation = json.load(fh) or {}
            except (OSError, ValueError):
                evaluation = {}
        # The accuracy-resolution fields come from the *kernel*, not the agent: the
        # seed study and the refinement both run inside `sde/driver` and are written
        # to `evaluation.json`, while the `<metrics>` block is transcribed by the
        # agent and carries whatever it carried when the plan was written. Overlaid
        # here for the `unbroken_disagreement` reason -- a quantity computed in one
        # artifact and read by a consumer from a different artifact that does not
        # carry it is not a signal, however carefully it was computed.
        #
        # Measured on `sde_localised_stiff_rational` (2026-12-06): with the study on,
        # the kernel resolved plan 1 at 2.60e-03 +/- 4.5e-04 and plan 2 at 9.63e-06
        # +/- 2.8e-06 -- a **270x** accuracy gap at 5.7 and 3.4 standard errors --
        # and the ranker read neither, because the blocks predate the study and said
        # nothing. It then shipped plan 1 on `score`. Only these fields are overlaid,
        # and only where the kernel has them: the block stays the authority on
        # everything the agent is supposed to declare.
        kernel_summary = (evaluation.get("summary") or {})
        summary = dict(block)
        for field in ("accuracy_seeds", "accuracy_seed_median_rel_error",
                      "accuracy_seed_median_se_rel", "accuracy_refined_num_paths",
                      "accuracy_refined_rel_error", "accuracy_refined_se_rel"):
            if kernel_summary.get(field) is not None:
                summary[field] = kernel_summary[field]
        entries.append({"plan": name, "evaluation": evaluation, "kernel": {
            "score": block.get("score"), "provenance": block.get("provenance"),
            "certified": block.get("certified"), "summary": summary},
            "kernel_score": evaluation.get("score"),
            "certified": evaluation.get("certified")})
    if not entries:
        print(f"no scored plans under {plans_root}", file=sys.stderr)
        return 1

    pool = [e["kernel"]["summary"] for e in entries]
    tol = ranking._tol_of(pool[0], {})
    # The components every plan in the pool measured. `rank_key` compares the index
    # over these and no others, so this is the index the table has to print: the
    # renormalised per-plan one would show the winner with a *lower* number than the
    # plans it beat, which reads as a contradiction rather than as a restriction.
    shared = ranking.comparable_keys(tol, pool)
    dropped = [k for k in ranking.CERT_COMPONENTS if k not in shared]
    for entry in entries:
        summary = entry["kernel"]["summary"]
        index, parts = ranking.sqi(summary, tol, pool, keys=shared)
        entry["sqi"] = index
        entry["components"] = parts
        # Kept beside it: the plan's own index, over whatever it measured, which is
        # what a certification reads and what `<metrics>` carries.
        entry["sqi_plan"] = ranking.sqi(summary, tol, pool)[0]
    entries.sort(key=lambda e: ranking.rank_key(e, pool))

    if as_json:
        pairs, any_cert = ranking.unbroken_disagreement(entries)
        print(json.dumps({"workspace": workspace, "tol": tol, "ranking": entries,
                          "winner_refused": bool(pairs) and not any_cert,
                          "disagreeing_pairs": pairs,
                          "any_plan_certified": any_cert},
                         indent=2, default=str))
        return 0
    head = ("sqi", "acc", "ord", "str", "res", "cost", "solve_s")
    print(f"{'plan':<28}{'score':>6}{'cert':>6}  {'provenance':<22}"
          + "".join(f"{h:>9}" for h in head))
    def cell(value):
        return f"{value:9.3f}" if isinstance(value, (int, float)) else f"{'-':>9}"

    for entry in entries:
        k, c, s = entry["kernel"], entry["components"], entry["kernel"]["summary"]
        print(f"{entry['plan']:<28}{str(k['score'] or '-'):>6}"
              f"{('yes' if k.get('certified') else 'no'):>6}  "
              f"{str(k['provenance'] or '-'):<22}{cell(entry['sqi'])}"
              + "".join(cell(c[n]) for n in ("accuracy", "order", "structure",
                                             "consistency", "cost"))
              + cell(s.get("solve_time_s")))
    # A softened score changes the order silently otherwise: the `score` column
    # prints what the kernel recorded, and `ranked_score` may have ranked on a
    # different number. Say which plans and why -- a rule that moves a winner and
    # leaves no trace is the defect `decided_by` exists to prevent.
    for entry in entries:
        lifted, softened = ranking.ranked_score(entry, tol, pool)
        if softened is not None:
            print(f"note: {entry['plan']} is ranked at "
                  f"{lifted:.0f}, not the {softened:.0f} it "
                  f"scored: the only cap binding it is one the kernel recorded as "
                  f"{ranking.UNRUNNABLE_CAP_MARKER!r} -- a check that could not run "
                  f"on this plan -- and its accuracy is resolved, so the cap does "
                  f"not outrank the index (ranking.ranked_score). The recorded score "
                  f"and `certified` are unchanged.")
    best = entries[0]
    # F7. An exhausted ranking key is not a ranking. Where the key that separated
    # the winner from the runner-up is `solve_time_s`, the ranker reported that the
    # pool is indistinguishable on everything it can measure and then shipped the
    # fastest plan -- which is a defensible default and an indefensible silence. It
    # decided three of the ten BENCHOP winners, and its absence from the record is
    # what made the analysis that found it expensive.
    disagreeing, any_certified = ranking.unbroken_disagreement(entries)
    refused = bool(disagreeing) and not any_certified
    decided = (ranking.decided_by(best, entries[1], pool) if len(entries) > 1
               else "sole plan")
    if refused:
        decided = "cross_plan_disagreement (no winner)"
        print(f"\nbest: NONE -- the pool disagrees and nothing breaks the tie   "
              f"decided_by: {decided}")
    else:
        print(f"\nbest: {best['plan']}   decided_by: {decided}")
    if dropped:
        print(f"note: the index above is over {', '.join(shared)} only. "
              f"{', '.join(dropped)} did not resolve on every plan in this pool, and "
              f"a component no comparison was made on does not decide one -- see "
              f"ranking.comparable_keys. Each plan's own index, over whatever it "
              f"measured, is "
              + ", ".join(f"{e['plan']}={e['sqi_plan']:.3f}" if e['sqi_plan'] is not None
                          else f"{e['plan']}=-" for e in entries) + ".")
    if refused:
        worst = max(disagreeing, key=lambda d: d.get("rel_diff") or 0.0)
        print(f"REFUSED: the kernel capped every plan in this pool on "
              f"cross_plan_disagreement and no plan certified, so there is no winner "
              f"to declare. Worst pair: {worst['plan']!r} vs {worst['other']!r} differ "
              f"by {worst['rel_diff']} against a tolerance of {worst['tol']}.\n"
              f"         Two plans that each converge, to different answers, is a wrong "
              f"coefficient or a sign error in one of them, and the difference does not "
              f"say which. Run a third scheme family or a refine cycle; do not ship the "
              f"top row of this table.\n"
              f"         The ordering above is printed for diagnosis only -- on H08 the "
              f"plan that topped it was the *least* accurate of the three on the "
              f"harness's own statistic (0.061 against 0.020), which is what declaring "
              f"a winner here costs.")
    if decided in ("solve_time_s", "iter", "tie"):
        print(f"warning: the winner was not chosen on quality -- score, provenance "
              f"and the index are all tied and `{decided}` broke it. Spend one "
              f"measurement on the pool rather than reading this as a ranking.")

    # F13. The snap in `ranking.headroom_decades` already refuses an error estimate
    # finer than the plan's own sampling noise, and it does it silently, inside a
    # component. Where the gap is large the plan did not measure its own accuracy at
    # all -- on `sde_sabr_cev_call_ii` the Monte-Carlo standard error on the graded
    # moment is 18-28% relative against a reported estimate 25-38x smaller, every
    # plan recorded `resolved: false`, and the pool shipped anyway. Say it here,
    # where a human reads it.
    for entry in entries:
        summary = entry["kernel"]["summary"]
        est, se = summary.get("estimated_rel_error"), summary.get("mc_se_rel")
        if not isinstance(est, (int, float)) or not isinstance(se, (int, float)):
            continue
        # ...unless something since resolved it. The seed study and the refinement
        # both exist to answer exactly this complaint, and a warning that keeps
        # firing after the measurement it asks for has been made teaches the reader
        # to ignore it. `accuracy_is_resolved` is the same predicate the key uses, so
        # the table and the ranking cannot disagree about one pool.
        if ranking.accuracy_is_resolved(summary):
            continue
        if est > 0.0 and se > 2.0 * est:
            print(f"warning: {entry['plan']} reports estimated_rel_error "
                  f"{est:.3g} against a Monte-Carlo standard error of {se:.3g} "
                  f"({se / est:.0f}x larger)" + (
                      " and resolved: false" if summary.get("resolved") is False
                      else "") + " -- its accuracy is unmeasured at this path count, "
                  "not good")

    # A block written before a field existed is not a plan that lacks the property,
    # and a ranking run on one is reading less than it looks like it is. Say which
    # inputs were missing rather than printing a confident order over `-` columns.
    stale = sorted({name for name, field in (("order", "design_order"),
                                             ("structure", "invariant_worst_headroom"),
                                             ("cost", "solve_time_s"))
                    if all(p.get(field) is None for p in pool)})
    if stale:
        print(f"note: no plan's <metrics> block carries the input for {', '.join(stale)}"
              f" -- the index is the mean of the rest. Re-run `evaluate` to refresh.")
    # ...except that on an SDE "re-run evaluate" was false advice until F17. The
    # field was set by the PDE driver alone, so `design_order` was absent from all
    # 88 metrics blocks in `workspace/` and `ranking.order` -- a quarter of the
    # index by weight -- had never fired on anything. A plan evaluated before F17
    # needs its `scheme_family` declared as well as a re-evaluate.
    if "order" in stale and any(str(p.get("kind") or "") == "sde"
                                or p.get("mc_se_rel") is not None for p in pool):
        print("note: on an SDE `design_order` comes from a declared `scheme_family` "
              "or a spec `expected_strong_order` -- re-running `evaluate` alone will "
              "not supply it (F17).")
    return 0


#: The shape of each ``evaluation_thresholds`` key whose value is a nested
#: declaration instead of a number, keyed by the name the kernel reads. Scanned out
#: of source like the scalar keys, but the *shape* cannot be, so it is stated here
#: and :func:`_spec_vocabulary` reports only keys the scan actually found -- an entry
#: that stops being read disappears from the output rather than going stale.
STRUCTURED_THRESHOLDS = {
    "functionals": ('{"<name>": {"rel_tol": <float>, "gate": <bool>}} -- a scalar '
                    'the solver reports in its `functionals` dict, checked across '
                    'the dt ladder. Use this for any quantity the problem states '
                    'its own tolerance on (a price, a hitting probability, an '
                    'integrated flux). `gate: true` makes a breach a hard finding; '
                    '`rel_tol` is that quantity\'s own tolerance, not the '
                    'moment tolerance.'),
}


#: Fields a plan declares in its own ``SOLUTION.md`` frontmatter, which the kernel
#: reads through ``plan_meta.read``. Reported alongside the spec vocabulary because
#: the agent asking "what may I declare?" does not care which file the answer lives
#: in, and because one of these was undiscoverable in practice: see
#: ``crn.EXACT_SAMPLING_FAMILIES`` for the B03 run where a correct Andersen-QE plan
#: was scored 3 for a near-zero strong order it could have had excused.
PLAN_FRONTMATTER = {
    "scheme_family": ("one of the families below. Declared and never inferred from "
                      "the plan slug; an undeclared family widens the order band "
                      "to one-sided rather than earning anything."),
    "spatial_order": "PDE only: the scheme's design order, an integer.",
    "exact_sampling_components": (
        "state indices whose step draws its own randomness instead of consuming the "
        "supplied Brownian increment -- `0, 1` or `[0]`. THE TEST IS "
        "NON-CONSUMPTION, NOT EXACTNESS: the name reads narrower than the rule. "
        "Declare it for `exact-transition` and `quadratic-exponential` schemes alike "
        "-- non-central chi-squared, Broadie-Kaya, and Andersen QE's variance leg, "
        "which is a moment-matched approximation to the exact law and not an exact "
        "draw from it, yet samples fresh normals and uniforms each step and so "
        "cannot consume the increment either way. Such a step makes the CRN ladder "
        "read a strong order near zero on a scheme carrying no discretization error "
        "at all, and the order study FAILS the plan unless this is declared. "
        "Declaring it makes the order study abstain on those components -- which "
        "forfeits its evidence and is not a pass, but is far better than the "
        "failure. Never declare it for a component you stepped with the supplied "
        "increments: there the near-zero order is a real defect."),
}


def _kernel_sources():
    """Every non-test kernel module, for the registries scanned out of source."""
    import glob
    root = os.path.dirname(os.path.abspath(__file__))
    return [path for path in sorted(glob.glob(os.path.join(root, "**", "*.py"),
                                              recursive=True))
            if f"{os.sep}tests{os.sep}" not in path]


def _spec_vocabulary(as_json) -> int:
    """Print the closed sets a spec may name, read out of the kernel itself.

    The formulator is told that a gated invariant must be a name the kernel
    implements, that a terminal law must be one it can build, and that a threshold it
    sets has to be one something reads. It was never told *which*, so it went and read
    ``verifylib/`` to find out: on the B03 Sonnet run that cost 56 shell calls and
    about 130k tokens of accumulated context, re-billed on every one of its 119 turns.
    This command answers the same question in one call, and because it reports the
    live registries rather than a hand-kept list it cannot drift away from them.
    """
    from verifylib.kernel import invariants, plan_meta
    from verifylib.kernel.sde import laws

    # Two shapes, and missing the second one had a cost. The scalar keys are read as
    # `thresholds.get("key")` / `cfg.pick("key")`; the *structured* ones are read as
    # `(thresholds or {}).get("key")` and carry a nested declaration rather than a
    # number. The first cut of this command matched only the scalar shape, so
    # `functionals` -- which both drivers wire into `functionals.run_declared` -- was
    # absent from the output. Measured on the B03 Sonnet run: the formulator ran this
    # command, did not find a per-functional tolerance key, and recorded B03's three
    # price gates as `ambiguous` R23/R24 ("No evaluation_thresholds key exists"). The
    # kernel then never measured the only quantity the problem is graded on, which
    # left two plans tied at score 3 and sent the tie to a ladder self-estimate that
    # preferred the worse scheme. A vocabulary that under-reports is worse than none:
    # the agent trusts it and stops looking.
    scalar = re.compile(r'(?:thresholds\.get|cfg\.pick)\("([a-z_0-9]+)"')
    structured = re.compile(r'\(\s*thresholds\s+or\s+\{\}\s*\)\.get\("([a-z_0-9]+)"')
    thresholds, nested = set(), set()
    for path in _kernel_sources():
        with open(path) as fh:
            text = fh.read()
        thresholds.update(scalar.findall(text))
        nested.update(structured.findall(text))
    thresholds = sorted(thresholds | nested)
    vocab = {
        "invariants": {
            name: {"side": inv.side, "needs": inv.needs,
                   "parameters": sorted(inv.params),
                   "default_tol": inv.default_tol,
                   "summary": inv.summary}
            for name, inv in sorted(invariants.INVARIANTS.items())
        },
        "terminal_laws": sorted(laws.BUILDERS),
        "scheme_families": {"pde": list(plan_meta.PDE_FAMILIES),
                            "sde": list(plan_meta.SDE_FAMILIES)},
        "evaluation_threshold_keys": thresholds,
        "plan_frontmatter": dict(PLAN_FRONTMATTER),
        "structured_threshold_keys": {
            key: STRUCTURED_THRESHOLDS[key]
            for key in sorted(nested) if key in STRUCTURED_THRESHOLDS
        },
    }

    if as_json:
        print(json.dumps(vocab, indent=2, sort_keys=True))
        return PASS

    print("Gateable invariant names (verification.invariants[].name).")
    print("Anything not on this list is not gateable -- record it as `ambiguous`.\n")
    for name, inv in vocab["invariants"].items():
        print(f"  {name:24s} [{inv['side']}, needs {inv['needs']}, "
              f"tol {inv['default_tol']:g}]")
        print(f"      {inv['summary']}")
        print(f"      parameters: {', '.join(inv['parameters'])}")
    print(f"\nTerminal laws (verification.terminal_law.type): "
          f"{', '.join(vocab['terminal_laws'])}")
    print("\nFields the plan declares in SOLUTION.md frontmatter:")
    for key, help_text in vocab["plan_frontmatter"].items():
        print(f"  {key}: {help_text}")
    print(f"\nScheme families -- PDE: {', '.join(vocab['scheme_families']['pde'])}")
    print(f"                  SDE: {', '.join(vocab['scheme_families']['sde'])}")
    print("\nevaluation_thresholds keys the kernel reads. A key not listed here is "
          "written\nand never read, so setting it changes nothing:")
    for key in vocab["evaluation_threshold_keys"]:
        print(f"  {key}")
    if vocab["structured_threshold_keys"]:
        print("\nOf those, these take a nested declaration rather than a number. A "
              "quantity the\nproblem states a tolerance on is carried here -- it is "
              "not `ambiguous` just because\nit is not a scalar threshold:")
        for key, help_text in vocab["structured_threshold_keys"].items():
            print(f"  {key}: {help_text}")
    return PASS


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__, file=sys.stderr)
        return 1
    command, args = argv[0], argv[1:]
    as_json = "--json" in args
    flags = [a for a in args if a.startswith("--")]
    args = [a for a in args if not a.startswith("--")]

    if command == "hook":
        if not args or args[0] not in HOOKS:
            print(f"hook takes one of {sorted(HOOKS)}", file=sys.stderr)
            return 1
        try:
            return HOOKS[args[0]](_read_payload())
        except Exception as exc:  # noqa: BLE001
            # A guard that crashes must not take the session with it.
            print(f"verifylib hook error ({type(exc).__name__}: {exc})", file=sys.stderr)
            return PASS

    if command == "check-spec":
        return _report(gate.check_spec_file(args[0]), as_json)
    if command == "check-solver":
        return _report(gate.check_solver_file(args[0]), as_json)
    if command == "check-review":
        return _report(gate.check_review_file(args[0]), as_json)
    if command in ("gate", "check-workspace"):
        return _report(gate.check_workspace(args[0] if args else "workspace"), as_json)
    if command == "evaluate":
        if not args:
            print("evaluate takes a plan directory", file=sys.stderr)
            return 1
        return _evaluate(args[0], as_json)
    if command == "spec-vocabulary":
        return _spec_vocabulary(as_json)
    if command == "rank":
        return _rank(args[0] if args else "workspace", as_json=as_json)
    if command == "compare":
        if len(args) != 2:
            print("compare takes two plan directories", file=sys.stderr)
            return 1
        N = next((int(f.split("=", 1)[1]) for f in flags if f.startswith("--N=")), None)
        return _compare(args[0], args[1], N=N, no_record="--no-record" in flags,
                        as_json=as_json)

    print(f"unknown command {command!r}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
