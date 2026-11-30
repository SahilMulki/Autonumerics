"""Calibrate `crn.strong_error` against the error the harness actually grades.

`crn.strong_error` estimates a plan's pathwise error from the CRN ladder's own
differences, by Richardson: if ``e(dt) ~ C dt^p`` then ``X(dt) - X(dt/2)`` is
``C dt^p (1 - 2^-p)``, so dividing the difference by ``1 - 2^-p`` recovers the error.
Measured against the harness on N01's three plans it came out 2.1x to 4.2x high with a
bias that grows as ``p`` falls, so it ranks and does not gate
(`docs/plan-harden-notable.md` §5 item 5, deliverable B). Three things had to be
settled before it could: **the norm** against the harness's RMS, **the Richardson
factor's validity** for a strong error at low ``p``, and **the heavy-tail behaviour**
of the sample mean the difference is.

This module settles all three by measurement rather than by argument, and it can,
because a pathwise problem has something no other route has: a truth on the very path
the solver was handed. `crn.ladder_spec` at the graded ``dt`` puts the graded step at
the ladder's coarse end, and the truth is then a function of that level's own payload,
so the ladder difference and the true error are measurable on the same paths in one
pass, for any plan with a `solver.py`.

On **five of the ten** that payload is byte-identical to `verify.sde_pathwise_crn`'s
graded one, so the sample is the harness's own: N01, where `crn.with_sub_increments`
pushes the fine grid to the spec's resolution, and M05-M08, where the kernel's
``Nt0 * 4`` happens to equal `pathwise_fine_steps`. On the other five the kernel draws
on a different fine grid, so the sample is another draw of the same law -- measured, up
to 8.7% apart at 1000 paths on the heavy-tailed `sde_sciml_linear_ito`. The calibration
is sound either way, since both sides of each row come from the same draw; what it
means is that the bound is a bound on the error of the sample the kernel ran, and the
three tightest rows were re-checked against the harness's own draw (1.0005 to 1.0014).

Ten problems are graded this way -- the eight SciML ones plus N01 and N02 -- which is
the calibration set, and **nine of the ten carry an exact truth** rather than a
reference with an error of its own. It costs no model calls: it re-runs solvers
that are already written.

Run:  uv run python benchmark/strong_error_study.py --problems M01 M02 --json out.json
      uv run python benchmark/strong_error_study.py --all --paths 1000
      uv run python benchmark/strong_error_study.py --show out.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "benchmark")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import problems as _problems  # noqa: E402
import verify as V  # noqa: E402

from verifylib.kernel import sandbox  # noqa: E402
from verifylib.kernel.sde import crn  # noqa: E402

#: Ladder levels, matching `driver._order_study`'s default and `strong_order`'s
#: requirement of three.
LEVELS = 3


def pathwise_problems():
    """``[problem]`` for every problem the harness grades path by path."""
    return [p for p in _problems.PROBLEMS if p.get("ground_truth_kind") == "pathwise"]


def ladder(problem, num_paths):
    """``(payloads, detail)`` for one problem's CRN ladder at the graded ``dt``.

    Level 0 is the graded step, so the error being bounded is the one the problem is
    scored on rather than one at a step nobody ran. Whether it is also the harness's
    own *sample* depends on whether the two fine grids coincide, which on this suite
    is five problems of ten; see the module docstring and
    `benchmark/tests/test_strong_error_study.py`.
    """
    dt0, T = V.sde_verify_dt(problem), float(problem["T"])
    m = V.sde_noise_dimension(problem)
    payloads = crn.ladder_spec(num_paths, dt0, T, levels=LEVELS,
                               seed=int(problem["seed"]), m=(m if m > 1 else None))
    sub = problem.get("pathwise_substeps")
    if sub:
        payloads, detail = crn.with_sub_increments(payloads, dt0 / float(sub))
        return payloads, detail
    return payloads, None


def truth_for(problem, payload):
    """The graded truth on ``payload``'s path: exact where the problem has one.

    Which it is matters for reading the numbers below. An **exact** truth has no error
    of its own, so ``E0`` is the scheme's error and nothing else. A **reference** truth
    carries `pathwise_reference_error`, and the finer ladder levels are the ones it
    contaminates first -- N01's two Lévy-area plans measure a *true* order of 0.51
    against a reference whose own error is 0.002, not because they converge at 1/2 but
    because by the finest level their error and the reference's are the same size.
    """
    kind = V._pathwise_truth_kind(problem)
    if kind == "exact":
        W_T, _, _ = V._pathwise_W(payload, None)
        return np.asarray(V._sde_pathwise_truth(problem, float(problem["T"]), W_T),
                          dtype=float), kind
    if kind == "reference":
        return V._sde_pathwise_reference(problem, payload), kind
    return None, kind


def _l1(v):
    return float(np.mean(np.abs(v)))


def _l2(v):
    return float(np.sqrt(np.mean(np.asarray(v, dtype=float) ** 2)))


def _orient(problem, x, n):
    x = np.asarray(x, dtype=float)
    return V._orient_paths(x, n) if int(problem["state_dimension"]) > 1 else x


def _corr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.std() <= 0.0 or b.std() <= 0.0:
        return None
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def _exact_component(problem, levels, truth):
    """Which components are integrated exactly by every scheme here, as a mask.

    Not cosmetic: N01's S is ``S_0 + mu t + W2`` and every scheme reproduces it to
    rounding, so its ladder difference is 1e-16 and its *fitted order* is -2.8. Pooling
    it in is what the harness does and so is measured; reading a per-component estimate
    off it is meaningless, and `strong_error` already abstains there via
    `crn.at_roundoff`.
    """
    out = []
    for c in range(truth.shape[1] if truth.ndim > 1 else 1):
        col = [x[:, c] if x.ndim > 1 else x for x in levels]
        ref = truth[:, c] if truth.ndim > 1 else truth
        out.append(_l2(col[0] - ref) <= crn.ROUNDOFF_REL * max(_l2(ref), 1e-300) * 1e3)
    return out


def measure(problem, plan_dir, num_paths, *, timeout_s=300):
    """One plan's ladder, its true errors, and every candidate estimator.

    Returns a record, or ``{"skipped": reason}``. Pooled statistics are over paths
    **and components together**, which is what `verify._rel_l2_over_paths` grades: it
    takes `np.mean` over the whole ``(paths, d)`` array. The kernel's own estimate is
    per-component and worst-of, which is a different quantity -- see `norm_penalty`.
    """
    solver = os.path.join(plan_dir, "solver.py")
    if not os.path.exists(solver):
        return {"skipped": "no solver.py"}
    payloads, sub_detail = ladder(problem, num_paths)
    truth, kind = truth_for(problem, payloads[0])
    if truth is None:
        return {"skipped": f"no pathwise truth: {kind}"}
    T = float(problem["T"])

    levels, wall = [], 0.0
    for payload in payloads:
        got = sandbox.run(plan_dir, "sde",
                          {"num_paths": num_paths, "dt": payload["dt"], "T": T,
                           "seed": int(problem["seed"])},
                          crn=payload, timeout_s=timeout_s)
        wall += float(got.get("wall_s") or 0.0)
        if got["status"] != "ok":
            return {"skipped": f"level dt={payload['dt']:.3g} crashed: "
                               f"{got.get('reason')}", "wall_s": round(wall, 1)}
        levels.append(_orient(problem, got["result"]["terminal_paths"], num_paths))

    truth = np.asarray(truth, dtype=float)
    if truth.shape != levels[0].shape:
        return {"skipped": f"truth {truth.shape} vs solver {levels[0].shape}"}

    # --- pooled, in the harness's own norm --------------------------------------
    scale = _l2(truth)
    e = [x - truth for x in levels]
    d01, d12, d02 = levels[0] - levels[1], levels[1] - levels[2], levels[0] - levels[2]
    rec = {
        "truth_kind": kind, "paths": int(num_paths), "wall_s": round(wall, 1),
        "graded_dt": float(payloads[0]["dt"]),
        "sub_steps_finest": (sub_detail or {}).get("sub_steps_finest_level"),
        # The harness's number, recomputed here from the same call it grades, so a
        # drift between this study and `verify.py` shows up as a disagreement rather
        # than as a calibration result.
        "harness_rel_err": V._rel_l2_over_paths(levels[0], truth),
        "pooled": {
            "scale_l2": scale, "scale_l1": _l1(truth),
            "E": [_l2(v) / scale for v in e],
            "D01": _l2(d01) / scale, "D12": _l2(d12) / scale,
            "D02": _l2(d02) / scale,
            "D01_l1_over_l1": _l1(d01) / _l1(truth),
            # The three correlations the Richardson factor is silently a claim about.
            # ``rho01 = 1`` is exactly the assumption ``e(dt) = C dt^p`` with a
            # deterministic C makes, and it is the one being tested.
            "rho01": _corr(e[0], e[1]), "rho12": _corr(e[1], e[2]),
            "rho02": _corr(e[0], e[2]),
            # Measurable without the truth, which is what makes it a candidate input
            # to an estimator rather than a diagnostic.
            "corr_d01_d12": _corr(d01, d12),
            # Fourth moment of the pooled difference over its second, squared: 3 for a
            # Gaussian. This is the heavy-tail question, in the norm that is graded.
            "kurtosis_d01": float(np.mean(d01 ** 4) / max(np.mean(d01 ** 2), 1e-300) ** 2),
            "kurtosis_e0": float(np.mean(e[0] ** 4) / max(np.mean(e[0] ** 2), 1e-300) ** 2),
        },
    }
    pooled = rec["pooled"]
    # The production candidate: everything a gate would have, and nothing it would
    # not. The scale is the **finest level**, not the truth, because the kernel has
    # no truth; and the order carries its own standard error, by the delta method on
    # the two squared norms, so the bound can be taken at the conservative end of the
    # fit rather than at its point value.
    gscale = _l2(levels[-1])
    g01, g12 = _l2(d01) / gscale, _l2(d12) / gscale
    pooled["graded_scale_l2"] = gscale
    pooled["scale_ratio"] = gscale / scale if scale > 0.0 else None
    pooled["G01"], pooled["G12"] = g01, g12
    if g01 > 0.0 and g12 > 0.0:
        # var(log2(||d||)) for an RMS norm: ||d||^2 is a sample mean of d^2, so the
        # delta method on that mean carries through the sqrt and the log. The two
        # share the middle level, so the covariance term is kept for the same reason
        # `strong_order` keeps it.
        q01, q12 = (d01 ** 2).ravel(), (d12 ** 2).ravel()
        n = len(q01)
        m01, m12 = float(np.mean(q01)), float(np.mean(q12))
        cov = np.cov(q01, q12, ddof=1) / n
        var = (cov[0, 0] / m01 ** 2 + cov[1, 1] / m12 ** 2
               - 2.0 * cov[0, 1] / (m01 * m12)) / (2.0 * math.log(2.0)) ** 2
        pooled["se_p_graded"] = float(math.sqrt(max(float(var), 0.0)))
    pooled["p_graded"] = -math.log2(g12 / g01) if g01 > 0.0 and g12 > 0.0 else None
    r = pooled["D12"] / pooled["D01"] if pooled["D01"] > 0.0 else None
    pooled["r_ladder"] = r
    pooled["p_ladder"] = (-math.log2(r) if r and r > 0.0 else None)
    true_r = (pooled["E"][1] / pooled["E"][0]) if pooled["E"][0] > 0.0 else None
    pooled["r_true"] = true_r
    pooled["p_true"] = (-math.log2(true_r) if true_r and true_r > 0.0 else None)
    # What the inflation factor would have to be to land on the truth, from each of
    # the two differences a ladder gives. This is the calibration target.
    pooled["inflation_needed_D01"] = (pooled["E"][0] / pooled["D01"]
                                      if pooled["D01"] > 0.0 else None)
    pooled["inflation_needed_D02"] = (pooled["E"][0] / pooled["D02"]
                                      if pooled["D02"] > 0.0 else None)

    # --- per component, as the kernel reads it ----------------------------------
    cols = []
    nd = levels[0].shape[1] if levels[0].ndim > 1 else 1
    exact_mask = _exact_component(problem, levels, truth)
    for c in range(nd):
        col = [x[:, c] if x.ndim > 1 else x for x in levels]
        ref = truth[:, c] if truth.ndim > 1 else truth
        strong, detail = crn.strong_order(col, 0)
        est = crn.strong_error(detail, strong)
        cols.append({
            "component": c, "exact": bool(exact_mask[c]),
            "fitted_order": strong, "se_order": detail.get("se_order"),
            "se_frac": (detail["se_s0"] / detail["s0"]
                        if detail.get("se_s0") and detail.get("s0") else None),
            "kernel_est": est.get("rel_err"), "kernel_reason": est.get("reason"),
            # The same component's true error in the kernel's own normalisation
            # (per component, not pooled), so the estimator can be judged against the
            # quantity it is actually estimating before the pooling question is added.
            "true_rel_l2_percomp": (_l2(col[0] - ref) / _l2(ref)
                                    if _l2(ref) > 0.0 else None),
            "true_rel_l1_percomp": (_l1(col[0] - ref) / _l1(ref)
                                    if _l1(ref) > 0.0 else None),
        })
    rec["components"] = cols
    # The shipped bound, called on the same levels, so this file measures the code
    # that gates rather than a second copy of its formula. Everything above is the
    # calibration evidence; this is the thing being calibrated.
    rec["bound"] = crn.graded_error_bound(levels)
    rec["bound_ratio"] = ((rec["bound"]["rel_err"] / rec["harness_rel_err"])
                          if rec["bound"].get("rel_err") and rec["harness_rel_err"]
                          else None)
    live = [c for c in cols if not c["exact"] and c["kernel_est"] is not None]
    rec["kernel_worst"] = max((c["kernel_est"] for c in live), default=None)
    rec["kernel_worst_ratio"] = (rec["kernel_worst"] / rec["harness_rel_err"]
                                 if rec["kernel_worst"] and rec["harness_rel_err"]
                                 else None)
    # The three factors that ratio decomposes into, each measured on its own, so the
    # 2-4x is attributed rather than merely reproduced.
    binding = max(live, key=lambda c: c["kernel_est"], default=None)
    if binding is not None and rec["harness_rel_err"]:
        rec["decomposition"] = {
            "component": binding["component"],
            # (1) per-component vs pooled: what the harness's pooling does to the
            #     number, with everything else held fixed.
            "pooling": (binding["true_rel_l2_percomp"] / rec["harness_rel_err"]
                        if binding["true_rel_l2_percomp"] else None),
            # (2) L1 vs the graded L2, on the same component.
            "norm": (binding["true_rel_l1_percomp"] / binding["true_rel_l2_percomp"]
                     if binding["true_rel_l2_percomp"] else None),
            # (3) the Richardson factor against the one that would have been right.
            "richardson": ((1.0 / (1.0 - 2.0 ** -float(binding["fitted_order"])))
                           / pooled["inflation_needed_D01"]
                           if binding["fitted_order"] and pooled["inflation_needed_D01"]
                           else None),
        }
    return rec


def candidates(pooled):
    """``{name: (estimate, upper)}`` for each candidate replacement, pooled and in L2.

    * ``richardson`` is the shipped rule's factor in the graded norm: ``1/(1 - r)``,
      which is the ``rho01 = 1`` limit of the exact relation below.
    * ``decorrelated`` inverts the measured relation exactly. ``D01^2 = E0^2 (1 + r^2 -
      2 rho r)``, so ``E0 = D01 / sqrt(1 + r^2 - 2 rho r)`` -- at ``rho = 1`` that *is*
      ``1/(1-r)``, and at ``rho = 0`` it is ``1/sqrt(1+r^2)``, which is below 1. It
      needs a ``rho`` the ladder cannot see, so it is the ceiling a correct estimator
      could reach, not an estimator.
    * ``bracket`` needs nothing unmeasurable. ``e0 = (X0 - X2) + e2`` and
      ``|e2| = r^2 |e0|`` in norm, so the triangle inequality gives
      ``D02/(1 + r^2) <= E0 <= D02/(1 - r^2)`` outright, whatever the correlation is.
      Its upper end is the only candidate here that is a **bound** rather than a point
      estimate, which is what a gate needs.
    """
    r = pooled.get("r_ladder")
    out = {}
    if not r or r <= 0.0 or r >= 1.0:
        return out
    d01, d02 = pooled["D01"], pooled["D02"]
    out["richardson"] = (d01 / (1.0 - r), None)
    rho = pooled.get("rho01")
    if rho is not None:
        denom = 1.0 + r * r - 2.0 * rho * r
        if denom > 0.0:
            out["decorrelated"] = (d01 / math.sqrt(denom), None)
    out["bracket"] = (d02 / (1.0 + r * r), d02 / (1.0 - r * r))
    out["difference_only"] = (d01, None)
    # The gate candidate, in the graded norm and against the graded scale, with the
    # order taken `ci_mult` standard errors **low** -- a smaller p is a larger r is a
    # looser bound, so the conservative end of the fit is the low end. This is the
    # only entry here that a certification could read.
    g01, p, se = (pooled.get("G01"), pooled.get("p_graded"),
                  pooled.get("se_p_graded"))
    if g01 and p is not None:
        point = 2.0 ** -p
        if point < 1.0:
            out["gate_point"] = (g01 / (1.0 - point), None)
        if se is not None:
            lo = 2.0 ** -max(p - crn.ORDER_CI_MULT * se, 1e-9)
            if lo < 1.0:
                out["gate_ci"] = (g01 / (1.0 - lo), None)
    return out


def study(problem, plans_dir, num_paths, *, timeout_s=300):
    """Every plan of one problem. ``[(plan_name, record)]`` in directory order."""
    rows = []
    if not os.path.isdir(plans_dir):
        return rows
    for name in sorted(os.listdir(plans_dir)):
        d = os.path.join(plans_dir, name)
        if os.path.isdir(d):
            rows.append((name, measure(problem, d, num_paths, timeout_s=timeout_s)))
    return rows


def _fmt(v, spec=".4g"):
    return "--" if v is None else format(v, spec)


def show(rows):
    """One line per plan, plus the candidate table. Returns the summary dict."""
    ratios = {}
    print(f"{'problem/plan':52s} {'graded':>9s} {'kernel':>9s} {'x':>6s} "
          f"{'p_lad':>6s} {'p_true':>6s} {'rho01':>6s} {'infl':>6s} {'kurt':>6s}")
    for label, rec in rows:
        if rec.get("skipped"):
            print(f"{label:52s} {rec['skipped']}")
            continue
        p = rec["pooled"]
        print(f"{label:52s} {_fmt(rec['harness_rel_err']):>9s} "
              f"{_fmt(rec['kernel_worst']):>9s} "
              f"{_fmt(rec['kernel_worst_ratio'], '.2f'):>6s} "
              f"{_fmt(p['p_ladder'], '.3f'):>6s} {_fmt(p['p_true'], '.3f'):>6s} "
              f"{_fmt(p['rho01'], '.3f'):>6s} "
              f"{_fmt(p['inflation_needed_D01'], '.3f'):>6s} "
              f"{_fmt(p['kurtosis_d01'], '.1f'):>6s}")
        for name, (est, upper) in candidates(p).items():
            truth = p["E"][0]
            if truth and truth > 0.0:
                ratios.setdefault(name, []).append(est / truth)
                if upper is not None:
                    ratios.setdefault(name + ":upper", []).append(upper / truth)
        if rec["kernel_worst_ratio"]:
            ratios.setdefault("shipped(worst-component,L1)", []).append(
                rec["kernel_worst_ratio"])
        if rec.get("bound_ratio"):
            ratios.setdefault("crn.graded_error_bound", []).append(rec["bound_ratio"])

    print(f"\n{'candidate':34s} {'n':>3s} {'min':>8s} {'median':>8s} {'max':>8s} "
          f"{'spread':>7s}")
    summary = {}
    for name, vals in sorted(ratios.items()):
        vals = sorted(v for v in vals if v is not None and math.isfinite(v))
        if not vals:
            continue
        lo, hi = vals[0], vals[-1]
        med = vals[len(vals) // 2]
        summary[name] = {"n": len(vals), "min": lo, "median": med, "max": hi,
                         "spread": hi / lo if lo > 0 else None}
        print(f"{name:34s} {len(vals):3d} {lo:8.3f} {med:8.3f} {hi:8.3f} "
              f"{(hi / lo if lo > 0 else float('nan')):7.2f}")
    print("\nratios are estimate / true pooled error; 1.0 is exact, >1 conservative")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--problems", nargs="*", help="problem ids (default: --all)")
    ap.add_argument("--all", action="store_true", help="every pathwise-graded problem")
    ap.add_argument("--tree", default="workspace",
                    help="workspace tree holding the plans (default: workspace). "
                         "The notable entries' frozen plans are under "
                         "docs/notable-frozen-v5/workspace.")
    ap.add_argument("--paths", type=int, default=None,
                    help="paths per level (default: the problem's graded num_paths, "
                         "which is what makes `harness_rel_err` the graded number)")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--json", metavar="PATH")
    ap.add_argument("--show", metavar="PATH", help="re-print a saved run and exit")
    args = ap.parse_args(argv)

    if args.show:
        saved = json.loads(pathlib.Path(args.show).read_text())
        show([(r["label"], r["record"]) for r in saved["rows"]])
        return 0

    wanted = set(args.problems or [])
    chosen = [p for p in pathwise_problems() if args.all or p["id"] in wanted]
    if not chosen:
        ap.error("pass --all or --problems with pathwise-graded ids "
                 f"({', '.join(p['id'] for p in pathwise_problems())})")

    rows = []
    for problem in chosen:
        tree = pathlib.Path(args.tree)
        plans = tree / problem["slug"] / "plans"
        paths = int(args.paths or problem["num_paths"])
        for name, rec in study(problem, str(plans), paths, timeout_s=args.timeout):
            rows.append({"label": f"{problem['id']}/{name}", "id": problem["id"],
                         "slug": problem["slug"], "plan": name, "record": rec})
        if not (tree / problem["slug"] / "plans").is_dir():
            rows.append({"label": f"{problem['id']}/-", "id": problem["id"],
                         "slug": problem["slug"], "plan": None,
                         "record": {"skipped": f"no plans under {plans}"}})

    summary = show([(r["label"], r["record"]) for r in rows])
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(
            {"tree": args.tree, "paths": args.paths, "summary": summary,
             "rows": rows}, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
