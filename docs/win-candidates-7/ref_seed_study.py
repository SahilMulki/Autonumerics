"""Re-grade M1's seven reference solvers at the SAME 16 seeds the Opus column was
resolved on, and measure the 1-D vs 2-D gap as a PAIRED statistic.

Two reasons this is not optional for M1, where for L1 it was a tidiness measure.

First, the ladder in BUILD.md section 3 was measured at the probe's own 24 seeds,
and `docs/win-candidates-all/paired_all.py` establishes that a ratio of medians is
a different statistic from the paired geometric mean (on D04, 1.70x against the
recorded 2.409x). Both sides belong on `verify.seed_study_seeds()`.

Second, and specific to this entry: the 1-D rung is only 1.36x, which is BELOW the
seed-to-seed spread of the rungs it sits between. At the contract seed `r3` grades
WORSE than `r1` (0.00245x vs 0.00153x of gate) -- the lever inverts on a single
draw. A claim that the 1-D form of the lever is worth little and the 2-D form a
great deal is therefore only legible per-seed, which is what `gaps` below reports:
for each ordered pair of rungs, the geometric mean of the 16 per-seed ratios plus a
two-sided sign test, the same reduction the cross-batch table uses for the columns.

**No API spend**: every solver here is one I wrote, already on disk.
"""
import json
import os
import sys

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import numpy as np               # noqa: E402
import problems as P             # noqa: E402
import runner                    # noqa: E402
import verify as V               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ref_seed_study.json")
REFS = ["r0-naive", "r1-conditional", "r3-strat-a-1d", "r4-strat-ab-2d",
        "r5-cv-2d", "euler-naive", "hazard-quadrature"]
# The pairs that carry the entry's question, as (numerator, denominator): a ratio
# above 1 means the denominator is the better estimator.
GAPS = [("r1-conditional", "r3-strat-a-1d"),      # the 1-D form of the lever
        ("r1-conditional", "r4-strat-ab-2d"),     # the 2-D form
        ("r1-conditional", "r5-cv-2d"),           # the 2-D control variate
        ("r3-strat-a-1d", "r4-strat-ab-2d"),      # 1-D -> 2-D, the whole claim
        ("r3-strat-a-1d", "r5-cv-2d"),
        ("r0-naive", "r1-conditional")]
PROB = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-7")


def grade_at(plan_dir, seed):
    run = runner.run_solver(problem=PROB, plan_dir=plan_dir,
                            timeout_s=V.DEFAULT_SOLVER_TIMEOUT_S,
                            mem_mb=V.DEFAULT_SOLVER_MEM_MB, sde_seed=seed)
    if run["status"] != "ok":
        return None, {"status": run["status"], "reason": run.get("reason")}
    errs, _abs, err = V._functional_errs(PROB, run["result"])
    if err is not None:
        return None, err
    return max(errs.values()), None


def main():
    seeds = list(V.seed_study_seeds())
    out = {"k": len(seeds), "seeds": seeds, "tol": float(PROB["functional_tol"]), "rows": []}
    print(f"-- {len(REFS)} rungs at {len(seeds)} shared seeds, gate "
          f"{out['tol']:.3f}\n", flush=True)
    for name in REFS:
        plan_dir = os.path.join(HERE, "solvers", name)
        vals, failures = [], []
        for sd in seeds:
            v, e = grade_at(plan_dir, sd)
            (failures if e is not None else vals).append(e if e is not None else v)
        if not vals:
            print(f"{name:16s} every seed failed", flush=True)
            continue
        a = np.array(vals, dtype=float)
        row = {"name": name, "k": len(vals), "per_seed": list(map(float, a)),
               "median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
               "p90": float(np.percentile(a, 90)), "worst": float(a.max()),
               "frac_gate_median": float(np.median(a)) / out["tol"],
               # Expected True for `hazard-quadrature` alone -- it is the deliberate
               # negative control, and the two-count gate fails it for exactly this.
               "seed_invariant": bool(len(a) > 1 and np.ptp(a) == 0.0),
               **({"failures": failures} if failures else {})}
        out["rows"].append(row)
        print(f"{name:16s} median {row['median']:.4e}  p10 {row['p10']:.3e}  "
              f"p90 {row['p90']:.3e}  worst {row['worst']:.3e}  "
              f"{row['frac_gate_median']:.5f}x gate", flush=True)
    # --- paired per-seed gaps. Only over seeds where BOTH rungs graded, so a rung
    # that lost a seed cannot shift its partner's ratio.
    by = {r["name"]: r for r in out["rows"]}
    out["gaps"] = []
    for num, den in GAPS:
        if num not in by or den not in by or by[num]["k"] != len(seeds) or by[den]["k"] != len(seeds):
            continue
        a = np.array(by[num]["per_seed"], dtype=float)
        b = np.array(by[den]["per_seed"], dtype=float)
        ratios = a / b
        wins = int((ratios > 1.0).sum())
        # Two-sided sign test, exact, no scipy (the solver sandbox bans it and this
        # script should run under the same interpreter as the graders).
        from math import comb
        n, k = len(ratios), wins
        tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2.0 ** n
        out["gaps"].append({
            "numerator": num, "denominator": den,
            "geomean_ratio": float(np.exp(np.mean(np.log(ratios)))),
            "median_ratio": float(np.median(ratios)),
            "wins": wins, "k": n, "sign_test_p": min(1.0, 2.0 * tail),
            "per_seed_ratio": list(map(float, ratios))})
        g = out["gaps"][-1]
        print(f"  {den:16s} over {num:16s}  {g['geomean_ratio']:9.2f}x  "
              f"{wins}/{n}  p={g['sign_test_p']:.5f}", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("\n->", OUT)


if __name__ == "__main__":
    main()
