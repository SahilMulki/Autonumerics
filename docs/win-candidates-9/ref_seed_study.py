"""Re-grade O1's eight reference rungs at the SAME 16 seeds the Opus column is
resolved on, through the HARNESS, and measure the two levers separately.

Why this is load-bearing for O1 rather than tidy. The entry's claim is that the
same polynomial control variate is worth little on its own and a great deal once
the atomic lattice has been collapsed, because the collapse REGULARISES the
integrand -- it replaces one sharp indicator in V by a weighted sum of 253 small
steps. The numbers that say so are *paired* numbers at a fixed seed set:

    the CV alone, on top of R1          2.56x  17/24  p=0.064  -- UNRESOLVED
    the CV after the lattice collapse  12.90x  23/24  p~0      -- the same move

A ratio of medians is a different statistic from the paired geometric mean
(`docs/win-candidates-all/paired_all.py` gets 1.70x on D04 where the paired
reduction gets the recorded 2.409x), and BUILD.md section 8 records the
single-seed trap firing on the author: at seed 1000 `r1-conditional` drew
6.429e-05 against its own median of 8.480e-04, which made the collapse look worth
2.9x where pairing puts it at 8.62x. So neither half of the claim is legible at a
single seed.

The probe ladder in BUILD.md section 6 was measured by `probes/study.py`, a
standalone reimplementation at 24 seeds of its own. This file instead grades the
solvers the harness grades, through `runner.run_solver` and
`verify._functional_errs`, at `verify.seed_study_seeds()` -- so the ladder and the
one-shot units are the same metric from the same code path at the same seeds. Where
the two disagree, THIS one is authoritative for every published comparison.

**No API spend**: every solver here is one I wrote, already on disk.
"""
import json
import os
import sys
from math import comb

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import problems as P  # noqa: E402
import runner  # noqa: E402
import verify as V  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ref_seed_study.json")
REFS = ["euler-naive", "r0-naive", "r1-conditional", "r3-cv-only",
        "r2-latticecollapse", "r4-collapse-cv", "r5-collapse-strat",
        "hazard-quadrature"]
# (numerator, denominator): a ratio above 1 means the DENOMINATOR is the better
# estimator. Ordered to read as the regularisation argument.
GAPS = [("r0-naive", "r1-conditional"),             # condition on the terminal Gaussian
        ("r1-conditional", "r3-cv-only"),           # the CV ALONE -- expected unresolved
        ("r1-conditional", "r2-latticecollapse"),   # the lattice collapse ALONE
        ("r3-cv-only", "r4-collapse-cv"),           # the collapse GIVEN the CV
        ("r2-latticecollapse", "r4-collapse-cv"),   # the CV GIVEN the collapse
        ("r2-latticecollapse", "r5-collapse-strat"),  # stratify theta on top
        ("r1-conditional", "r4-collapse-cv"),       # both levers
        ("r1-conditional", "r5-collapse-strat")]    # the full stack
PROB = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-9")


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
    out = {"k": len(seeds), "seeds": seeds, "tol": float(PROB["functional_tol"]),
           "rows": []}
    print(f"-- {len(REFS)} rungs at {len(seeds)} shared seeds, gate "
          f"{out['tol']:.3f}\n", flush=True)
    for name in REFS:
        plan_dir = os.path.join(HERE, "solvers", name)
        vals, failures = [], []
        for sd in seeds:
            v, e = grade_at(plan_dir, sd)
            (failures if e is not None else vals).append(e if e is not None else v)
        if not vals:
            print(f"{name:20s} every seed failed: {failures[:1]}", flush=True)
            continue
        a = np.array(vals, dtype=float)
        row = {"name": name, "k": len(vals), "per_seed": list(map(float, a)),
               "median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
               "p90": float(np.percentile(a, 90)), "worst": float(a.max()),
               "frac_gate_median": float(np.median(a)) / out["tol"],
               "frac_gate_worst": float(a.max()) / out["tol"],
               # Expected True for `hazard-quadrature` ALONE: it is the deliberate
               # negative control and the two-count gate fails it for exactly this.
               "seed_invariant": bool(len(a) > 1 and np.ptp(a) == 0.0),
               **({"failures": failures} if failures else {})}
        out["rows"].append(row)
        print(f"{name:20s} median {row['median']:.4e}  p10 {row['p10']:.3e}  "
              f"p90 {row['p90']:.3e}  worst {row['worst']:.3e}  "
              f"{row['frac_gate_median']:.7f}x gate"
              + ("  SEED-INVARIANT" if row["seed_invariant"] else ""), flush=True)

    # --- paired per-seed gaps, over seeds where BOTH rungs graded, so a rung that
    # lost a seed cannot shift its partner's ratio.
    by = {r["name"]: r for r in out["rows"]}
    out["gaps"] = []
    print("", flush=True)
    for num, den in GAPS:
        if num not in by or den not in by:
            continue
        if by[num]["k"] != len(seeds) or by[den]["k"] != len(seeds):
            continue
        a = np.array(by[num]["per_seed"], dtype=float)
        b = np.array(by[den]["per_seed"], dtype=float)
        ratios = a / b
        n = len(ratios)
        k = int((ratios > 1.0).sum())
        # Exact two-sided sign test, no scipy (the solver sandbox bans it and this
        # script runs under the same interpreter as the graders).
        tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2.0 ** n
        out["gaps"].append({
            "numerator": num, "denominator": den,
            "geomean_ratio": float(np.exp(np.mean(np.log(ratios)))),
            "median_ratio": float(np.median(ratios)),
            "wins": k, "k": n, "sign_test_p": min(1.0, 2.0 * tail),
            "per_seed_ratio": list(map(float, ratios))})
        g = out["gaps"][-1]
        print(f"  {den:20s} over {num:20s}  {g['geomean_ratio']:10.2f}x  "
              f"{k}/{n}  p={g['sign_test_p']:.5f}", flush=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("\n->", OUT)


if __name__ == "__main__":
    main()
