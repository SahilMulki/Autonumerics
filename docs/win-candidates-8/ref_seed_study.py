"""Re-grade N1's eight reference rungs at the SAME 16 seeds the Opus column is
resolved on, and measure COMPOSITION DEPTH as a paired statistic.

Why this is load-bearing for N1 rather than tidy. The entry's whole claim is that
one reduction is worth nothing until the reduction before it is taken, and the
numbers that say so are *paired* numbers at a fixed seed set:

    R3 taken alone, on top of R1       0.55x   6/16   p=0.45   -- a NULL
    R3 taken after R2                  9.65x  16/16   p=3e-05  -- the same reduction

A ratio of medians is a different statistic from the paired geometric mean
(`docs/win-candidates-all/paired_all.py` shows 1.70x vs the recorded 2.409x on
D04), and a 0.55x null is well inside the seed spread of the rungs it sits
between -- so neither half of that claim is legible at a single seed. Both sides
of every published comparison in this programme live on
`verify.seed_study_seeds()`, and this file puts the reference ladder there too.

The probe ladder in BUILD.md section 3 was measured by `probes/ladder.py`, a
standalone reimplementation at its own seeds. This file instead grades the solvers
the HARNESS grades, through `runner.run_solver` and `verify._functional_errs`, so
the ladder and the one-shot units are the same metric from the same code path.

`r2a-countonly` was added after the Opus screen, not before it: no authored rung
matched what `c0-manual/rep3` actually did, which was to sum the Poisson COUNT out
with its weights while still SAMPLING the shifted-Beta jump sizes. Without a rung
that spends a generous budget on exactly that half, a small measured gain there
could be read either as the reduction being worth little or as the unit having
spent too little on it. With it, the two halves of R2 are separable.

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
REFS = ["r0-naive", "euler-naive", "r1-conditional", "r2a-countonly",
        "r2-jumpexact", "r3-half2d-nojump", "r4-full-depth3",
        "r5-grid2d-depth3", "hazard-quadrature"]
# (numerator, denominator): a ratio above 1 means the DENOMINATOR is the better
# estimator. Ordered to read as the composition-depth argument.
GAPS = [("r0-naive", "r1-conditional"),             # condition on Z
        ("r1-conditional", "r2a-countonly"),        # the COUNT half of R2 alone
        ("r2a-countonly", "r2-jumpexact"),          # the CONVOLUTION half on top
        ("r1-conditional", "r2-jumpexact"),         # R2 whole
        ("r1-conditional", "r3-half2d-nojump"),     # R3 alone -- the expected NULL
        ("r2-jumpexact", "r4-full-depth3"),         # R3 GIVEN R2 -- the same move, paid
        ("r3-half2d-nojump", "r4-full-depth3"),     # R2 given R3
        ("r1-conditional", "r4-full-depth3"),       # both
        ("r4-full-depth3", "r5-grid2d-depth3"),     # deterministic 2-D grid on top
        ("r1-conditional", "r5-grid2d-depth3")]     # the full depth-3 stack
PROB = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-8")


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
           "truth": None, "rows": []}
    print(f"-- {len(REFS)} rungs at {len(seeds)} shared seeds, gate "
          f"{out['tol']:.3f}\n", flush=True)
    for name in REFS:
        plan_dir = os.path.join(HERE, "solvers", name)
        vals, failures = [], []
        for sd in seeds:
            v, e = grade_at(plan_dir, sd)
            (failures if e is not None else vals).append(e if e is not None else v)
        if not vals:
            print(f"{name:18s} every seed failed: {failures[:1]}", flush=True)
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
        print(f"{name:18s} median {row['median']:.4e}  p10 {row['p10']:.3e}  "
              f"p90 {row['p90']:.3e}  worst {row['worst']:.3e}  "
              f"{row['frac_gate_median']:.6f}x gate"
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
        wins = int((ratios > 1.0).sum())
        n, k = len(ratios), wins
        # Exact two-sided sign test, no scipy (the solver sandbox bans it and this
        # script runs under the same interpreter as the graders).
        tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2.0 ** n
        out["gaps"].append({
            "numerator": num, "denominator": den,
            "geomean_ratio": float(np.exp(np.mean(np.log(ratios)))),
            "median_ratio": float(np.median(ratios)),
            "wins": wins, "k": n, "sign_test_p": min(1.0, 2.0 * tail),
            "per_seed_ratio": list(map(float, ratios))})
        g = out["gaps"][-1]
        print(f"  {den:18s} over {num:18s}  {g['geomean_ratio']:10.2f}x  "
              f"{wins}/{n}  p={g['sign_test_p']:.5f}", flush=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("\n->", OUT)


if __name__ == "__main__":
    main()
