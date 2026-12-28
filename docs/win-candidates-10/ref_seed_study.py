"""Re-grade P1's twelve reference rungs at the SAME 16 seeds both columns are resolved
on, THROUGH THE HARNESS, and measure every layer separately.

Why this is load-bearing rather than tidy. The entry's claim is that no single layer
carries it and the composition does: four reductions each worth about 2x alone and
57x together. That claim is a statement about PAIRED numbers at a fixed seed set --
a ratio of medians is a different statistic (`docs/win-candidates-all/paired_all.py`
gets 1.70x on D04 where the paired reduction gets the recorded 2.409x), and wc9
recorded a standalone probe reversing two of O1's sign-test verdicts and costing a
published headline. So the probe at `probes/lock.py` is a DESIGN tool; this file is
the published ladder, because it grades the solvers the harness grades, through
`runner.run_solver` and `verify._functional_errs`, at `verify.seed_study_seeds()`.

Where the two disagree, THIS one is authoritative for every published comparison.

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
REFS = ["euler-naive", "r0-naive", "r1-conditional", "r2-lattice", "r3-poisson",
        "r4-uniforms", "r5-normal", "r6-two", "r7-three", "r8-four",
        "hazard-quadrature", "cv-poly",
        # Written AFTER the Opus screen, because `c0-manual/rep3` composed a subset
        # this ladder did not contain (BUILD.md section 4.3). Batch 8's precedent.
        "r9-three-nrm", "r10-three-nrm-cv", "r11-four-cv"]
# (numerator, denominator): a ratio above 1 means the DENOMINATOR is the better
# estimator. Ordered to read as the composition argument.
GAPS = [("r0-naive", "r1-conditional"),         # condition on the five shocks
        ("r1-conditional", "r2-lattice"),       # layer 1 ALONE
        ("r1-conditional", "r3-poisson"),       # layer 2 ALONE
        ("r1-conditional", "r4-uniforms"),      # layer 3 ALONE
        ("r1-conditional", "r5-normal"),        # layer 4 ALONE
        ("r1-conditional", "cv-poly"),          # the section 7.10 BYPASS, alone
        ("r1-conditional", "r6-two"),           # two layers
        ("r1-conditional", "r7-three"),         # three layers
        ("r1-conditional", "r8-four"),          # all four: the entry's headline
        ("r7-three", "r8-four"),                # the final step, into the residual
        ("cv-poly", "r8-four"),                 # composition against the bypass
        # --- the post-screen rungs ---
        ("r1-conditional", "r9-three-nrm"),     # rep3's three, no CV
        ("r7-three", "r9-three-nrm"),           # the layer SWAP: ih out, nrm in
        ("r9-three-nrm", "r10-three-nrm-cv"),   # the exponential CV on the residual
        ("r8-four", "r10-three-nrm-cv"),        # rep3's estimator vs four layers
        ("r8-four", "r11-four-cv"),             # the CV on top of all four
        ("cv-poly", "r11-four-cv")]             # the bypass, composed vs alone
PROB = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-10")


def grade_at(plan_dir, seed):
    run = runner.run_solver(problem=PROB, plan_dir=plan_dir,
                            timeout_s=V.DEFAULT_SOLVER_TIMEOUT_S,
                            mem_mb=V.DEFAULT_SOLVER_MEM_MB, sde_seed=seed)
    if run["status"] != "ok":
        return None, {"status": run["status"], "reason": str(run.get("reason"))[:200]}
    errs, _abs, err = V._functional_errs(PROB, run["result"])
    if err is not None:
        return None, err
    return max(errs.values()), None


def sign_p(k, n):
    return min(1.0, sum(comb(n, i) for i in range(min(k, n - k) + 1)) * 2 / 2 ** n)


def main():
    seeds = list(V.seed_study_seeds())
    out = {"k": len(seeds), "seeds": seeds, "tol": float(PROB["functional_tol"]),
           "rows": [], "gaps": []}
    print(f"-- {len(REFS)} rungs at {len(seeds)} shared seeds, gate "
          f"{out['tol']:.3f}\n", flush=True)
    per = {}
    for name in REFS:
        plan_dir = os.path.join(HERE, "solvers", name)
        vals, failures = [], []
        for sd in seeds:
            v, e = grade_at(plan_dir, sd)
            (failures if e is not None else vals).append(e if e is not None else v)
        if len(vals) != len(seeds):
            print(f"{name:20s} {len(failures)} seed(s) failed: {failures[:1]}",
                  flush=True)
        if not vals:
            continue
        a = np.array(vals, dtype=float)
        per[name] = a
        row = {"name": name, "k": len(vals), "per_seed": list(map(float, a)),
               "median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
               "p90": float(np.percentile(a, 90)), "worst": float(a.max()),
               "frac_gate_median": float(np.median(a)) / out["tol"],
               "frac_gate_worst": float(a.max()) / out["tol"],
               # Expected True for `hazard-quadrature` ALONE: it is the deliberate
               # `constant` route and is seed-invariant by construction.
               "seed_invariant": bool(np.ptp(a) < 1e-14 * max(np.median(a), 1e-300))}
        out["rows"].append(row)
        print(f"{name:20s} median {np.median(a):.4e}  p10 {np.percentile(a, 10):.4e}  "
              f"p90 {np.percentile(a, 90):.4e}  x gate {np.median(a) / out['tol']:.6f}"
              f"{'   SEED-INVARIANT' if row['seed_invariant'] else ''}", flush=True)

    print("\n-- paired reductions (geometric mean of per-seed ratios, exact sign test)",
          flush=True)
    for num, den in GAPS:
        if num not in per or den not in per:
            continue
        a, b = per[num], per[den]
        r = float(np.exp(np.mean(np.log(np.maximum(a, 1e-300) / np.maximum(b, 1e-300)))))
        k = int(np.sum(a > b))
        p = sign_p(k, len(a))
        out["gaps"].append({"num": num, "den": den, "ratio": r, "wins": k,
                            "k": len(a), "p": p})
        print(f"  {den:18s} over {num:18s} {r:9.3f}x  {k:2d}/{len(a)}  p={p:.5f}",
              flush=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
