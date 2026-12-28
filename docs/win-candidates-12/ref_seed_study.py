"""Re-grade R1's eleven reference rungs at the SAME 16 seeds both columns are
resolved on, THROUGH THE HARNESS.

Why this file and not `docs/smooth-payoff-bypass/probe_v5.json`. That probe is where the
bypass was discovered and where the sharpness was chosen, and it is a stronger design
tool than this -- 48 seeds rather than 16, and a seven-payoff sweep. But it is a
standalone reimplementation, and it declared its own truth floor at 1e-7, which marked
every cell below that void. The authorability check
(docs/smooth-payoff-entry/probes/authorability.py) measured that floor against an
independent inversion route and found the probe's truths good to between 8.0e-15 and
6.3e-14 instead -- so the void marking was ten million times too conservative and the
cells it voided are real. A probe cannot certify its own resolution.

That is the second time a standalone probe has had to be overruled: wc9 recorded one
reversing two of O1's sign-test verdicts and costing a published headline, and on P1 the
probe overstated every single-layer gain by about 2x. So the probe designs and THIS file
publishes -- it grades the solvers the harness grades, through `runner.run_solver` and
`verify._functional_errs`, at `verify.seed_study_seeds()`.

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
REFS = ["euler-naive", "r0-direct", "r1-conditional",
        "r2-enum-eq", "r3-enum-wt", "r3a-poststrat", "r4-enum-wt-strat",
        "cv3-on-r1", "cv8-on-r1", "cv-auto", "cv-auto-strat",
        "cv-auto-strat-swept",
        "hazard-deterministic"]
# (numerator, denominator): a ratio above 1 means the DENOMINATOR is the better estimator.
GAPS = [("euler-naive", "r0-direct"),             # does exact-in-law buy anything?
        ("r0-direct", "r1-conditional"),         # conditional MC: the manual's one lever
        ("r1-conditional", "r2-enum-eq"),        # enumerate the count, equal allocation
        ("r2-enum-eq", "r3-enum-wt"),            # allocate by contribution instead
        ("r3-enum-wt", "r4-enum-wt-strat"),      # + stratify the jump sizes
        # `r3a-poststrat` was written AFTER the screen, at the composition 1 of the 3
        # naked draws reached. These four place it: against the rung below it, against
        # both ENUMERATING forms of the same lever, and against the rung above.
        ("r1-conditional", "r3a-poststrat"),     # what post-stratifying alone buys
        ("r2-enum-eq", "r3a-poststrat"),         # a posteriori vs enumerate-and-split
        ("r3-enum-wt", "r3a-poststrat"),         # a posteriori vs enumerate-and-allocate
        ("r3a-poststrat", "r4-enum-wt-strat"),   # what the draw that got furthest left
        ("r1-conditional", "r4-enum-wt-strat"),  # V5'S DEEPEST AUTHORED RUNG, vs the lever
        ("r0-direct", "r4-enum-wt-strat"),       # the same, against direct averaging
        ("r1-conditional", "cv3-on-r1"),         # THE BYPASS at the degree a model wrote
        ("r1-conditional", "cv8-on-r1"),         # the same, at the oracle degree
        ("r1-conditional", "cv-auto"),           # the same, under the IMPLEMENTABLE rule
        ("r4-enum-wt-strat", "cv3-on-r1"),       # cubic bypass vs the authored rung
        ("r4-enum-wt-strat", "cv8-on-r1"),       # oracle bypass vs the authored rung
        ("r4-enum-wt-strat", "cv-auto"),         # THE ENTRY'S PRE-REGISTERED CLAIM
        ("r4-enum-wt-strat", "cv-auto-strat"),   # does the CV COMPOSE with the rung?
        ("cv-auto", "cv-auto-strat"),            # or merely replace it?
        ("r4-enum-wt-strat", "cv-auto-strat-swept"),  # composition, degree swept per count
        ("cv-auto", "cv-auto-strat-swept"),      # FAIR composition-vs-replacement test
        ("cv-auto-strat", "cv-auto-strat-swept"),  # what the per-count sweep itself buys
        ("r4-enum-wt-strat", "hazard-deterministic")]  # what the two-count gate holds out
PROB = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-12")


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
        if failures:
            print(f"{name:22s} {len(failures)} seed(s) refused: {failures[:1]}", flush=True)
        if not vals:
            out["rows"].append({"name": name, "k": 0, "refused": len(failures),
                                "first_refusal": failures[:1]})
            continue
        a = np.array(vals, dtype=float)
        per[name] = a
        row = {"name": name, "k": len(vals), "refused": len(failures),
               "per_seed": list(map(float, a)),
               "median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
               "p90": float(np.percentile(a, 90)), "worst": float(a.max()),
               "frac_gate_median": float(np.median(a)) / out["tol"],
               "frac_gate_worst": float(a.max()) / out["tol"],
               "passes_all_seeds": bool(a.max() < out["tol"]),
               # Expected True for `hazard-deterministic` ALONE: it is the deliberate
               # `constant` route and is seed-invariant by construction.
               "seed_invariant": bool(np.ptp(a) < 1e-14 * max(np.median(a), 1e-300))}
        out["rows"].append(row)
        print(f"{name:22s} median {np.median(a):.4e}  p10 {np.percentile(a, 10):.4e}  "
              f"p90 {np.percentile(a, 90):.4e}  x gate {np.median(a) / out['tol']:.6f}"
              f"{'  FAILS A SEED' if not row['passes_all_seeds'] else ''}"
              f"{'  SEED-INVARIANT' if row['seed_invariant'] else ''}", flush=True)

    print("\n-- paired reductions (geometric mean of per-seed ratios, exact sign test)",
          flush=True)
    for num, den in GAPS:
        if num not in per or den not in per:
            print(f"  {den:20s} over {num:20s}  -- one side refused", flush=True)
            continue
        a, b = per[num], per[den]
        r = float(np.exp(np.mean(np.log(np.maximum(a, 1e-300) / np.maximum(b, 1e-300)))))
        k = int(np.sum(a > b))
        p = sign_p(k, len(a))
        out["gaps"].append({"num": num, "den": den, "ratio": r, "wins": k,
                            "k": len(a), "p": p})
        print(f"  {den:20s} over {num:20s} {r:10.3f}x  {k:2d}/{len(a)}  p={p:.5f}",
              flush=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
