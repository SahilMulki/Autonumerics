"""Re-grade Q1's nine reference rungs at the SAME 16 seeds both columns are resolved on,
THROUGH THE HARNESS.

Why this file and not `probes/lock.py`. The probe computes EXACT per-path variances by
quadrature against the occupation law, which is a stronger design tool than sampling --
it has no Monte Carlo noise of its own and an 8,000,000-path check confirms its
covariance vector to 6e-04 -- but it is not the metric either column is graded by. wc9
recorded a standalone probe reversing two of O1's sign-test verdicts and costing a
published headline, and on P1 the probe overstated every single-layer gain by about 2x.
So the probe designs and THIS file publishes: it grades the solvers the harness grades,
through `runner.run_solver` and `verify._functional_errs`, at `verify.seed_study_seeds()`.

Where the two disagree, THIS one is authoritative for every published comparison.

It also exists because six seeds are not sixteen. A first reading of the degree-6 control
variate over six seeds put it at 3.0x over conditional Monte Carlo where the exact optimum
is 1.711x -- about 2x of magnitude noise on a heavy-tailed estimator, which is the same
effect the 48-seed widening found on V1 (33.1x at 16 seeds against 18.97x at 48). The sign
test is the solid part; a geometric mean off too few seeds is not.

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
REFS = ["euler-naive", "r0-naive", "r1-conditional", "r1-cond-shock",
        "cv-tau-d3", "cv-tau-d6",
        "r2-exact-tau", "r2-exact-tau-anti", "r3-swap", "r3-swap-anti", "r2-cv-shock",
        "hazard-deterministic", "r2-renorm-noatom"]
# (numerator, denominator): a ratio above 1 means the DENOMINATOR is the better estimator.
GAPS = [("euler-naive", "r0-naive"),            # does exact-in-law buy anything at all?
        ("r0-naive", "r1-conditional"),         # conditional MC: the manual's one lever
        ("r1-conditional", "r1-cond-shock"),    # the shock integrated: the SCREEN's own step
        ("r1-cond-shock", "r2-exact-tau"),      # the designed lever ON TOP of what the screen took
        ("r1-conditional", "cv-tau-d3"),        # the moment-only bypass, realistic degree
        ("r1-conditional", "cv-tau-d6"),        # the same, deeper
        ("r1-conditional", "r2-exact-tau"),     # THE DESIGNED LEVER
        ("r0-naive", "r2-exact-tau"),           # the headline, against direct averaging
        ("cv-tau-d6", "r2-exact-tau"),          # the LAW against the MOMENTS
        ("r2-exact-tau", "r2-exact-tau-anti"),  # CONTROL: antithetic on the DESIGNED route
        ("r3-swap-anti", "r2-exact-tau-anti"),  # does the swap add anything to it?
        ("r2-exact-tau", "r3-swap"),            # SWAP which latent is sampled
        ("r3-swap", "r3-swap-anti"),            # + antithetic on the corridor draw
        ("r2-exact-tau", "r3-swap-anti"),       # the two together: what the PIPELINE did
        ("r2-exact-tau", "r2-cv-shock"),        # headroom past the designed rung
        ("r2-exact-tau", "hazard-deterministic")]  # what the two-count gate holds out
PROB = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-11")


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
