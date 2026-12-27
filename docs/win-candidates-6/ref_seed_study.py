"""Re-grade the five reference solvers at the SAME 16 seeds the Opus column was
resolved on, so the headroom claim is paired rather than a comparison of medians
taken over two different seed sets.

BUILD.md section 3's ladder was measured at the probe's own 24 seeds. That is the
right number for *designing* the entry but the wrong one for reporting a margin
against a column: `docs/win-candidates-all/paired_all.py` establishes that a ratio
of medians is a different statistic from the paired geometric mean (on D04, 1.70x
against the recorded 2.409x). This puts both sides on `verify.seed_study_seeds()`.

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
REFS = ["r0-naive", "r1-conditional", "r2-lhs", "r3-strat-v", "euler-naive"]
PROB = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-6")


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
               # A quadrature is seed-invariant; nothing in this ladder should be.
               "seed_invariant": bool(len(a) > 1 and np.ptp(a) == 0.0),
               **({"failures": failures} if failures else {})}
        out["rows"].append(row)
        print(f"{name:16s} median {row['median']:.4e}  p10 {row['p10']:.3e}  "
              f"p90 {row['p90']:.3e}  worst {row['worst']:.3e}  "
              f"{row['frac_gate_median']:.5f}x gate", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("\n->", OUT)


if __name__ == "__main__":
    main()
