"""Run each reference rung for the probit entry once through the harness AND through
the two-count anti-hardcoding gate. $0, no model calls.

This goes one step further than batch 10's equivalent, which graded only the functional
error. The entry carries a deliberate `constant` hazard -- integrating both latents is
exact and has no path count in it -- and across 30 one-shot draws and 15 plans on L1, M1,
N1, O1 and P1 the gate has never been observed to fire, so whether it actually does has
never been MEASURED. `verify._sde_functional_levels` is the gate; it is called here
directly, on a solver built to trip it.
"""
import json
import os
import sys
import time

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import problems as P  # noqa: E402
import runner  # noqa: E402
import verify as V  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-12")
REFS = ["euler-naive", "r0-direct", "r1-conditional",
        "r2-enum-eq", "r3-enum-wt", "r3a-poststrat", "r4-enum-wt-strat",
        "cv3-on-r1", "cv8-on-r1", "cv-auto", "cv-auto-strat",
        "cv-auto-strat-swept",
        "hazard-deterministic"]


def main():
    out = {}
    gate = float(PROB["functional_tol"])
    print(f"-- {len(REFS)} rungs, gate {gate:.3f}, truth "
          f"{PROB['functional_truth']['probit']:.12e}\n", flush=True)
    for name in REFS:
        d = os.path.join(HERE, name)
        t0 = time.time()
        run = runner.run_solver(problem=PROB, plan_dir=d,
                                timeout_s=V.DEFAULT_SOLVER_TIMEOUT_S,
                                mem_mb=V.DEFAULT_SOLVER_MEM_MB,
                                sde_seed=int(PROB["seed"]))
        el = time.time() - t0
        if run["status"] != "ok":
            print(f"{name:22s} {run['status']}: {str(run.get('reason'))[:90]}", flush=True)
            out[name] = {"status": run["status"], "reason": str(run.get("reason"))[:300]}
            continue
        errs, absv, err = V._functional_errs(PROB, run["result"])
        if err is not None:
            out[name] = {"status": "err", "detail": str(err)[:300]}
            print(f"{name:22s} functional error: {err}", flush=True)
            continue
        e = max(errs.values())
        lv = V._sde_functional_levels(
            PROB, d, {"num_paths": int(PROB["num_paths"]), "dt": float(PROB["dt"]),
                      "functionals": run["result"]["functionals"]},
            timeout_s=V.DEFAULT_SOLVER_TIMEOUT_S, mem_mb=V.DEFAULT_SOLVER_MEM_MB)
        verdict = ("not_run" if lv.get("status") != "ok"
                   else ("PASSED" if lv.get("passed") else
                         "REFUSED:" + ",".join(sorted(set(lv.get("constant", [])
                                                         + lv.get("inconsistent", []))))))
        out[name] = {"status": "ok", "rel_err": float(e), "frac_gate": float(e / gate),
                     "abs_err": float(absv["probit"]), "seconds": round(el, 1),
                     "two_count": verdict,
                     "two_count_detail": lv.get("values", {}).get("probit")}
        print(f"{name:22s} rel err {e:.4e}  x gate {e / gate:9.6f}  "
              f"two-count {verdict:22s} {el:6.1f}s", flush=True)
    with open(os.path.join(HERE, "grade.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nwrote", os.path.join(HERE, "grade.json"), flush=True)


if __name__ == "__main__":
    main()
