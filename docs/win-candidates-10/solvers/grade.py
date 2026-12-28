"""Run each reference rung once through the harness: status, score, error, runtime. $0."""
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
PROB = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-10")
REFS = ["euler-naive", "r0-naive", "r1-conditional", "r2-lattice", "r3-poisson",
        "r4-uniforms", "r5-normal", "r6-two", "r7-three", "r8-four",
        "hazard-quadrature", "cv-poly",
        # Written after the Opus screen, to match what `c0-manual/rep3` actually
        # composed; see mk.py's note and BUILD.md section 4.3.
        "r9-three-nrm", "r10-three-nrm-cv", "r11-four-cv"]


def main():
    out = {}
    gate = float(PROB["functional_tol"])
    print(f"-- {len(REFS)} rungs, gate {gate:.3f}, truth "
          f"{PROB['functional_truth']['hinge']:.12e}\n", flush=True)
    for name in REFS:
        t0 = time.time()
        run = runner.run_solver(problem=PROB, plan_dir=os.path.join(HERE, name),
                                timeout_s=V.DEFAULT_SOLVER_TIMEOUT_S,
                                mem_mb=V.DEFAULT_SOLVER_MEM_MB,
                                sde_seed=int(PROB["seed"]))
        el = time.time() - t0
        if run["status"] != "ok":
            print(f"{name:20s} {run['status']}: {str(run.get('reason'))[:90]}",
                  flush=True)
            out[name] = {"status": run["status"], "reason": str(run.get("reason"))[:300]}
            continue
        errs, absv, err = V._functional_errs(PROB, run["result"])
        if err is not None:
            print(f"{name:20s} functional error: {err}", flush=True)
            out[name] = {"status": "err", "detail": str(err)[:300]}
            continue
        e = max(errs.values())
        # `_functional_errs` returns (relative errors, ABSOLUTE errors, failure);
        # the second element is an error, not the estimate.
        out[name] = {"status": "ok", "rel_err": float(e),
                     "frac_gate": float(e / gate),
                     "abs_err": float(absv["hinge"]), "seconds": round(el, 1)}
        print(f"{name:20s} abs err {absv['hinge']:.4e}  rel err {e:.4e}  "
              f"x gate {e / gate:9.6f}  {el:6.1f}s", flush=True)
    with open(os.path.join(HERE, "grade.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
