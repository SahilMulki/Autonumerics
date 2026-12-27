"""Grade N1's reference solvers through the REAL harness path, sandboxed. $0.

`verify.verify_problem(..., sandbox=True)` is the only entry point that runs the
two-count anti-hardcoding gate; inline it records `{"status": "not_run"}`. That gate
is the whole reason `hazard-quadrature` is in this list.
"""
import json
import os
import sys

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import problems as P  # noqa: E402
import verify as V  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-8")
ORDER = ["r0-naive", "euler-naive", "r1-conditional", "r2-jumpexact",
         "r3-half2d-nojump", "r4-full-depth3", "r5-grid2d-depth3",
         "hazard-quadrature"]

out = {}
for name in ORDER:
    res = V.verify_problem(PROB, workspace_dir=HERE,
                           plan_dir=os.path.join(HERE, name),
                           sandbox=True, timeout_s=900, mem_mb=8192)
    fe = res.get("functional_errs") or {}
    worst = max(fe.values()) if fe else None
    lv = ((res.get("functional_levels") or {}).get("values") or {}).get("hinge") or {}
    out[name] = {"passed": res.get("passed"), "score": res.get("verified_score"),
                 "hinge_rel_err": worst,
                 "frac_gate": (worst / PROB["functional_tol"]) if worst is not None else None,
                 "moved": lv.get("moved"), "delta": lv.get("delta"),
                 "band": lv.get("band"), "consistent": lv.get("consistent"),
                 "reason": res.get("reason") or res.get("failure_kind")}
    o = out[name]
    print(f"{name:20s} pass={str(o['passed']):5s} score={str(o['score']):4s} "
          f"hinge={o['hinge_rel_err']:.3e} ({o['frac_gate']:.4f}x gate) "
          f"moved={o['moved']} {o['reason'] or ''}", flush=True)

json.dump(out, open(os.path.join(HERE, "grade.json"), "w"), indent=1)
print("\n->", os.path.join(HERE, "grade.json"))
