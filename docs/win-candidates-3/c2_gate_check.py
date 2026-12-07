import os, sys, tempfile, json, importlib.util
ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark")); os.chdir(ROOT)
import problems as P, verify as V
spec = importlib.util.spec_from_file_location("fvr", os.path.join(ROOT, "docs/win-candidates-3/floors_vr.py"))
# don't exec (it runs studies); just pull the source constants textually
src = open(os.path.join(ROOT, "docs/win-candidates-3/floors_vr.py")).read()
C2_VR = src.split("C2_VR = '''\\\n", 1)[1].split("\n'''", 1)[0]
PROBS = {p["id"]: p for p in P.PROBLEMS}
for label, source in (("C2-VR-stratified", C2_VR),):
    tmp = tempfile.mkdtemp(prefix="c2gate_")
    open(os.path.join(tmp, "solver.py"), "w").write(source)
    out = V.verify_sde(PROBS["C2"], tmp)
    print("=== " + label)
    print("passed:", out.get("passed"), "status:", out.get("status"))
    for c in out.get("components") or []:
        print("  comp", {k: c.get(k) for k in ("name", "mean_rel_err", "mean_tol",
                                               "variance_rel_err", "variance_tol")})
    print("  functionals:", json.dumps(out.get("functionals"), default=str)[:600])
    for k in ("functional_errs", "functional_passed", "notes", "reason"):
        if out.get(k) is not None:
            print(f"  {k}:", json.dumps(out[k], default=str)[:600])
