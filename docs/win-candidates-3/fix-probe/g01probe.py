import json, math, os, shutil, statistics, sys, tempfile

ROOT = "/Users/sahilmulki/Autonumerics"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)
import problems as P
import verify as V

PROBS = {p["id"]: p for p in P.PROBLEMS}
CAND = json.load(open("docs/win-candidates-3/candidate_seed_study.json"))
PIPE = {r["id"]: r for r in
        json.load(open("benchmark/results/pipeline/wc3_pipeline.json"))["results"]}


def ps(st):
    return {r["seed"]: r["frac_tol"] for r in st["per_seed"]}


def geo(xs):
    return math.exp(sum(math.log(max(x, 1e-300)) for x in xs) / len(xs))


def sp_(w, n):
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, n - w) + 1)) / 2 ** n)


tmp = tempfile.mkdtemp(prefix="g01tight_")
shutil.copyfile(os.path.join(HERE, "g01_tighter.py"), os.path.join(tmp, "solver.py"))
st = V.sde_seed_study(PROBS["G01"], tmp, k=V.SEED_STUDY_K, timeout_s=3600,
                      mem_mb=8192, reference=False)
print("status", st.get("status"), st.get("reason"), flush=True)
if st.get("status") in ("ok", "partial"):
    print(f"[G01 H_MAX=1e-4] median={st['median_frac_tol']:.6f} "
          f"p10={st['p10_frac_tol']:.6f} p90={st['p90_frac_tol']:.6f} "
          f"pass={st['passed_fraction']:.0%}", flush=True)
    f, shipped = ps(st), ps(PIPE["G01"]["verify"]["seed_study"])
    for model in ("opus", "sonnet"):
        reps = [ps(CAND[f"{model}/G01/rep{r}"]) for r in (1, 2, 3)]
        ss = [s for s in sorted(f) if all(s in r for r in reps)]
        med3 = [statistics.median([r[s] for r in reps]) for s in ss]
        rf = [m / f[s] for m, s in zip(med3, ss)]
        rs = [m / shipped[s] for m, s in zip(med3, ss)]
        print(f"   vs {model:6s} med3: shipped {geo(rs):.3f}x "
              f"({sum(x > 1 for x in rs)}/{len(rs)}) -> tighter {geo(rf):.3f}x "
              f"({sum(x > 1 for x in rf)}/{len(rf)}, "
              f"p={sp_(sum(x > 1 for x in rf), len(rf)):.3f})", flush=True)
    json.dump(st, open(os.path.join(HERE, "g01_tighter.json"), "w"), indent=1)
shutil.rmtree(tmp, ignore_errors=True)
