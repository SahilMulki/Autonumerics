"""Measure the proposed fix, and measure the true sampling floor.

Part 1 -- the fix. The pipeline's own shipped G02 and G03 solvers with internal
substepping added and nothing else changed, graded through the same
`verify.sde_seed_study` at the same 16 seeds, then compared paired against the
archived Opus baseline reduced per seed.

Part 2 -- the floor. The earlier floors in README.md used a fixed 25 substeps, which
still carries discretisation bias (G01: LAM*h = 0.16). Refining to M = 100 and 400
says where the error actually bottoms out, which is the real headroom denominator.
"""
import json, math, os, shutil, statistics, sys, tempfile, time

ROOT = "/Users/sahilmulki/Autonumerics"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)
import problems as P   # noqa: E402
import verify as V     # noqa: E402

PROBS = {p["id"]: p for p in P.PROBLEMS}
CAND = json.load(open("docs/win-candidates-3/candidate_seed_study.json"))
PIPE = {r["id"]: r for r in
        json.load(open("benchmark/results/pipeline/wc3_pipeline.json"))["results"]}

WC3 = {
    "G01": ("L, K, SIGMA, X0 = 50.0, 2.0, 1.0, 0.0",
            "b = -L * (np.exp(x) - K)", "a = L * np.exp(x)"),
    "G02": ("L, K, SIGMA, X0 = 12.5, 2.0, 1.0, 0.0",
            "b = -L * (x ** 3 + x - K)", "a = L * (3.0 * x * x + 1.0)"),
    "G03": ("L, C, EPS, SIGMA, X0 = 10.0, 5.0, 0.2, 0.3, 0.0",
            "b = C - L * x / (EPS + np.abs(x))",
            "a = L * EPS / (EPS + np.abs(x)) ** 2"),
}
TEMPLATE = open(os.path.join(ROOT, "docs/win-candidates-3/floors.py")).read()
TEMPLATE = TEMPLATE.split('TEMPLATE = """\\\n')[1].split('"""\n')[0]


def per_seed(st):
    return {r["seed"]: r["frac_tol"] for r in st["per_seed"]}


def sign_p(w, n):
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, n - w) + 1)) / 2 ** n)


def geo(xs):
    return math.exp(sum(math.log(max(x, 1e-300)) for x in xs) / len(xs))


def study(pid, src, label):
    tmp = tempfile.mkdtemp(prefix=f"fix_{pid}_")
    try:
        open(os.path.join(tmp, "solver.py"), "w").write(src)
        st = V.sde_seed_study(PROBS[pid], tmp, k=V.SEED_STUDY_K, timeout_s=1800,
                              mem_mb=8192, reference=False)
        if st.get("status") not in ("ok", "partial"):
            print(f"[{pid} {label}] {st.get('status')} {st.get('reason')} "
                  f"{str(st.get('failures'))[:300]}", flush=True)
            return None
        print(f"[{pid} {label}] median={st['median_frac_tol']:.6f} "
              f"p10={st['p10_frac_tol']:.6f} p90={st['p90_frac_tol']:.6f} "
              f"spread={st['spread_p90_p10']:.2f}x "
              f"pass={st['passed_fraction']:.0%}", flush=True)
        return st
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def compare(pid, st, label):
    fixed = per_seed(st)
    shipped = per_seed(PIPE[pid]["verify"]["seed_study"])
    for model in ("opus", "sonnet"):
        reps = [per_seed(CAND[f"{model}/{pid}/rep{r}"]) for r in (1, 2, 3)]
        ss = [s for s in sorted(fixed) if all(s in r for r in reps)]
        med3 = [statistics.median([r[s] for r in reps]) for s in ss]
        rf = [m / fixed[s] for m, s in zip(med3, ss)]
        rs = [m / shipped[s] for m, s in zip(med3, ss)]
        wf, ws = sum(x > 1 for x in rf), sum(x > 1 for x in rs)
        print(f"      vs {model:6s} med3:  shipped {geo(rs):6.3f}x ({ws}/{len(rs)}) "
              f"-> {label} {geo(rf):6.3f}x ({wf}/{len(rf)}, p={sign_p(wf, len(rf)):.3f})",
              flush=True)
    own = [shipped[s] / fixed[s] for s in sorted(fixed) if s in shipped]
    print(f"      {label} / shipped-plan improvement: {geo(own):.2f}x "
          f"({sum(x > 1 for x in own)}/{len(own)} seeds)", flush=True)


if __name__ == "__main__":
    t0, out = time.time(), {}
    print("=== PART 1: the pipeline's own plan + internal substepping ===", flush=True)
    for pid, path in (("G02", "g02_substep.py"), ("G03", "g03_substep.py")):
        st = study(pid, open(os.path.join(HERE, path)).read(), "substepped")
        if st:
            out[f"{pid}/substepped"] = st
            compare(pid, st, "substepped")

    print("\n=== PART 2: where the error actually bottoms out ===", flush=True)
    for pid in ("G01", "G02", "G03"):
        consts, b, a = WC3[pid]
        for M in (100, 400):
            st = study(pid, TEMPLATE.format(consts=consts, M=M, b=b, a=a), f"M={M}")
            if st:
                out[f"{pid}/M{M}"] = st
    json.dump(out, open(os.path.join(HERE, "fix_probe.json"), "w"), indent=1)
    print(f"\ndone in {(time.time()-t0)/60:.1f} min", flush=True)
