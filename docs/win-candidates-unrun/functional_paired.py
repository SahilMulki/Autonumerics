"""Paired read of a functional_seed_study.json: both sides, same 16 seeds."""
import json, math, statistics as st, sys
from math import comb

ENTRY = (sys.argv[1] if len(sys.argv) > 1 else "W10")
d = json.load(open(f"docs/win-candidates-unrun/{ENTRY.lower()}_functional_study.json"))
S = d["studies"]
PLANS = [k for k in S if k.startswith("pipeline/")]
SHIPPED = {"W10": "pipeline/2-exact-chi2-bessel-bridge-cv",
           "W15": "pipeline/2-heun-tau-leap-cv",
           "W08": "pipeline/1-exact-endpoint-bridge"}[ENTRY]


def ps(k):
    return [r["frac_tol"] for r in S[k]["per_seed"]]


def sp(w, n):
    if n == 0:
        return 1.0
    t = sum(comb(n, i) for i in range(0, min(w, n - w) + 1)) / 2 ** n
    return min(1.0, 2 * t)


print(f"{d['problem']}  {d['slug']} — {d['k']} seeds, both sides on the current truth")
print(f"metric: {d['metric']}  (gate {d['gate']:g}; arm {d['arm']})\n")
print(f"{'side':40} {'median':>10} {'p10':>10} {'p90':>10} {'spread':>7} {'contract':>10}")
for k, r in S.items():
    print(f"{k:40} {r['median_frac_tol']:10.4g} {r['p10_frac_tol']:10.4g} "
          f"{r['p90_frac_tol']:10.4g} {r['spread_p90_p10']:6.1f}x {r['contract_frac_tol']:10.4g}")

pipe = ps(SHIPPED)
pool = [min(ps(n)[i] for n in PLANS) for i in range(d["k"])]
n = d["k"]
print("\npaired ratios (baseline / pipeline-shipped; >1 = pipeline more accurate)")
print(f"{'side':16} {'geomean':>9} {'seeds':>7} {'p':>7}")
for m in ("opus", "sonnet"):
    reps = [ps(f"{m}/rep{r}") for r in (1, 2, 3)]
    for lbl, b in (("med3", [st.median([r[i] for r in reps]) for i in range(n)]),
                   ("best3", [min(r[i] for r in reps) for i in range(n)])):
        rat = [b[i] / pipe[i] for i in range(n)]
        g = math.exp(sum(map(math.log, rat)) / n)
        w = sum(1 for x in rat if x > 1)
        print(f"{m + ' ' + lbl:16} {g:9.4g}x {w:4}/{n} {sp(w, n):7.3f}")
rat = [pipe[i] / pool[i] for i in range(n)]
g = math.exp(sum(map(math.log, rat)) / n)
w = sum(1 for x in rat if x > 1)
print(f"\nranker regret (shipped/pool best): {g:.4g}x  {w}/{n}  p={sp(w, n):.3f}"
      f"   [single seed said {S[SHIPPED]['contract_frac_tol'] / min(S[k]['contract_frac_tol'] for k in PLANS):.4g}x]")
print(f"pool oracle median: {st.median(pool):.6g}")
