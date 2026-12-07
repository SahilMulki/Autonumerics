"""C1/C2 headroom against the variance-reduced floor, beside the i.i.d. one.

Same pairing as `headroom.py`: both sides are `verify.sde_seed_study` at seeds
1000-1015, so the ratio is formed per seed and a sign test applies. The only thing
that changes is which floor the baseline is divided by -- `floors2.py`'s i.i.d.
exact-law sampler, or `floors_vr.py`'s stratified one.
"""
import json, math, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ("opus", "sonnet")


def per_seed(s):
    return {r["seed"]: r["frac_tol"] for r in s["per_seed"]}


def sign_p(w, n):
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, n - w) + 1)) / 2 ** n)


def geo(xs):
    return math.exp(sum(math.log(max(x, 1e-300)) for x in xs) / len(xs))


cand = json.load(open(os.path.join(HERE, "candidate_seed_study.json")))
iid = {k: per_seed(v) for k, v in json.load(open(os.path.join(HERE, "floors_c.json"))).items()}
vr = {k: per_seed(v) for k, v in json.load(open(os.path.join(HERE, "floors_c_vr.json"))).items()}

hdr = (f"{'entry':5s} {'model':6s} {'floor':9s} {'floor med':>10s} {'med3':>8s} "
       f"{'best3':>8s} {'headroom':>9s} {'seeds':>7s} {'p':>6s} {'best3/floor':>12s}")
print(hdr); print("-" * len(hdr))
for pid in ("C1", "C2"):
    for label, fl in (("i.i.d.", iid), ("strat.", vr)):
        f = fl[pid]
        for model in MODELS:
            keys = [f"{model}/{pid}/rep{r}" for r in (1, 2, 3)]
            reps = [per_seed(cand[k]) for k in keys]
            ss = [s for s in sorted(f) if all(s in r for r in reps) and f[s] > 0]
            med3 = {s: statistics.median(r[s] for r in reps) for s in ss}
            best3 = {s: min(r[s] for r in reps) for s in ss}
            ratios = [med3[s] / f[s] for s in ss]
            w = sum(1 for x in ratios if x > 1)
            print(f"{pid:5s} {model:6s} {label:9s} "
                  f"{statistics.median(f[s] for s in ss):10.3g} "
                  f"{statistics.median(med3.values()):8.4f} "
                  f"{statistics.median(best3.values()):8.4f} "
                  f"{geo(ratios):8.3g}x {w:3d}/{len(ratios):<3d} "
                  f"{sign_p(w, len(ratios)):6.3f} "
                  f"{geo([best3[s] / f[s] for s in ss]):11.3g}x")
        print()
