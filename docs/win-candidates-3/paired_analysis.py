"""Paired head-to-head for the win-candidates-3 column.

Both sides are `verify.sde_seed_study` at seeds 1000-1015, so the baseline's three
reps are reduced *per seed* (median and best) and every ratio is formed within a
seed -- the shared Monte-Carlo noise cancels and a two-sided sign test applies.
"""
import json, math, os, statistics, sys

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)
import verify as V   # noqa: E402

CAND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "candidate_seed_study.json")
PIPE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline_wc3.json")
IDS = ("G01", "G02", "G03")


def per_seed(study):
    return {r["seed"]: r["frac_tol"] for r in study["per_seed"]}


def sign_p(w, n):
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, n - w) + 1)) / 2 ** n)


def geo(xs):
    return math.exp(sum(math.log(max(x, 1e-300)) for x in xs) / len(xs))


cand = json.load(open(CAND))
pipe = {r["id"]: r for r in json.load(open(PIPE))["results"]}

ship, oracle = {}, {}
for pid in IDS:
    r = pipe[pid]
    ship[pid] = per_seed(r["verify"]["seed_study"])
    pools = []
    for name, p in r["harness_by_plan"]["plans"].items():
        ss = (p.get("harness") or {}).get("seed_study") or {}
        if ss.get("per_seed"):
            pools.append(per_seed(ss))
    oracle[pid] = {s: min(p[s] for p in pools if s in p) for s in ship[pid]}

print("PAIRED RATIOS  (baseline / pipeline-shipped; >1 = pipeline more accurate)\n")
hdr = f"{'entry':5s} {'reduction':12s} {'geomean':>8s} {'seeds':>8s} {'p':>7s}"
print(hdr); print("-" * len(hdr))
pooled = {}
for pid in IDS:
    sp = ship[pid]
    for model in ("opus", "sonnet"):
        reps = [per_seed(cand[f"{model}/{pid}/rep{r}"]) for r in (1, 2, 3)]
        ss = [s for s in sorted(sp) if all(s in r for r in reps)]
        for label, red in (("med3", lambda vs: statistics.median(vs)),
                           ("best3", min)):
            ratios = [red([r[s] for r in reps]) / sp[s] for s in ss]
            w = sum(1 for x in ratios if x > 1)
            key = f"{model} {label}"
            pooled.setdefault(key, []).extend(ratios)
            print(f"{pid:5s} {key:12s} {geo(ratios):7.3f}x {w:4d}/{len(ratios):<3d} "
                  f"{sign_p(w, len(ratios)):7.3f}")
    print()

print("pooled over the three entries (approximate: the entries share seeds)")
for key, ratios in pooled.items():
    w = sum(1 for x in ratios if x > 1)
    print(f"      {key:12s} {geo(ratios):7.3f}x {w:4d}/{len(ratios):<3d} "
          f"{sign_p(w, len(ratios)):7.3f}")

print("\nRANKER: paired regret = shipped / best plan in the same pool, per seed")
for pid in IDS:
    ratios = [ship[pid][s] / oracle[pid][s] for s in sorted(ship[pid])]
    w = sum(1 for x in ratios if x > 1)
    print(f"{pid:5s} regret {geo(ratios):8.2f}x  {w:3d}/{len(ratios)} seeds "
          f"p={sign_p(w, len(ratios)):.3f}  "
          f"median shipped {statistics.median(ship[pid].values()):.5f} "
          f"vs best {statistics.median(oracle[pid].values()):.5f}")

print("\nPIPELINE ORACLE vs baseline med3 (what a perfect ranker would have scored)")
for pid in IDS:
    for model in ("opus", "sonnet"):
        reps = [per_seed(cand[f"{model}/{pid}/rep{r}"]) for r in (1, 2, 3)]
        ss = [s for s in sorted(oracle[pid]) if all(s in r for r in reps)]
        ratios = [statistics.median([r[s] for r in reps]) / oracle[pid][s] for s in ss]
        w = sum(1 for x in ratios if x > 1)
        print(f"{pid:5s} {model:6s} {geo(ratios):9.2f}x {w:3d}/{len(ratios)} "
              f"p={sign_p(w, len(ratios)):.3f}")

# ---------------------------------------------------------------------------
# The certified column: what a user who trusted certification rather than the
# ranker would have shipped. They differ only on G02, where `cli.py rank` chose
# 2-implicit-midpoint (uncertified) over the one certified plan, 3-strang-split.
CERTIFIED = {"G01": "1-strang-bridge-substep",
             "G02": "3-strang-split-exact-ou",
             "G03": "1-stochastic-trapezoidal"}

print("\nCERTIFIED pick vs baseline med3 (the verification thesis's own column)")
for pid in IDS:
    plans = pipe[pid]["harness_by_plan"]["plans"]
    cs = per_seed(plans[CERTIFIED[pid]]["harness"]["seed_study"])
    print(f"{pid:5s} certified={CERTIFIED[pid]:30s} "
          f"median {statistics.median(cs.values()):.5f} "
          f"(shipped {statistics.median(ship[pid].values()):.5f})")
    for model in ("opus", "sonnet"):
        reps = [per_seed(cand[f"{model}/{pid}/rep{r}"]) for r in (1, 2, 3)]
        ss = [s for s in sorted(cs) if all(s in r for r in reps)]
        ratios = [statistics.median([r[s] for r in reps]) / cs[s] for s in ss]
        w = sum(1 for x in ratios if x > 1)
        print(f"        vs {model:6s} med3 {geo(ratios):7.3f}x {w:3d}/{len(ratios)} "
              f"p={sign_p(w, len(ratios)):.3f}")
