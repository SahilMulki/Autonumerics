"""Paired head-to-head for the C2 pipeline run (win-candidates-2, `c0-manual` arm).

Same construction as `paired_analysis.py`: both sides are `verify.sde_seed_study` at
seeds 1000-1015, so the baseline's three reps are reduced *per seed* and every ratio is
formed within a seed -- the shared Monte-Carlo noise cancels and a two-sided sign test
applies.

C2 is NOT poolable with the G/D entries. Its baseline is the `c0-manual` condition
(the one-shot was given the manual) while wc3 and wc4's baselines are naked `c0`.
It is reported as its own column, and the stratified-floor row is carried alongside
because on C2 the baseline median already sits at the i.i.d. optimum -- see this
README's "The i.i.d. floors were not floors".
"""
import json, math, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = sys.argv[1] if sys.argv[1:] else \
    "/Users/sahilmulki/Autonumerics/benchmark/results/pipeline_wc2_c2.json"
PID = "C2"


def per_seed(s):
    return {r["seed"]: r["frac_tol"] for r in s["per_seed"]}


def sign_p(w, n):
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, n - w) + 1)) / 2 ** n)


def geo(xs):
    return math.exp(sum(math.log(max(x, 1e-300)) for x in xs) / len(xs))


cand = json.load(open(os.path.join(HERE, "candidate_seed_study.json")))
vr = per_seed(json.load(open(os.path.join(HERE, "floors_c_vr.json")))[PID])
iid = per_seed(json.load(open(os.path.join(HERE, "floors_c.json")))[PID])
res = {r["id"]: r for r in json.load(open(RESULTS))["results"]}
r = res[PID]

ship = per_seed(r["verify"]["seed_study"])
pools = {}
for name, p in (r.get("harness_by_plan") or {}).get("plans", {}).items():
    ss = (p.get("harness") or {}).get("seed_study") or {}
    if ss.get("per_seed"):
        pools[name] = per_seed(ss)
oracle = {s: min(p[s] for p in pools.values() if s in p) for s in ship} if pools else {}

print(f"verdict: {r.get('verdict')}   cost: {(r.get('run') or {}).get('cost')}")
print(f"best plan per STATE: {r.get('best_plan')}\n")
print("every plan, 16-seed median fraction of gate")
for name, p in sorted(pools.items()):
    mark = "  <- shipped" if p == ship else ""
    print(f"  {name:44s} {statistics.median(p.values()):.6g}{mark}")
print(f"  {'SHIPPED':44s} {statistics.median(ship.values()):.6g}")
if oracle:
    print(f"  {'POOL ORACLE':44s} {statistics.median(oracle.values()):.6g}")

print("\npaired ratios (other / pipeline-shipped; >1 = pipeline more accurate)")
hdr = f"{'side':24s} {'geomean':>9s} {'seeds':>8s} {'p':>7s}"
print(hdr); print("-" * len(hdr))
rows = []
for model in ("opus", "sonnet"):
    reps = [per_seed(cand[f"{model}/{PID}/rep{i}"]) for i in (1, 2, 3)]
    for label, red in (("med3", statistics.median), ("best3", min)):
        rows.append((f"{model} {label}", {s: red([x[s] for x in reps])
                                          for s in ship if all(s in x for x in reps)}))
rows.append(("floor i.i.d.", iid))
rows.append(("floor stratified", vr))
for label, other in rows:
    ss = [s for s in sorted(ship) if s in other]
    ratios = [other[s] / ship[s] for s in ss]
    w = sum(1 for x in ratios if x > 1)
    print(f"{label:24s} {geo(ratios):8.3g}x {w:3d}/{len(ratios):<3d} "
          f"{sign_p(w, len(ratios)):7.3f}")

if oracle:
    ratios = [ship[s] / oracle[s] for s in ship]
    w = sum(1 for x in ratios if x > 1)
    print(f"\nranker regret (shipped/best in pool): {geo(ratios):.3g}x  "
          f"{w}/{len(ratios)} seeds  p={sign_p(w, len(ratios)):.3f}")
