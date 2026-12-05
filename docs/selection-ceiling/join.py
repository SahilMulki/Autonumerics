"""Oracle-vs-oracle join: the pipeline's pool ceiling against the baseline's best draw.

Both sides in the SAME unit -- harness error as a fraction of that entry's own gate --
computed by `rank_study`'s own code so the metric cannot drift between the halves.

Symmetry claim: the pipeline writes ~3 plans and must pick one blind; the baseline
takes ~3 draws and (here) is handed its best. Giving BOTH sides their best of ~3
removes the asymmetry the re-baseline flagged, in the direction that favours neither.
"""
import json, math, os, statistics, sys

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, ROOT)
from benchmark import rank_study as RS            # noqa: E402

REBASE = os.path.join(ROOT, "docs/rebaseline-manual-arm")


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def draws(path):
    """{id: [fraction-of-gate error, per rep]} for a one-shot baseline file."""
    out = {}
    for r in json.load(open(path))["results"]:
        e = RS._c0_error(r.get("verify"))
        if e is not None:
            out.setdefault(r["id"], []).append(e)
    return out


def gate(path):
    """{id: the tolerance the harness actually applied}, to un-normalise for checks."""
    out = {}
    for r in json.load(open(path))["results"]:
        v = r.get("verify") or {}
        t = v.get("pathwise_tol_used") or v.get("functional_tol")
        if t:
            out[r["id"]] = float(t)
    return out


def pipeline(paths):
    """{id: (shipped error, oracle error, n plans)} in fraction-of-gate units."""
    out = {}
    for pool in RS.pools(paths):
        graded = [p for p in pool["plans"] if p["error"] is not None]
        shipped = next((p for p in pool["plans"] if p["shipped"]), None)
        out[pool["id"]] = {
            "shipped": shipped["error"] if shipped else None,
            "oracle": pool["best"]["error"],
            "n": len(graded),
            "slug": pool["slug"],
        }
    return out


# ---------------------------------------------------------------- validation gate
print("=" * 78)
print("VALIDATION -- reproduce the published pipeline column before reporting new numbers")
print("=" * 78)
sys.path.insert(0, REBASE)
from rebase_analyze import SCIML_PIPE, BENCHOP_SHIP      # noqa: E402

# The published SciML column is run 3 (`pipeline/sciml_run3/`), NOT the probe pools
# `rank_study.SCIML` scores -- different run, different winning plans. Validated by
# name: run 3's winners reproduce 2.2's "winning plan" column entry for entry.
SCIML_RUN3 = ("benchmark/results/pipeline/sciml_run3/sciml_run3.json",)
# B03's pool is in its own file; run 4 is the one 2.1 transcribes (ship 0.0391).
BENCHOP = ("benchmark/results/pipeline/benchop_sonnet.json",
           "benchmark/results/pipeline/benchop_sonnet_other9_run2.json",
           "benchmark/results/pipeline/benchop_b03_sonnet_run4.json")

sciml_pipe = pipeline(SCIML_RUN3)
sciml_gate = gate(os.path.join(REBASE, "oneshot_sciml_manual3.json"))
ok = bad = 0
for k, want in sorted(SCIML_PIPE.items()):
    got = sciml_pipe.get(k, {}).get("shipped")
    g = sciml_gate.get(k)
    raw = got * g if (got is not None and g) else None
    hit = raw is not None and abs(raw - want) / want <= 0.05
    ok, bad = ok + hit, bad + (not hit)
    if not hit:
        print(f"   MISS {k}: shipped*gate={raw!r} vs published {want!r}")
print(f"[{'OK ' if not bad else 'FAIL'}] SciML shipped column: {ok}/{len(SCIML_PIPE)} reproduced"
      f" (shipped fraction-of-gate x the entry's gate == the published raw error)")

bench_pipe = {k: v for k, v in pipeline(BENCHOP).items() if k.startswith("B")}
ok2 = bad2 = 0
for k, want in sorted(BENCHOP_SHIP.items()):
    got = bench_pipe.get(k, {}).get("shipped")
    hit = got is not None and abs(got - want) / want <= 0.05
    ok2, bad2 = ok2 + hit, bad2 + (not hit)
print(f"[{'OK ' if not bad2 else 'FAIL'}] BENCHOP shipped column: {ok2}/{len(BENCHOP_SHIP)} reproduced"
      f"  -> {'joinable' if not bad2 else 'NOT joinable'}")

# ---------------------------------------------------------------------- the join
CASES = [
    ("SciML", SCIML_RUN3, "oneshot_sciml_manual3.json", "manual x3", True),
    ("SciML", SCIML_RUN3, "oneshot_sciml_naked3.json", "naked x3 (no manual)", False),
    ("BENCHOP", BENCHOP, "oneshot_benchop_manual3.json", "manual x3", True),
    ("notable", RS.NOTABLE, None, "naked x3 (no manual)", False),
]

for label, pool_paths, base_file, arm, headline in CASES:
    pipe = {k: v for k, v in pipeline(pool_paths).items()
            if label != "BENCHOP" or k.startswith("B")}
    if base_file:
        D = draws(os.path.join(REBASE, base_file))
    else:
        D = draws(os.path.join(ROOT, RS.NOTABLE_C0))
    print()
    print("=" * 78)
    print(f"{label}  --  pipeline pool ceiling  vs  baseline {arm}"
          f"{'' if headline else '   [reference]'}")
    print("=" * 78)
    print(f"{'':5} {'plans':>5} {'shipped':>10} {'ORACLE':>10} | {'base med':>9}"
          f" {'base BEST':>10} | {'ship/med':>9} {'ORACLE vs BEST':>15}")
    r_ship_med, r_or_best, r_or_med, r_ship_best, r_rank = [], [], [], [], []
    for k in sorted(set(pipe) & set(D)):
        p, d = pipe[k], D[k]
        med, best = statistics.median(d), min(d)
        a = (med / p["shipped"]) if p["shipped"] else None
        b = med / p["oracle"]
        c = best / p["oracle"]
        if a: r_ship_med.append(a)
        r_or_med.append(b)
        r_or_best.append(c)
        if p["shipped"]:
            r_ship_best.append(best / p["shipped"])
            r_rank.append(p["shipped"] / p["oracle"])
        verdict = ("pipeline" if c > 1.01 else ("tie" if c > 0.99 else "BASELINE"))
        print(f"{k:5} {p['n']:5d} {p['shipped']:10.4f} {p['oracle']:10.4f} |"
              f" {med:9.4f} {best:10.4f} | {a:9.3f} {c:9.3f} {verdict:>6}")
    print(f"      geomean   shipped vs baseline median : {geomean(r_ship_med):.3f}"
          "   (the shipped comparison)")
    print(f"      geomean   ORACLE  vs baseline median : {geomean(r_or_med):.3f}")
    print(f"      geomean   ORACLE  vs baseline BEST   : {geomean(r_or_best):.3f}"
          "   <-- symmetric, oracle both sides")
    wins = sum(1 for x in r_or_best if x > 1.01)
    print(f"      pipeline beats the baseline's best draw on {wins}/{len(r_or_best)} entries")
    print(f"      DECOMPOSITION, vs the SAME baseline best draw:")
    print(f"        as it ships (blind pick)        {geomean(r_ship_best):.3f}")
    print(f"        with a perfect ranker           {geomean(r_or_best):.3f}")
    print(f"        => ranking headroom              {geomean(r_rank):.3f}x"
          f"   (what a ranker fix can buy, this run)")
