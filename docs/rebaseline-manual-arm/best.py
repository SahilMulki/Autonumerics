import sys; sys.path.insert(0, sys.argv[1])
from rebase_analyze import *
def draws(f, m):
    return {k: [x for _, x, _ in sorted(v)] for k, v in by_id(load(f), m).items()}
print("## Per-entry: does the baseline's BEST manual draw beat the pipeline?")
for lab, f, m, ship in (("SciML", "oneshot_sciml_manual3.json", sciml_metric, SCIML_PIPE),
                        ("BENCHOP", "oneshot_benchop_manual3.json", benchop_metric, BENCHOP_SHIP)):
    D = draws(f, m); print(f"\n  {lab}")
    for k in sorted(ship):
        b = min(D[k]); r = b / ship[k]
        tag = "pipeline wins" if r > 1.01 else ("tie" if r > 0.99 else "BASELINE WINS %.2fx" % (1/r))
        print(f"    {k}  best={b:.4e}  pipeline={ship[k]:.4e}  ratio={r:6.3f}  {tag}")
# M05 pooled across both manual runs
print("\n## M05 pooled: every manual and naked draw on record")
good, bad = 0, 0
for f in ("oneshot_m05_manual_opus.json", "oneshot_sciml_manual3.json"):
    for r in load(f)["results"]:
        if r["slug"] == "sde_sciml_nltest":
            e = sciml_metric(r); 
            if e < 1e-4: good += 1
            else: bad += 1
print(f"   manual: {good} good-branch / {good+bad} draws")
good, bad = 0, 0
for f in ("oneshot_m05_naked_opus.json", "oneshot_sciml_naked3.json"):
    for r in load(f)["results"]:
        if r["slug"] == "sde_sciml_nltest":
            e = sciml_metric(r)
            if e < 1e-4: good += 1
            else: bad += 1
print(f"   naked : {good} good-branch / {good+bad} draws")
# costs
print("\n## Cost")
tot = 0
for f in ("oneshot_benchop_manual3.json", "oneshot_sciml_manual3.json", "oneshot_sciml_naked3.json"):
    d = load(f); 
    c = sum((x.get("run") or {}).get("cost_usd") or 0 for x in d["results"])
    print(f"   {f:<36} n={len(d['results']):3d}  ${c:6.3f}  {d['config'].get('invocation_seconds',0)/60:.1f} min")
    tot += c
print(f"   NEW SPEND (excludes 9 resumed frozen units): ${tot:.2f}")
