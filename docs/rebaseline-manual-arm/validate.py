import sys; sys.path.insert(0, sys.argv[1])
from rebase_analyze import *

ok = True
# BENCHOP: reproduce 2.1's C0 median column from the frozen naked file
d = load("oneshot_benchop_c0_opus_naked3.json")
g = by_id(d, benchop_metric)
got = {k: med([m for _, m, _ in v]) for k, v in g.items()}
for k in sorted(got):
    print(f"  {k}: draws={sorted(round(m,4) for _,m,_ in g[k])} median={got[k]:.4f} published={BENCHOP_PUBLISHED_MEDIAN[k]:.4f}")
ok &= check("BENCHOP 2.1 C0 median", got, BENCHOP_PUBLISHED_MEDIAN)
ratios = {k: BENCHOP_PUBLISHED_MEDIAN[k] / BENCHOP_SHIP[k] for k in BENCHOP_SHIP}
print("  published-table geomean = %.3fx, wins = %d/10" % (
    geomean(list(ratios.values())), sum(1 for v in ratios.values() if v > 1)))

# SciML: reproduce 2.2's C0 cold column
d = load("oneshot_sciml_scheme_matched.json")
g = by_id(d, sciml_metric)
got = {k: med([m for _, m, _ in v]) for k, v in g.items()}
ok &= check("SciML 2.2 C0 cold", got, SCIML_PUBLISHED_COLD)
r2 = {k: SCIML_PUBLISHED_COLD[k] / SCIML_PIPE[k] for k in SCIML_PIPE}
print("  published-table geomean = %.3fx (inverse %.3f), wins = %d/9" % (
    geomean(list(r2.values())), 1/geomean(list(r2.values())),
    sum(1 for v in r2.values() if v > 1.01)))
print("\nVALIDATION", "PASSED" if ok else "FAILED")
