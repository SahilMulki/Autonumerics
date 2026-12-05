import sys; sys.path.insert(0, sys.argv[1])
from rebase_analyze import *
import itertools

def draws(fname, metric):
    d = load(fname)
    g = by_id(d, metric)
    return {k: [m for _, m, _ in sorted(v)] for k, v in g.items()}

print("## SciML per-rep draws (raw pathwise/functional err), naked vs manual")
nk = draws("oneshot_sciml_naked3.json", sciml_metric)
mn = draws("oneshot_sciml_manual3.json", sciml_metric)
for k in sorted(SCIML_PIPE):
    f = lambda xs: " ".join(f"{x:.4e}" for x in xs)
    nd, md = nk.get(k, []), mn.get(k, [])
    uniq = lambda xs: len({round(math.log10(x), 6) for x in xs if x})
    print(f"  {k}  naked[{uniq(nd)} distinct]: {f(nd)}")
    print(f"       manual[{uniq(md)} distinct]: {f(md)}")

print("\n## Geomean under three different reductions (ratio = C0 / pipeline)")
for lab, D in (("SciML naked", nk), ("SciML manual", mn)):
    for red, fn in (("median-of-3", med), ("best draw (min err)", min), ("worst draw (max err)", max)):
        r = [fn(D[k]) / SCIML_PIPE[k] for k in SCIML_PIPE if D.get(k)]
        g = geomean(r)
        print(f"  {lab:<14} {red:<22} geomean {g:7.3f}x  (inverse {1/g:.3f})  wins {sum(1 for v in r if v>1.01)}/9")

print("\n## BENCHOP per-rep draws (err / gate)")
bn = draws("oneshot_benchop_c0_opus_naked3.json", benchop_metric)
bm = draws("oneshot_benchop_manual3.json", benchop_metric)
for lab, D in (("BENCHOP naked", bn), ("BENCHOP manual", bm)):
    for red, fn in (("median-of-3", med), ("best draw (min err)", min), ("worst draw (max err)", max)):
        r = [fn(D[k]) / BENCHOP_SHIP[k] for k in BENCHOP_SHIP if D.get(k)]
        g = geomean(r)
        print(f"  {lab:<14} {red:<22} geomean {g:7.3f}x  wins {sum(1 for v in r if v>1)}/10")

print("\n## Single-draw geomean spread: every one-draw-per-entry combination")
for lab, D, ship in (("BENCHOP naked", bn, BENCHOP_SHIP), ("BENCHOP manual", bm, BENCHOP_SHIP),
                     ("SciML naked", nk, SCIML_PIPE), ("SciML manual", mn, SCIML_PIPE)):
    ks = [k for k in ship if D.get(k) and len(D[k]) == 3]
    gs = [geomean([c[i] / ship[k] for i, k in zip(range(len(ks)), ks)])
          for c in itertools.product(*[[(x, ) for x in D[k]] for k in ks])] if False else None
    combos = itertools.product(*[D[k] for k in ks])
    gs = [geomean([v / ship[k] for v, k in zip(c, ks)]) for c in combos]
    print(f"  {lab:<14} n={len(gs):5d} combos  geomean range {min(gs):7.3f}x .. {max(gs):7.3f}x  "
          f"(median {statistics.median(gs):.3f}x)")
