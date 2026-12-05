import sys; sys.path.insert(0, sys.argv[1])
from rebase_analyze import *

def column(fname, metric, only_pass=False):
    d = load(fname)
    if d is None:
        return None, None, None
    g = by_id(d, metric, only_pass=only_pass)
    return ({k: med([m for _, m, _ in v]) for k, v in g.items()}, g,
            (d.get("config") or {}))

def verdicts(g):
    out = {}
    for k, v in g.items():
        out[k] = [vd for _, _, vd in v]
    return out

print("=" * 78); print("RE-BASELINE: manual arm vs the frozen naked arm"); print("=" * 78)

# ---------------- BENCHOP ----------------
nk, nkg, _ = column("oneshot_benchop_c0_opus_naked3.json", benchop_metric)
mn, mng, cfg = column("oneshot_benchop_manual3.json", benchop_metric)
if mn:
    print(f"\n## BENCHOP  (metric: worst functional err / its own gate; ratio = C0 median / pipeline ship)")
    print(f"   manual config: c0_max_turns={cfg.get('c0_max_turns')} reps={cfg.get('reps')} solver_timeout={cfg.get('solver_timeout_s')}")
    print(f"\n{'id':<5}{'naked med':>11}{'manual med':>12}{'ship':>9}"
          f"{'naked x':>9}{'manual x':>10}  {'manual draws':<26} verdicts")
    rn, rm = {}, {}
    for k in sorted(BENCHOP_SHIP):
        n, m, sh = nk.get(k), mn.get(k), BENCHOP_SHIP[k]
        rn[k] = n / sh if n else None
        rm[k] = m / sh if m else None
        draws = ",".join(f"{d:.4f}" if isinstance(d,(int,float)) else "-" for _,d,_ in sorted(mng.get(k,[])))
        vs = ",".join(v[:4] for _,_,v in sorted(mng.get(k,[])))
        print(f"{k:<5}{(f'{n:.4f}' if n else '-'):>11}{(f'{m:.4f}' if m else '-'):>12}{sh:>9.4f}"
              f"{(f'{rn[k]:.2f}' if rn[k] else '-'):>9}{(f'{rm[k]:.2f}' if rm[k] else '-'):>10}  {draws:<26} {vs}")
    gn, gm = geomean(list(rn.values())), geomean(list(rm.values()))
    wn = sum(1 for v in rn.values() if v and v > 1); wm = sum(1 for v in rm.values() if v and v > 1)
    print(f"\n   naked : geomean {gn:.3f}x, {wn} wins of 10")
    print(f"   manual: geomean {gm:.3f}x, {wm} wins of 10"
          + (f"   -> margin shrinks {gn/gm:.2f}x" if gm else ""))

# ---------------- SciML ----------------
nk3, nk3g, cfg3 = column("oneshot_sciml_naked3.json", sciml_metric)
ms, msg, cfgm = column("oneshot_sciml_manual3.json", sciml_metric)
if ms or nk3:
    print(f"\n## SciML scheme-matched  (metric: raw err; ratio = C0 / pipeline run 3)")
    print(f"\n{'id':<5}{'cold(1)':>11}{'naked3 med':>12}{'manual3 med':>13}{'pipeline':>12}"
          f"{'cold x':>8}{'nk3 x':>8}{'man x':>8}")
    rc, rn3, rm3 = {}, {}, {}
    for k in sorted(SCIML_PIPE):
        p = SCIML_PIPE[k]; c = SCIML_PUBLISHED_COLD[k]
        n3 = (nk3 or {}).get(k); m3 = (ms or {}).get(k)
        rc[k] = c / p; rn3[k] = n3 / p if n3 else None; rm3[k] = m3 / p if m3 else None
        print(f"{k:<5}{c:>11.4e}{(f'{n3:.4e}' if n3 else '-'):>12}{(f'{m3:.4e}' if m3 else '-'):>13}"
              f"{p:>12.4e}{rc[k]:>8.2f}{(f'{rn3[k]:.2f}' if rn3[k] else '-'):>8}"
              f"{(f'{rm3[k]:.2f}' if rm3[k] else '-'):>8}")
    for lab, r in (("cold (published)", rc), ("naked x3", rn3), ("manual x3", rm3)):
        vals = [v for v in r.values() if v]
        if len(vals) < 9: 
            print(f"   {lab:<18}: incomplete ({len(vals)}/9)")
            continue
        g = geomean(vals)
        print(f"   {lab:<18}: geomean {g:.3f}x (inverse {1/g:.3f}), "
              f"{sum(1 for v in vals if v > 1.01)} wins / "
              f"{sum(1 for v in vals if 0.99 <= v <= 1.01)} ties / "
              f"{sum(1 for v in vals if v < 0.99)} losses")

# ---------------- draw spread (the F4 read) ----------------
print("\n## Draw spread (max/min over reps) -- the F4 lottery, naked vs manual")
for lab, g in (("BENCHOP naked", nkg), ("BENCHOP manual", mng),
               ("SciML naked3", nk3g), ("SciML manual3", msg)):
    if not g: continue
    sp = []
    for k, v in g.items():
        xs = [m for _, m, _ in v if isinstance(m,(int,float)) and m > 0]
        if len(xs) >= 2 and min(xs) > 0: sp.append(max(xs)/min(xs))
    if sp:
        print(f"   {lab:<16} median spread {statistics.median(sp):.2f}x  "
              f"max {max(sp):.2f}x  n={len(sp)}")
