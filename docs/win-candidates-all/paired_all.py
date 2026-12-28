"""Paired, seed-resolved head-to-head for EVERY authored win-candidate entry.

Generalises `docs/win-candidates-4/paired_analysis.py` to all six batches. Both
sides are re-graded at the same 16 seeds (verify.SEED_STUDY_BASE..+16), so each
comparison is paired seed by seed and the shared Monte-Carlo noise cancels. The
reported ratio is the GEOMETRIC MEAN of the 16 per-seed ratios (baseline/pipeline,
>1 favours the pipeline), with a two-sided sign test -- the same reduction the
recorded D04 = 2.409x headline came from. Baselines reduce the three draws per seed
as median3 (what drawing 3 times gets) and best3 (an oracle a one-shot cannot run).
"""
import json, math, os, statistics as st, sys
ROOT="/Users/sahilmulki/Autonumerics"; sys.path.insert(0,os.path.join(ROOT,"benchmark")); os.chdir(ROOT)
import problems as P

PROB={p["slug"]:p for p in P.PROBLEMS if (p.get("suite") or "").startswith("win-candidates")}
BYID={p["id"]:p for p in PROB.values()}
SN={"win-candidates":1,"win-candidates-2":2,"win-candidates-3":3,
    "win-candidates-4":4,"win-candidates-5":5,"win-candidates-6":6,
    "win-candidates-7":7,"win-candidates-8":8,"win-candidates-9":9,
    "win-candidates-10":10,
    "win-candidates-11":11,
    # R1 is authored but neither column is run, so its head-to-head cells are
    # structurally empty. Listed so the census cannot drop an authored entry -- which
    # it silently did to O1 for a session, when batch 9's row was never transcribed.
    "win-candidates-12":12}
WINNER={"W08":"1-exact-endpoint-bridge","W10":"2-exact-chi2-bessel-bridge-cv",
        "W15":"2-heun-tau-leap-cv"}

def ps(study):
    if not study or study.get("status") not in ("ok","partial"): return None
    # Either spelling: the moment studies key it `frac_tol`, the wc5 baseline
    # functional study keys it `frac_gate`. Same quantity -- the graded value over
    # its own gate -- so a reader that knows only one name silently drops a side.
    out = {}
    for r in study.get("per_seed") or []:
        v = r.get("frac_tol", r.get("frac_gate"))
        if v is not None:
            out[r["seed"]] = v
    return out

# ---------- pipeline per-seed (shipped plan / best rep) ----------
pipe={}
for fp in ["benchmark/results/pipeline/wc_unrun9.json","benchmark/results/pipeline_wc2_c2.json",
           "benchmark/results/pipeline/wc2_c2_rep2.json","benchmark/results/pipeline/wc2_c2_rep3.json",
           "docs/win-candidates-3/pipeline_wc3.json","docs/win-candidates-4/pipeline_wc4.json"]:
    if not os.path.exists(fp): continue
    for r in json.load(open(fp))["results"]:
        if r["slug"] not in PROB: continue
        d=ps((r.get("verify") or {}).get("seed_study"))
        if d: pipe.setdefault(r["id"],[]).append((os.path.basename(fp), d))
for i,plan in WINNER.items():
    fp=f"docs/win-candidates-unrun/{i.lower()}_functional_study.json"
    if os.path.exists(fp):
        d=ps(json.load(open(fp))["studies"].get(f"pipeline/{plan}"))
        if d: pipe.setdefault(i,[]).append((f"{plan} (shipped)", d))

# wc5: both sides are graded on the FUNCTIONAL axis, by its own two studies. The
# harness's --seed-study measures `moment_frac_tol`, which on that suite every branch
# passes, so using it here would compare the two sides on the axis neither loses.
WC5_BASE="docs/win-candidates-5/fnl_seed_study.json"
WC5_PIPE="docs/win-candidates-5/fnl_seed_study_pipeline.json"
if os.path.exists(WC5_PIPE):
    for r in json.load(open(WC5_PIPE))["rows"]:
        if r.get("is_winner"):
            d=ps({"status":"ok","per_seed":r["per_seed"]})
            if d: pipe.setdefault(r["id"],[]).append((r["plan"]+" (shipped)", d))

# wc6 (L1): same two-study shape as wc5, and for the same reason -- the harness's
# --seed-study grades `moment_frac_tol`, which on that entry is the control axis every
# correct solver clears by an order of magnitude (BUILD.md section 6).
WC6_PIPE="docs/win-candidates-6/fnl_seed_study_pipeline.json"
if os.path.exists(WC6_PIPE):
    for r in json.load(open(WC6_PIPE))["rows"]:
        if r.get("is_winner"):
            d=ps({"status":"ok","per_seed":r["per_seed"]})
            if d: pipe.setdefault(r["id"],[]).append((r["plan"]+" (shipped)", d))

# wc7 (M1): same two-study shape again -- M1 carries L1's moment engine verbatim, so the
# harness's --seed-study grades the one axis every correct solver clears.
WC7_PIPE="docs/win-candidates-7/fnl_seed_study_pipeline.json"
if os.path.exists(WC7_PIPE):
    for r in json.load(open(WC7_PIPE))["rows"]:
        if r.get("is_winner"):
            d=ps({"status":"ok","per_seed":r["per_seed"]})
            if d: pipe.setdefault(r["id"],[]).append((r["plan"]+" (shipped)", d))

# wc8 (N1): same two-study shape -- N1 carries M1's moment engine with two closed-form
# jump factors applied, so the harness's --seed-study again grades the one axis every
# correct solver clears. Inert until the pipeline column is studied.
WC8_PIPE="docs/win-candidates-8/fnl_seed_study_pipeline.json"
if os.path.exists(WC8_PIPE):
    for r in json.load(open(WC8_PIPE))["rows"]:
        if r.get("is_winner"):
            d=ps({"status":"ok","per_seed":r["per_seed"]})
            if d: pipe.setdefault(r["id"],[]).append((r["plan"]+" (shipped)", d))

# wc9 (O1): same two-study shape -- O1's moments are closed form and every correct solver
# grades at 0.0% mean error, so the harness's --seed-study resolves nothing and the hinge
# is the whole measurement.
WC9_PIPE="docs/win-candidates-9/fnl_seed_study_pipeline.json"
if os.path.exists(WC9_PIPE):
    with open(WC9_PIPE) as _fh:   # a context manager, unlike its siblings above, only so
        _prows = json.load(_fh)["rows"]   # this block adds no new lint finding
    for r in _prows:
        if r.get("is_winner"):
            d=ps({"status":"ok","per_seed":r["per_seed"]})
            if d:   # split across two lines, unlike its siblings, for the same reason
                pipe.setdefault(r["id"],[]).append((r["plan"]+" (shipped)", d))

# wc10 (P1): same two-study shape. The shipped plan is the one this table reports, and
# on P1 that is load-bearing in a way it has not been before: the ranker shipped
# `3-euler-maruyama-pathwise-cv`, the LEAST accurate of three certified plans, because
# the accuracy component saturates two decades below the gate (`FUNCTIONAL_DECADES = 2.0`)
# and P1's gate is 0.12, so all three read exactly 1.000. Paired regret is 2753.151x,
# 16/16, p = 0.00003 -- the largest in the programme. The two plans the ranker passed over
# BEAT `manual-best3` by 66.408x and 4.844x; the one it shipped LOSES to it by 41.5x.
# See win-candidates-10/BUILD.md section 13.
WC10_PIPE="docs/win-candidates-10/fnl_seed_study_pipeline.json"
if os.path.exists(WC10_PIPE):
    with open(WC10_PIPE) as _fh:
        _prows = json.load(_fh)["rows"]
    for r in _prows:
        if r.get("is_winner"):
            d=ps({"status":"ok","per_seed":r["per_seed"]})
            if d:
                pipe.setdefault(r["id"],[]).append((r["plan"]+" (shipped)", d))

WC11_PIPE="docs/win-candidates-11/fnl_seed_study_pipeline.json"
if os.path.exists(WC11_PIPE):
    with open(WC11_PIPE) as _fh:
        _prows = json.load(_fh)["rows"]
    for r in _prows:
        if r.get("is_winner"):
            d=ps({"status":"ok","per_seed":r["per_seed"]})
            if d:
                pipe.setdefault(r["id"],[]).append((r["plan"]+" (shipped)", d))

# wc12 (R1): same two-study shape. R1 carries V5's moment engine verbatim, so the
# harness's --seed-study grades `moment_frac_tol`, the axis every correct solver clears
# (BUILD.md section 11); the entire margin lives in the probit.
WC12_PIPE="docs/win-candidates-12/fnl_seed_study_pipeline.json"
if os.path.exists(WC12_PIPE):
    with open(WC12_PIPE) as _fh:
        _p12 = json.load(_fh)["rows"]
    for r in _p12:
        if r.get("is_winner"):
            d=ps({"status":"ok","per_seed":r["per_seed"]})
            if d:
                pipe.setdefault(r["id"],[]).append((r["plan"]+" (shipped)", d))

# ---------- baseline per-seed ----------
base={}   # id -> model -> {rep: {seed: v}}
def put(i,model,rep,d):
    if d: base.setdefault(i,{}).setdefault(model,{})[rep]=d
for k,s in json.load(open("docs/win-candidates-3/candidate_seed_study.json")).items():
    m,i,rep=k.split("/"); put(i,m,rep,ps(s))
for k,s in json.load(open("docs/win-candidates-4/baseline_seed_study.json"))["studies"].items():
    m,i,rep=k.split("/"); put(i,m,rep,ps(s))
for i in WINNER:
    fp=f"docs/win-candidates-unrun/{i.lower()}_functional_study.json"
    if not os.path.exists(fp): continue
    for k,s in json.load(open(fp))["studies"].items():
        who,_,rep=k.partition("/")
        if who in ("opus","sonnet"): put(i,who,rep,ps(s))

if os.path.exists(WC5_BASE):
    for r in json.load(open(WC5_BASE))["rows"]:
        # one "rep" per (arm, rep) pair, so median3/best3 reduce over the naked arm
        # alone -- mixing arms would reduce over six draws where every other row has
        # three, and `best3` is a count-sensitive statistic.
        if r.get("manuals") == "naked":
            put(r["id"], "opus", f"rep{r['rep']}", ps({"status":"ok","per_seed":r["per_seed"]}))

# wc6 (L1) is the same shape: a functional-only entry whose baseline column is
# resolved by its own `fnl_seed_study.json`. Its pipeline column has not been run, so
# this fills the baseline cells and leaves the comparison blank.
WC6_BASE="docs/win-candidates-6/fnl_seed_study.json"
if os.path.exists(WC6_BASE):
    for r in json.load(open(WC6_BASE))["rows"]:
        if r.get("manuals") == "naked":
            put(r["id"], "opus", f"rep{r['rep']}", ps({"status":"ok","per_seed":r["per_seed"]}))

# wc7 (M1): same shape again. One caveat specific to this entry, recorded here because
# the table cannot show it: M1 is the first row where the MANUAL arm is the stronger
# baseline -- its median is 13.7x better than the naked arm's, because one manual rep
# integrated the second latent out by quadrature while all three naked reps stopped at
# plain conditional MC. The `naked` convention is kept so this row stays comparable to
# the other 22, but it understates what a one-shot can do on M1, and any win claim here
# must be read against the manual arm as well. See win-candidates-7/headroom.py.
WC7_BASE="docs/win-candidates-7/fnl_seed_study.json"
if os.path.exists(WC7_BASE):
    for r in json.load(open(WC7_BASE))["rows"]:
        if r.get("manuals") == "naked":
            put(r["id"], "opus", f"rep{r['rep']}", ps({"status":"ok","per_seed":r["per_seed"]}))

# wc8 (N1): same shape, and the same manual-arm caveat as M1 but sharper. The ONLY
# draw of six that reached past plain conditional MC is in the manual arm
# (`c0-manual/rep3`, which sums the Poisson count out with its weights), so the
# manual arm's best-of-3 is 2.7x better than the naked arm's and sits statistically
# AT the full-jump-layer reference (1.09x, 9/16, p = 0.804). The `naked` convention
# is kept so this row stays comparable to the other 23, but on N1 it understates the
# one-shot by that much, and any win claim here must be read against the manual arm
# too -- M1's 10.102x survived the naked arm and died at 0.545x against the manual
# best-of-3. See win-candidates-8/README.md and baseline_reductions.json.
WC8_BASE="docs/win-candidates-8/fnl_seed_study.json"
if os.path.exists(WC8_BASE):
    for r in json.load(open(WC8_BASE))["rows"]:
        if r.get("manuals") == "naked":
            put(r["id"], "opus", f"rep{r['rep']}", ps({"status":"ok","per_seed":r["per_seed"]}))

# wc9 (O1): baseline column run, pipeline column unrun, so this fills the baseline cells
# and leaves the comparison structurally blank. The manual-arm caveat is at its sharpest
# here and the naked convention understates the one-shot by more than on any other row:
# all three naked reps stopped at plain conditional MC and TWO of the three manual reps
# went further, one of them reaching the author's top rung and sitting statistically AT it
# (0.88x against `r4-collapse-cv`, 10/16, p = 0.45). The naked arm leaves 195.64x of
# headroom and `manual-best3` leaves 1.03x. The convention is kept so the row stays
# comparable to the other 24, but on O1 the naked median is 118x worse than the manual
# best-of-3 and the naked cells must not be read as what a one-shot can do here. See
# win-candidates-9/README.md and headroom.json.
WC9_BASE="docs/win-candidates-9/fnl_seed_study.json"
if os.path.exists(WC9_BASE):
    with open(WC9_BASE) as _fh:   # a context manager, unlike its eight siblings above,
        _rows = json.load(_fh)["rows"]   # only so this block adds no new lint finding
    for r in _rows:
        if r.get("manuals") == "naked":
            put(r["id"], "opus", f"rep{r['rep']}", ps({"status":"ok","per_seed":r["per_seed"]}))

# wc10 (P1): both columns run 2026-12-27. The naked convention
# understates the one-shot here by MORE than on O1: all three naked reps stopped at plain
# conditional MC, and `c0-manual/rep3` removed three of the four layers and then regressed
# out an EXPONENTIAL control variate with exactly-known moments, beating the author's
# deepest published rung by 11.1x (15/16, p = 0.00052). Three rungs were written after the
# screen to measure it (win-candidates-10/BUILD.md section 4.3). The naked arm leaves
# 69.23x of headroom to `r8-four` and `manual-best3` leaves 0.09x of it -- but 54.84x
# remains to `r11-four-cv`, the post-screen rung. See win-candidates-10/README.md.
WC10_BASE="docs/win-candidates-10/fnl_seed_study.json"
if os.path.exists(WC10_BASE):
    with open(WC10_BASE) as _fh:
        _rows = json.load(_fh)["rows"]
    for r in _rows:
        if r.get("manuals") == "naked":
            put(r["id"], "opus", f"rep{r['rep']}", ps({"status":"ok","per_seed":r["per_seed"]}))

# wc11 (Q1): the one-shot column was run 2026-12-28 on the NAKED ARM ONLY, at the user's
# instruction, so there are three units and no `c0-manual` rows exist at all. The naked
# convention is not understating anything here -- it is the only convention available, and
# `naked-best3` is the strongest baseline this entry has. That is the WEAKER of the two the
# corpus uses: M1's 10.102x and O1's 142.314x both survived the naked arm and died against
# `manual-best3` (0.545x, 0.750x). All three draws condition on the occupation time and none
# builds its law; two integrate the residual shock out by Gauss-Legendre, a step worth 0.741x
# (6/16, p = 0.455). The designed rung is better by 25.488x than `naked-med3` and 17.239x
# than `naked-best3`. The pipeline column ran 2026-12-28 and SHIPPED THE POOL BEST (zero
# ranker regret, the fourth time in the corpus) -- a randomised quadrature over tau's own
# law with an ANTITHETIC corridor draw, which beat the author's deepest published rung
# `r2-exact-tau` by 27.254x (15/16, p = 0.00052). Three rungs were written after that column
# to decompose it (`r2-exact-tau-anti`, `r3-swap`, `r3-swap-anti`): the antithetic alone is
# 14.367x, the swap of which latent is sampled is a resolved LOSS at 0.803x, and the two
# together 35.111x. See win-candidates-11/README.md.
WC11_BASE="docs/win-candidates-11/fnl_seed_study.json"
if os.path.exists(WC11_BASE):
    with open(WC11_BASE) as _fh:
        _rows = json.load(_fh)["rows"]
    for r in _rows:
        if r.get("manuals") == "naked":
            put(r["id"], "opus", f"rep{r['rep']}", ps({"status":"ok","per_seed":r["per_seed"]}))

# wc12 (R1): the PRE-REGISTERED NEGATIVE, authored 2026-12-28. Neither column is run, so
# every head-to-head cell below is structurally empty and the row carries the authored
# ladder alone. Unlike every other entry in this census, R1's author does NOT expect the
# pipeline to win: its process is V5's verbatim with the payoff smoothed to a probit, and
# the harness-graded ladder puts an implementable control-variate rule 82.123x past V5's
# deepest authored rung (15/16, p = 0.00052) and the same rule COMPOSED with that rung
# 38948.424x past it (16/16). The cubic a model has actually been observed to write is a
# resolved LOSS at 0.358x, which is why the entry is a test of reach rather than of
# optimality. See win-candidates-12/BUILD.md for eight predictions registered before any
# column runs.
WC12_BASE="docs/win-candidates-12/fnl_seed_study.json"
if os.path.exists(WC12_BASE):
    with open(WC12_BASE) as _fh:
        _rows = json.load(_fh)["rows"]
    for r in _rows:
        put(r["id"], "opus", f"{r.get('manuals','naked')}-rep{r['rep']}",
            ps({"status":"ok","per_seed":r["per_seed"]}))

def gm(xs): return math.exp(sum(map(math.log,xs))/len(xs))
def sign_p(w,n):
    return min(1.0, 2*sum(math.comb(n,i) for i in range(min(w,n-w)+1))/2**n)

def cell(pv, reps, how):
    """(geomean ratio, wins, n, p) for one baseline reduction."""
    if not pv or not reps: return None
    seeds=sorted(set(pv) & set.intersection(*[set(r) for r in reps.values()]))
    if not seeds: return None
    red = (lambda s: st.median(r[s] for r in reps.values())) if how=="median3" \
          else (lambda s: min(r[s] for r in reps.values()))
    rr=[]
    for s in seeds:
        b, p = red(s), pv[s]
        if p<=0 or b<=0: continue
        rr.append(b/p)
    if not rr: return None
    w=sum(1 for x in rr if x>1)
    return gm(rr), w, len(rr), sign_p(w,len(rr))

def fmt(c):
    if c is None: return "—"
    g,w,n,p = c
    star = " ✔" if p<0.05 and w>n-w else (" ✗" if p<0.05 and w<n-w else "")
    return f"{g:.3f}x {w}/{n}{star}"

rows=[]
for s,p in sorted(PROB.items(), key=lambda kv:(SN[kv[1]["suite"]], kv[1]["id"])):
    i=p["id"]
    pvs=pipe.get(i) or []
    # pipeline's own shipped record: the one with the lowest median (its best rep)
    pv = min(pvs, key=lambda t: st.median(t[1].values()))[1] if pvs else None
    o=base.get(i,{}).get("opus"); n=base.get(i,{}).get("sonnet")
    if i=="C2":      # the record cites BOTH pipeline reps; emit each
        for tag,d in sorted(pvs, key=lambda t: st.median(t[1].values())):
            rows.append((i+"/"+("rep2" if "rep2" in tag else "rep1"), s, SN[p["suite"]], d, o, n,
                         cell(d,o,"median3"), cell(d,o,"best3"),
                         cell(d,n,"median3"), cell(d,n,"best3")))
        continue
    rows.append((i, s, SN[p["suite"]], pv, o, n,
                 cell(pv,o,"median3"), cell(pv,o,"best3"),
                 cell(pv,n,"median3"), cell(pv,n,"best3")))

hdr=(f"{'id':4} {'slug':32} {'pipe med':>9} {'O-med3':>9} {'O-best':>9} {'S-med3':>9} {'S-best':>9} "
     f"{'vs O-med3':>16} {'vs O-best3':>16}")
print(hdr); print("="*len(hdr))
cur=None
for (i,s,sn,pv,o,n,com,cob,csm,csb) in rows:
    if sn!=cur: cur=sn; print(f"-- batch {cur}")
    med=lambda d: (f"{st.median([st.median(r[k] for r in d.values()) for k in sorted(set.intersection(*[set(r) for r in d.values()]))]):.4f}" if d else "—")
    bst=lambda d: (f"{st.median([min(r[k] for r in d.values()) for k in sorted(set.intersection(*[set(r) for r in d.values()]))]):.4f}" if d else "—")
    print(f"{i:4} {s:32} {(f'{st.median(pv.values()):.4f}' if pv else '—'):>9} "
          f"{med(o):>9} {bst(o):>9} {med(n):>9} {bst(n):>9} {fmt(com):>16} {fmt(cob):>16}")
print("\n✔ = pipeline wins the sign test p<0.05   ✗ = baseline wins it   ratio = geomean(baseline/pipeline) over the common seeds")
print("medians shown are of the per-seed reduced values; all cells are the worst graded quantity as a fraction of its own gate.")
print("\nSonnet columns, same reduction:")
print(f"{'id':4} {'vs S-med3':>16} {'vs S-best3':>16}")
for (i,s,sn,pv,o,n,com,cob,csm,csb) in rows:
    if csm or csb: print(f"{i:4} {fmt(csm):>16} {fmt(csb):>16}")
