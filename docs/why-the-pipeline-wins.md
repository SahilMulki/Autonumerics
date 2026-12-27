# Why the pipeline beats a one-shot, and how to build the next problem that proves it

**Status: analysis, 2026-12-25; L1's pipeline column folded in 2026-12-26.** No run was
commissioned by this document. Every number is read from a results file
already on disk and the file is named at the point of use. Written to be used as an
authoring guide: §5 is a checklist, §6 is the pre-registration procedure, §7 is a list of
candidate constructions, §8 is the list of things in the existing record that an author
must *not* inherit.

This supersedes nothing. [`where-the-pipeline-wins.md`](where-the-pipeline-wins.md)
(2026-12-02) is the corpus-wide ledger across all five suites and its feature analysis
(§4, §6) still holds; it was written before four of the six current wins existed, so its
"one gate-crossing claim" framing is now one of two mechanisms rather than the whole
story. The full 22-entry authoring table is
[`win-candidates-all/README.md`](win-candidates-all/README.md).

**Convention.** Error is in **gate units** — the worst graded quantity divided by its own
declared tolerance, so 1.0 is the pass line and lower is better. `ratio = baseline /
pipeline`, so **above 1.0 favours the pipeline**. Every ratio quoted as resolved is a
**paired** reduction: both sides re-graded at the same 16 seeds, ratio = geometric mean of
the 16 per-seed ratios, with a two-sided sign test. A ratio of medians is a different
number and does not reproduce the record (D04: 1.70x vs the paired 2.409x).

---

## 1. The eight wins

| id | slug | route | pipeline | Opus med3 | Opus best3 | vs med3 | vs best3 |
|---|---|---|---|---|---|---|---|
| **H08** | 3/2 volatility | functional | 0.0610 | 1.0008 | 0.0309 | **16.41x, 25.6σ** | **0.51x — loses** |
| **C2** | `sde_fractional_gbm_young` | moments + functional | 0.0021 | 0.2067 | 0.0993 | **96.4x 16/16** | **48.2x 16/16** |
| **D04** | `sde_lamperti_route_control` | moments | 0.0432 | 0.0887 | 0.0429 | **2.409x 13/16** | 1.255x 8/16 |
| **V1** | `sde_jump_series_moderate` | functional | 0.0022 | 0.1209 | 0.0386 | **65.5x 16/16** | **21.1x 15/16** |
| **V5** | `sde_jump_series_common` | functional | 0.0050 | 0.1404 | 0.0408 | **32.7x 16/16** | **8.26x 16/16** |
| **L1** | `sde_vol_mixture_quarters` | functional | 0.0000060 | 0.0056 | 0.0019 | **841.9x 16/16** | **206.0x 16/16** |
| **M1** | `sde_variance_damped_call` | functional | 0.00058 | 0.0056 | 0.0056 | **10.10x 16/16** | **10.10x 16/16** |
| **N1** | `sde_jump_damped_call` | functional | 0.0000047 | 0.0457 | 0.0151 | **870.9x 16/16** | **280.8x 16/16** |

Sources: H08 [`plan-harden-notable.md`](plan-harden-notable.md) §31 (12-seed bands, not the
16-seed paired form — its column predates that reduction); C2
[`win-candidates-3/README.md`](win-candidates-3/README.md) and `c2-pipeline/`; D04
[`win-candidates-4/README.md`](win-candidates-4/README.md); V1/V5
[`win-candidates-5/README.md`](win-candidates-5/README.md) with
`fnl_seed_study.json` + `fnl_seed_study_pipeline.json`; L1
[`win-candidates-6/README.md`](win-candidates-6/README.md) with its three seed studies; M1
[`win-candidates-7/README.md`](win-candidates-7/README.md) with its three seed studies and
`headroom.json`; N1 [`win-candidates-8/README.md`](win-candidates-8/README.md) with its
three seed studies and `headroom.json`.

**M1's row is the naked arm, and that is a load-bearing caveat.** Every cell in this table
reduces over the naked arm. On M1 the *manual* arm is the stronger baseline, and against its
best-of-three the pipeline is **0.545x at 6/16, p = 0.45 — not a win**, because one one-shot
draw reached the same two-latent lever and implemented it better than the shipped plan. M1 is
the first win in the corpus whose margin does not survive the strongest reduction; read it
with §7.6. **N1's row is the naked arm for the same reason and does not share the
problem**: its manual arm is also the stronger baseline, by 2.7x, and the margin survives
there at **90.672x, 16/16, p = 0.00003**. M1 stays the only win in the corpus that dies
against the strongest reduction — V1 (50.5x), V5 (28.9x), L1 (621.7x) and N1 all clear it.

**These eight are not one phenomenon.** They split cleanly in the last column, and the split
is the single most useful fact in this document.

---

## 2. Two mechanisms

### Mechanism A — estimator headroom the one-shot does not reach for (C2, V1, V5, L1, M1, N1)

On these six a **better estimator of the same quantity exists**, is worth one to three
orders of magnitude, and is invisible to a solver that writes the obvious program. The
margin is not accuracy of integration; both sides integrate correctly. The margin is
**variance per path**.

The headroom is measurable before any model runs, by writing the estimator ladder yourself.
From [`win-candidates-5/BUILD.md`](win-candidates-5/BUILD.md) §2, 24 paired seeds at the
entry's own path count — median relative error, and the paired ratio against the direct
average:

| estimator | V1 | ratio | V5 | ratio |
|---|---|---|---|---|
| `r0` direct average | 1.587% | 1.0x | 0.310% | 1.0x |
| `r1` + Gaussian part integrated out | 1.205% | 1.4x | 0.330% | 0.9x |
| `r2` + jump counts enumerated | 0.321% | 5.6x | 0.177% | 1.1x |
| `r2` + paths weighted by contribution | 0.092% | 15.3x | 0.041% | 3.9x |
| `r3'` + jump sizes stratified | 0.043% | **35.7x** | 0.010% | **18.4x** |

C2's version of the same measurement
([`win-candidates-3/README.md`](win-candidates-3/README.md), `floors_vr.py`): i.i.d. floor
0.1511 in gate units, stratified floor 2.139e-03 — **71x** — and against Opus's median
**96.4x**, 16/16 seeds, p<0.001.

What the one-shot actually does on this axis is the crux. Opus wrote **conditional Monte
Carlo** — `r1`, worth a measured 1.4x on V1 and 0.9x on V5 — and stopped. Seed-resolved it
took **2.20x of V1's 35.7x** and 3.04x of V5's 18.4x. It is not that it got the mathematics
wrong; it got the mathematics right and left the variance on the table, because the entry
passes without it.

Why conditional MC and nothing further: it is **the one lever `references/sde_manual.md`
names**. Re-verified 2026-12-25 by `grep -ic` over that file — `conditional` 7,
`control variate` 4, `antithetic` 1, and **0** for each of `stratif`, `importance`, `tilt`,
`sobol`, `girsanov`, `likelihood ratio`, `quadrature`, `quasi-monte`. The manual's rule 4
actively tells a plan pool *not* to spend a slot on variance reduction, and the pipeline
spends one anyway.

### Mechanism B — the one-shot's scheme choice is a lottery straddling the gate (H08, D04)

On these two there is no estimator lever. There is a **distribution of programs**, and the
pipeline wins by never drawing the bad one.

H08 is the clean case ([`plan-harden-notable.md`](plan-harden-notable.md) §31). Each
baseline rep is individually well determined — 12 seeds, SE ≈ 0.010 — and the three reps
are three different schemes spanning **46x across the pass line**:

| rep | 12-seed median | |
|---|---|---|
| rep1 | **0.0309** | 32x inside the gate |
| rep2 | **1.0008** | almost exactly *on* the pass line |
| rep3 | **1.4253** | **fails** |

while all three pipeline plans land inside: 0.0290 / 0.0204 / 0.0610. The one-shot finds a
good scheme roughly one time in three. **H08 is the only gate-crossing accuracy win in the
whole corpus** — the only entry where the pipeline passes a gate the median one-shot does
not.

D04 is the same mechanism with a smaller spread. Its SDE, `dX = (c − γX)dt + s0·√(1+X²)dW`,
has **no closed-form transition density**; the graded quantities are the mean and variance
at T=1 against 5% / 12% gates, with ground truth from the backward Kolmogorov equation to
5.2e-07. Opus's rep1 — exact flow of the linear drift plus a Milstein noise increment, no
substepping — is a **correct integrator of the right SDE** sitting at 10.66% variance error
against a 12% gate. Pure discretisation error, 21.5x the harness margin of draw-to-draw
spread, and the pipeline's three-scheme pool simply does not have a tail that long.

### The distinguishing test: best-of-three

This is where the two mechanisms separate, and it is the bar that matters.

- Mechanism A clears it. C2 48.2x, V1 21.053x (15/16, p=0.00052), V5 8.260x (16/16).
- Mechanism B does not. D04 1.255x, 8/16, **p=1.00**. H08 is 1.97x *worse* than the
  baseline's best rep, and 0.51x — a resolved loss — if scored against its luckiest draw.

The reason is structural, not incidental. A lottery win says the pipeline's *floor* is
higher than the one-shot's *median*; it says nothing about its ceiling, and a user who
draws three times and keeps the best gets the one-shot's ceiling for a fifth of the price.
An estimator win says the pipeline reached a program the one-shot does not write **on any
draw** — which is why every draw loses, not just the median one.

**Build for Mechanism A.** Mechanism B is real, is worth reporting, and is the only
gate-crossing evidence there is; but it is a claim about variance of outcome, it needs a
three-rep baseline and a seed band to even state, and `where-the-pipeline-wins.md` §F4
already measured that it **does not generalise** — across BENCHOP's ten problems the rank
correlation between baseline draw spread and win ratio is Spearman **−0.19**.

---

## 3. What the pipeline actually has that a one-shot does not

Three things, and only the first two are load-bearing in the six wins.

1. **It instantiates more than one program and grades them.** Three plans, each a different
   family. On H08 this is the whole win. On D04 it is the whole win. On V1/V5 it is what
   puts an exact-transition plan next to a Milstein plan (0.0022 vs 0.0969 — **44x**).
2. **It can select on an axis it can measure without the answer.** Estimator variance is
   self-measurable: a seed study, a path-count ladder and a reported standard error all see
   it, and the ranker can act on it blind. Bias cannot be measured without the truth. This
   is the deep reason all three Mechanism-A wins are variance wins, and the reason the
   programme's 18 deaths were all on the bias axis.
3. **It writes more sophisticated estimators than a one-shot does.** True, but **do not
   rely on it** — see §8.3. V1's shipped plan integrates X out given the jump sum, then adds
   a least-squares regression control variate on the count indicators and `A, e^A, e^{2A}`
   with control means from the Kummer `1F1` MGF in closed form, landing at 0.0175% against
   `r3'`'s 0.043%. Opus, one-shot, on U2 wrote a three-layer estimator that beat `r3'` by
   13x. Both sides can invent; the pipeline more reliably does.

**Selection is not required for a win, and can destroy one.** On H08 the ranker shipped the
*worst* of its three plans (`wrong_plan_won: True`, 0.0610 against a pool best of 0.0204)
and the entry still won by 16.41x. On D04 it shipped `2-lamperti-heun` 0.0394 over
`1-moment-matched-gaussian` 0.0221 and still won by 2.409x. On V1 and V5 it picked
correctly. But G03 records a **185x ranking regret** and H07 a 5.76x loss that was 100%
ranking defect. A well-designed entry survives a bad pick; it should not depend on a good
one.

---

## 4. Why the other 17 entries died or tied

The authoring programme is 21 entries. Four won. The failures are not random and each
mechanism tells you something not to build.

| mechanism | evidence | the lesson |
|---|---|---|
| **Step traps are unenforceable on the moments route** | 14 of 18 naked solvers set `h = dt/M` with M chosen expressly to kill the stiffness; the graded `dt` bounds only the outer loop | A discriminator a solver can delete is not a discriminator. Step traps belong on the pathwise route or nowhere. |
| **Derivations get derived** | Batch 3: 24/24 PASS, **not one** of 24 solvers dropped the `½D'` / `½σσ'` term; the wrong branch was refinement-proof (111.4% at `dt`, 114.6% at 25 substeps) and nobody took it | The entries were *answered*, not evaded. "A plausible wrong branch exists" is not evidence anyone will take it. |
| **The obvious program is already correct** | W02–W05, pathwise route, **1.00x to four digits** on both baselines | On an exactly-samplable process graded by strong error there is one correct program and everyone writes it. |
| **Recall beats invention** | C1's 783x of headroom untaken by both sides *and* Sonnet rep3 independently writing the closed form at 8.5e-14, putting best-of-3 permanently out of reach | If the answer has a published closed form, one draw in six will remember it and the entry is dead on the best-of-3 axis. |
| **Elaboration is a liability** | D02 and D04 both: the pipeline preferred the transformed scheme over the near-exact `1-moment-matched-gaussian` sampler. H05 0.651x | Where the simplest scheme is exact in law, sophistication costs accuracy. |

And the one that is the exact inverse of a win: **C1 and C2 are the same construction with
opposite outcomes.** C1's 1.000x is both sides landing on the i.i.d. sampling floor to 12
digits with 783x of measured estimator headroom untouched; C2 is that headroom taken, at
96–126x. The pair is the cleanest evidence in the corpus that the win axis is the
estimator, not the integrator — and it is also the warning that *headroom existing is not
headroom taken*. Headroom is an upper bound on a win, nothing more.

---

## 5. The checklist

A candidate for Mechanism A must satisfy all seven. Each is stated with the entry that
earned it and the entry that would have been saved by it.

1. **The path law is exactly samplable.** Not "the ground truth is exact" — *the solver can
   draw the terminal state without discretising*. C2: `S_T = S0·exp(μT + σB^H_T)`. V1:
   `X_T = X0·exp((μ−σ²/2)T + σW_T + A_T)`. This closes the bias axis by construction, so
   the whole margin sits on the axis the pipeline can measure. It also neutralises
   `forced-step-not-enforceable` by turning it into the premise: let them substep, it buys
   nothing. *Counter-case: D04 fails this and is a Mechanism-B entry.*
2. **A ladder of estimators exists and you have measured it.** Direct average → one
   conditioning → one summation → one stratification, each measured paired at the entry's
   path count. You need the top of the ladder at **≥10x** the bottom. V1 35.7x, V5 18.4x,
   C2 71x.
3. **The graded quantity has no closed form that a model might recall.** V1's jump sizes are
   `Beta(2,5)`, so the N-fold convolution has none. Lognormal jumps would give Merton's
   series, and a series you can recall is not a margin — that is precisely why the entry is
   not `sde_merton_jump_call`.
4. **The lever is one the manual does not name.** Enumerating or stratifying a discrete
   latent; stratifying a continuous one; tilting an intensity. Not conditional MC, not
   control variates, not antithetics — those are named, so the one-shot writes them and the
   margin collapses to 1.4x.
5. **The gate is passable by the obvious program.** Counter-intuitive but measured: a 15–40x
   estimator margin **cannot** produce a FAIL. 40x in error is 1600x in paths, and 1600x the
   supplied count is 40 s of the 300 s solver budget, so brute force reaches any gate you
   could set. A FAIL needs roughly **128x** of headroom to survive the budget. Set the gate
   so the naive estimator passes and read the **error ratio**, not the verdict.
6. **The gate is expressible at all.** A *precision* gate is not available on the functional
   route: `verify._sde_functional_levels` re-solves at `num_paths // 4` and requires the two
   values to differ to the bit, so a deterministic quadrature is rejected as a `constant`.
   Only a variance gate survives. This killed the first build of U2 and is the structural
   sibling of `forced-step-not-enforceable`.
7. **The margin is read seed-resolved, on the axis that discriminates.** Non-negotiable.
   The single graded seed misread a wc5 unit by up to **29.8x** (V5 naked rep1: 0.0047x of
   gate at the contract seed, 0.1404x median), per-unit p90/p10 spreads run 3.6x–16.1x, and
   wc4 reversed **three of four** single-seed verdicts. Note also that the harness's own
   `--seed-study` grades *moments only* — on a functional entry it returns
   `not_applicable`, which is why wc5 needed `fnl_seed_study.py` on both sides and why
   H08's column is 12-seed bands rather than the paired form.

---

## 6. Pre-registration: measure before you spend

The discipline that produced the only two batches with wins. Batches 1–4 argued their
designs; batch 5 probed them, and the probes killed four candidates at **$0** before any
screen ran.

1. **Write the truth engine first and validate it independently.** V1/V5's Fourier
   (Carr–Madan) engine was validated against a 20M-path sample to that sample's own
   standard error. Freeze the literal in `problems.py`.
2. **Write the estimator ladder as real solvers** under the actual contract (numpy + stdlib,
   no scipy) and run it paired over ≥24 seeds at the entry's own path count. This is the
   headroom number in condition 2 and the gate calibration in condition 5 at once.
3. **Record what you predict and in what direction it would be falsified.** V5 was
   pre-registered as a ~1x negative control; it came in at 32.7x. That is a failed control,
   stated as such in §8.2 — and the record is more useful for having the prediction in it.
4. **Screen the one-shot baseline next, three reps, both knowledge arms, then seed-resolve
   it.** This is cheap: 18 units of wc5 cost **$3.91** and ran in 10.8 minutes. It is also
   where entries die — U2 died here, at a tenth of what the pipeline column would have cost.
5. **Only then run the pipeline column.** With cost: it is recorded per problem at
   `run.cost.usd` with a per-model breakdown (*not* `run.cost_usd`), and it is null if the
   conductor times out before writing it, which is why C1's true batch-1 total is only known
   to ±$2.

**What the wins cost.** Pipeline: H08 $9.53, C2 $9.79, D04 $4.02, V1 $6.08, V5 $6.85,
L1 $13.67, M1 $7.51, N1 $10.47, O1 $8.84 — **$76.76** for nine wins. The baseline columns they
are measured against cost $1.05 (nine naked Opus draws, wc4), $3.91 (eighteen units, wc5),
$1.30 (six units, wc6), $1.50 (six units, wc7), $1.46 (six units, wc8) and $1.48 (six units,
wc9).
The pipeline is **6–20x the cost per entry**, and a user who draws a one-shot three times
and keeps the best beats it outright on H08 and D04 — and ties it on M1 and O1 once the
stronger of the two knowledge arms is used. On O1 that comparison is the starkest in the
corpus: **$8.84 against $0.34**, the cost of the single manual draw that reached the same
place, for a paired 0.750x (p = 0.455). L1 is the most expensive single entry
in the corpus and also the largest margin, at 841.9x for $13.67 against $1.30 — so the cost
ratio is roughly constant and it is the *margin* that varies by three orders of magnitude.
Any claim built on these wins has to carry that number.

---

## 7. Constructions that satisfy §5

Ordered by how much of the checklist is already measured. These are families, not entries;
each needs its own ladder measured before it is worth authoring.

**7.1 — A different exactly-summable discrete latent.** V1/V5's lever is exact summability
of a Poisson count with a non-recallable jump law. The *rarity* of the jumps is **not** the
mechanism — measured, and the entry is 35.7x at λT=0.30 and 18.4x at λT=1.5. So vary the
latent, not its rate: a binomial regime count, a two-state Markov chain with an exactly
samplable occupation time, a Gamma subordinator with a non-closed-form value function.

**7.2 — A continuous latent to stratify. BUILT 2026-12-25 as `L1`, and it corrected this
entry's own premise.** See [`win-candidates-6/BUILD.md`](win-candidates-6/BUILD.md). The
question as posed here — does the margin survive when the only latent is continuous? — had
the lever wrong. Two designs were measured and discarded first, and the reason is
structural: **stratifying a latent can only remove that latent's own share of the
variance**, so with `share = Var(E[payoff | latent]) / Var(payoff)` the error ratio is
capped at `1/sqrt(1 - share)` — **1.08x at a 13.5% share, 3.12x at 89.7%**, and both designs
hit their own cap exactly. Getting past 10x by stratification alone requires a 99% share,
which means shrinking the residual until the problem is a one-dimensional integral.

What actually lifts the cap is removing the residual **analytically**, not stratifying it.
That is what V1 does (the Gaussian integrated out in closed form given the jump sum) and,
read back, what C2 did — its winning plan took the time average from the *closed-form
conditional expectation given the stratified `B^H(T)`*. So the lever is **stratify a latent
whose residual is analytically removable**; continuity is incidental to the size of the
margin and governs only how the latent's law must be obtained. Corrected here rather than
left standing, because this was the shape of three of the six wins and the sentence above
described it wrongly.

`L1` is built on that property: GBM with a piecewise-constant volatility drawn i.i.d. per
quarter, graded on a terminal hinge. The terminal value depends on the path only through
the integrated variance, so conditioning is exact; the law of that variance is a four-fold
convolution with no closed form, so it has to be *built*. Measured ladder, 24 paired seeds:
direct average 0.81%, the manual's named conditional-MC reflex 13.54x, Latin-hypercube
stratification a further 2.22x, and building the law and stratifying it a further
**92.50x** — a lower bound, since that estimator is limited by its own grid. Its own known
hazard is recorded rather than designed away: the entry reduces to a deterministic
quadrature, and a solver taking that route is correct to 7.9e-16 and is **failed as a
`constant`** by the two-count gate, so a FAIL on this entry must be inspected before it is
counted.

**The Opus column has since run** ([`win-candidates-6/README.md`](win-candidates-6/README.md)):
6/6 PASS, $1.3005, one turn each. 6 of 6 wrote conditional Monte Carlo and stopped there —
paired **1.052x** against the `r1` rung, a tie at 10/16 seeds — and 0 of 6 built the law of
the integrated variance. Against the reference ceiling re-measured at the same 16 seeds,
**79.88x** of headroom is unclaimed at Opus's median of three and **19.55x** at its
best-of-three. For scale, V1 entered with 16.8x and returned 65.5x / 21.1x — but C1 entered
with 783x and returned 1.000x, so headroom orders nothing on its own; it is necessary in
this corpus and never sufficient. The `constant` hazard did not fire in
six draws; no unit is seed-invariant. Two things this adds to the checklist in §5.
First, **the rung immediately above the manual's named lever is reachable by a one-shot**:
the single unit that stratified reproduces the batch's own `r2-lhs` reference to 3.2e-16 at
every one of 16 seeds, so a margin resting on that rung is not a margin. Second, **the
knowledge arm again measured nothing** — the unit that stratified was in the *naked* arm, as
in batch 5.

**And the pipeline column has run** (2026-12-26): **841.892x** against Opus's median and
**205.993x** against its best of three, both 16/16 at p=0.00003, for $13.67. It is the
largest margin in the corpus by a factor of 6.7. The shipped plan did **not** take the route
the entry was designed around: instead of building `V`'s law and stratifying it, it kept
plain sampling of `V` and subtracted a **degree-6 polynomial control variate whose mean is
an exact rational** (`E[theta^m] = 3840/((m+2)(m+4)(m+6)(m+8)(m+10))` via
`fractions.Fraction`, expanded over the four i.i.d. quarters). Having no grid, it has no
grid bias, and it beats this document's own `r3` reference ceiling by **10.539x, 16/16**.
Three consequences for §5 and §6. **(a)** A pre-registered prediction can be right in its
number and wrong in its mechanism — §8 of `win-candidates-6/BUILD.md` forecast 25x–90x via
`r3` and got 841.9x via something else — so pre-registration earns its keep by being scored,
not by being correct. **(b)** The ladder you build bounds what you can *claim*, never what a
model can *do*: this is the fourth model-written estimator in two batches to pass an authored
reference. **(c)** The entry's `constant` hazard never fired on either side, so a hazard
worth recording is not thereby a hazard worth designing away.

**7.3 — Exponential tilting of a rare event.** Already probed:
[`win-candidates-5/PROPOSAL.md`](win-candidates-5/PROPOSAL.md) V2 measured **127x** at a
4-sd threshold and **406x** at 5 sd. That is above the ~128x a FAIL needs under condition 5,
making it the one proposed shape that could carry a *large* forced failure rather than an
error ratio. It needs its own truth engine. **But note the warning in §8.3**: Opus tilted a
Poisson intensity from 0.30 to 9.0 unprompted on U2, which was V2's entire reserved basis.
Tilting is no longer safely assumed to be out of reach.

**7.4 — Multi-layer, where no single lever is enough.** U2's lesson inverted. The one-shot
reached a three-layer estimator in one turn; an entry needing four or five independent
reductions — each worth little alone, multiplicative together — tests composition depth
rather than knowledge of any one technique. Speculative; nothing measured.

**7.5 — Mechanism B deliberately, on the pathwise route.** If you want another gate-crossing
result rather than another error ratio, H08 is the template: a functional route, exact
truth so the margins are small, and a scheme space where the obvious choices genuinely
straddle the pass line. Build it knowing it will not beat best-of-3 and that it needs a
three-rep seed-banded baseline to state at all.

**7.6 — A two-latent conditional. BUILT 2026-12-26 as `M1`; both columns run, a resolved
win at 10.102x that does not survive the strongest baseline.** See [`win-candidates-7/README.md`](win-candidates-7/README.md). Every win in
§1 conditions on a **one-dimensional** scalar, so the question is whether the lever survives
when the value function depends on two latents separately. `M1` is `L1` with the payoff
damped by `exp(-A/a0)`, where `A` is the integrated variance over the first half of the path
and `B` over the second: the conditional is `exp(-A/a0) BS(A+B)`, which depends on `A` and
`B` separately rather than only on `A+B`.

The axis is real and large. Paired at the 16 shared seeds, the lever's **1-D form is 1.55x
and statistically unresolvable (11/16, p = 0.21)**, its **2-D form 41.77x beyond that
(16/16, p = 0.00003)**, and a 2-D control variate 405.99x. Note what that first row means
for authoring: a 1.55x effect sits *below* the seed spread, and at the contract seed the 1-D
estimator grades **worse** than doing nothing — so this family cannot be designed or
reported on a single seed at all.

The caution is in the baseline. 6/6 PASS, $1.4983, one turn each. Five of six draws stopped
at a one-dimensional treatment, and three of those reproduced the authored `r1-conditional`
reference **to 1.9e-16 at every one of 16 seeds** — three independently written files, three
different hashes, one computation. But **one of six integrated the second latent out with a
12x12 Gauss-Legendre tensor** and landed 13.7x past `r1`, leaving only **3.49x** to the 2-D
stratified reference against that arm's best-of-three. Two consequences. First, a technique
being absent from the manual predicts nothing about whether the model reaches for it:
`grep -ic` over `references/sde_manual.md` returns 0 for `stratif`, `latin`, `hypercube`,
`quadrature` and `rao-black`. Second, **this is the first entry in the corpus where the
manual arm is the stronger baseline** — 3.6x better at the median — which inverts batch 6
and means the naked-arm convention the cross-batch table uses understates this row.

**The pipeline column has since run** (2026-12-26, $7.5101, 37.3 min): **VERIFIED_PASS**,
shipping `1-exact-two-latent-conditional`, which integrates `theta_3, theta_4` out with a
32-node Gauss-Legendre tensor, builds a Chebyshev interpolant of `G(a) = E_B[C(a+B)]`, and
samples only `(theta_1, theta_2)`. Against the naked arm that is **10.102x / 10.101x, both
16/16 at p = 0.00003** — a resolved win on both axes, so **the estimator class does extend
past a one-dimensional conditional** and §7.2's five wins are not one trick confined to a
scalar latent.

Three things an author should take from the *shape* of that win rather than its sign.

**(a) It does not survive the strongest baseline.** Against the manual arm's best-of-three
the pipeline is **0.545x, 6/16, p = 0.45**. The one-shot draw that took the 2-D lever sits
at a median of 4.126e-04 against the shipped plan's 5.829e-04 — it implemented the same
reduction more efficiently, applying the quadrature directly per path where the pipeline
interposed an interpolant. The pipeline's advantage here is **reliability, not ceiling**: its
pool contained a 2-D plan and the ranker shipped it, where 5 of 6 one-shot draws never
reached one; it did not reach further than the draw that did.

**(b) The authored ladder held, for the first time in three batches.** The shipped plan is
4.8x short of `r4` and 48x short of `r5`. On U2 Opus beat an authored reference by 13x and
on L1 the pipeline beat one by 10.5x; here both sides stopped below the ceiling. §8.2's
"the ladder bounds what you can claim, never what a model can do" still holds as a warning,
but it is not a law — and it took a two-dimensional construction to make the ladder bind.

**(c) The formulator independently reproduced the frozen truth to 13 digits** — a 4-D tensor
Gauss-Legendre rule, 16/24/32/48 nodes agreeing to 2e-16, cross-checked against a 32M-path
exact-in-law MC at z = +0.47 — while fenced from the answer key by a 14,325-entry deny list
blocking `Read` and `cat`/`grep` on both `benchmark/**` and `docs/**`, with the value in
neither side's prompt. That is a structural advantage of *having a formulator step*, not
privileged information: nothing stopped a one-shot from computing the same reference, and
none did.

So the family satisfies §5, the lever is large, and the margin is real but an order of
magnitude below L1's. **What now bounds a margin on this axis is the baseline's reach, not
the lever's size** — which is the question §7.7 would have to answer.

**7.7 — Two-dimensional AND out of one-shot reach. BUILT as N1
([`win-candidates-8`](win-candidates-8/BUILD.md), 2026-12-26); baseline column run
2026-12-26, pipeline column unrun.** What follows is the question as it stood; §7.8
records what was built against it, §7.9 what the baseline column measured. M1 establishes that the lever survives a two-latent
conditional and that a one-shot takes it about 1 draw in 6. The binding constraint on a
margin is therefore no longer the size of the lever but **how often the baseline finds it**,
and the two are not the same quantity. Three directions, none probed:

* **More latents, not harder ones.** M1 needs two reductions; L1 one. If the one-shot's hit
  rate falls geometrically in the number of independent reductions required, a three- or
  four-latent construction is the cheapest escalation — this is §7.4's composition-depth
  idea, now with one data point (1 of 6 at depth 2) instead of none.
* **A reduction that is not quadrature-shaped. N1 claimed this and §7.9 withdrew the
  claim; §7.10 is the entry built against it.** Both sides reached M1's second dimension by
  Gauss-Legendre over a smooth one-dimensional density, which is close to a reflex. A latent
  whose conditional expectation has no low-dimensional quadrature — a discrete latent with a
  large support, or one whose density is not smooth — would make the same reduction cost
  real work.
* **Measure the baseline's hit rate before authoring, not after.** M1's §8.2 predicted
  "fewer than 1 in 6" and got exactly 1 in 6, which decided the batch's outcome. The
  one-shot screen is ~$1.50 and the pipeline column ~$8–14, so on this axis the screen is
  not a formality: it is the cheap measurement of the only quantity that now bounds the
  result, and it should gate the spend.

**7.8 — What was built against §7.7, and what the authoring measurements say.** N1,
`sde_jump_damped_call`: M1's process with V1's shifted-Beta compound-Poisson jump
multiplied in, at V1's own jump parameters, so that **three** reductions are required
where M1 needed two. R1 conditions on the terminal Gaussian; R2 enumerates the Poisson
jump count and convolves the jump sum's law, which has no closed form; R3 splits `A`
from `B` as M1 does. The first two bullets of §7.7 are taken literally — more
reductions, and a second lever that is not quadrature-shaped. The third is **not**
taken and cannot be: the baseline's hit rate is what the screen measures. What stands
in for it is that both levers already have recorded hit rates (V1's jump layer 0 of 6,
M1's second dimension 1 of 6), which is a prediction and is registered as one.

Three things the authoring measurement establishes, all at $0 over 16 paired seeds.

**(a) A reduction can be worth nothing until the one before it is taken.** M1's lever,
applied here before the jump layer is removed, earns **0.55x on 6 of 16 seeds,
p = 0.455** — a coin flip, which the sign test calls as one. The same lever applied
*after* R2 earns **9.65x on 16 of 16, p = 0.00003**. This is new to the corpus: every
earlier ladder's rungs each helped on their own, and M1's 1-D/2-D gap was a difference
of *degree*. The null reproduces at `K = 2.5` (0.71x, 6/16), so it is not a strike
artifact. If the composition hypothesis is right, this is the mechanism by which depth
lowers a hit rate: a solver that finds one reduction collects nothing, so partial
credit does not exist.

**(b) The manual's one named lever is now measurably close to useless.** Conditioning
on the terminal Gaussian earns 2.07x here against 9.09x on M1, because the latents
carry essentially all the variance. §6's finding that the manual names `conditional`
and `control variate` and nothing else therefore bites harder on this entry than on any
previous one.

**(c) An author should expect to need a vectorised normal CDF.** `scipy` is not
importable in the solver sandbox, numpy has no `erf`, and R2 needs ~1e7 Black-Scholes
evaluations to build its jump-layer table — which `math.erf` through `np.frompyfunc`,
the route wc7's reference solvers used, cannot deliver inside the budget. This is a
real part of the entry's difficulty and was not a factor in any earlier batch. Whether
it is a *fair* part is a question the screen will answer: if solvers fail here on
special-function throughput rather than on estimator design, the entry is measuring the
wrong thing and should be reported that way.

> **Answered by the baseline column, and the fairness worry was unfounded.** Of six
> draws, four used `math.erf`/`erfc` through `np.frompyfunc` and two wrote a vectorised
> rational approximation (Abramowitz–Stegun 7.1.26 and Numerical Recipes `erfcc`). All
> six passed. The throughput wall is only reached by a solver that builds the *full* R2
> convolution table, and no one-shot draw went that far — so on this entry the CDF
> question never became the binding constraint. An author should still expect it;
> it did not decide anything here.

**7.9 — What N1 measured, both columns** (baseline $1.4606, 6/6 PASS, 3.6 minutes, one
turn each; pipeline $10.4699, UNDERCLAIM — kernel 9, harness 10 — 34.1 minutes; full
record in [`win-candidates-8/README.md`](win-candidates-8/README.md)).

**The composition prediction held exactly, and it is the first §7.7 bullet confirmed
rather than argued.** Predicted at most 1 of 6 draws reaching R2 and none reaching R2
and R3 together; measured **1 of 6 and 0 of 6**. Five of six stopped at R1 — plain
conditional MC, the one lever the manual names. The sixth summed the Poisson count out
with its weights. **Nothing reached depth 3.** Across the three entries, each over six draws, the
recorded hit rates line up: the **first rung past conditional MC** was reached 1 of 6
on L1 (stratifying the latents), 1 of 6 on M1 (the second dimension) and 1 of 6 on N1
(the jump count). The **deepest rung** was reached **0 of 6 on all three** — L1's law
of the integrated variance, M1's two-dimensional treatment beyond quadrature, N1's R3
given R2. One step past the manual's lever is a one-in-six event and two steps past it
has never happened in eighteen draws.

**The strongest baseline stops exactly at the rung before the lever.** `manual`
best-of-three sits at 0.00557x of gate, statistically **at** the full-jump-layer
reference (1.09x, 9/16, p = 0.804), leaving **10.62x** to the depth-3 reference (14/16,
p = 0.004) and **321.54x** to the full stack (16/16, p = 0.00003). That is the number
§7.7's third bullet exists to produce, and it is 3x M1's 3.49x — the figure against
which M1's win died at 0.545x.

**The pipeline took it, and the depth hypothesis is confirmed on the margin and not
only on the hit rate.** The shipped plan composed all three reductions and then the
grid — W out by the Black formula, the Poisson count summed, the jump marks convolved,
one latent pair integrated by quadrature and the other sampled by jittered 2-D
stratification in 16 replicates — landing at **0.000059x of gate**. It is a resolved win
against **all four** baseline reductions, every one 16/16 at p = 0.00003: 870.861x and
280.848x against the naked arm's median and best-of-three, 425.057x and **90.672x**
against the manual arm's. On the cross-batch naked convention that is the largest margin
in the programme on both axes. **M1's margin died at 0.545x against the manual
best-of-three and N1's survives at 90.672x**, so §8.8's pre-registered negative is not
this batch's outcome.

Three further things worth carrying.

*The authored ladder held, for only the second time.* `r5-grid2d-depth3` is still 3.55x
better than the shipped plan (13/16, p = 0.021). On L1 the pipeline beat the reference
ceiling by 10.5x and on U2 Opus beat it by 13x, so a reference ceiling is normally
beatable; here it was not.

*Two independent routes reached depth 3, and the ranker needed neither.* The shipped
plan split `A` from `B`; plan 2 instead removed R3's residual with a **regression control
variate** in the θ-polynomial damping terms — L1's winning lever transplanted — and lands
statistically *at* the depth-3 reference (0.803x, 7/16, p = 0.804). The ranker shipped
the pool best, so regret is nil, but the deeper point is that 2 of 3 plans reached depth
3 by different means. **What wins is instantiating several programs, not choosing among
them** — the same reading H08 and D04 support, where the ranker shipped a worse plan and
the entry still won.

*The `constant` hazard still has not fired* on any of the three batches that carry it.
The shipped plan's two-count delta is 8.4e-07 against a 1.03e-02 band; the jittered
replicates are what keep a construction that is otherwise deterministic in the latents
reading as a sampler. An author should build the jitter in deliberately rather than hope
for it.



**Two corrections to §7.8 that an author must not inherit.**

*(a) R2's binding half is the discrete enumeration, not the convolution.* §7.8 calls
R2 "a second lever that is not quadrature-shaped", resting on the jump sum having no
closed-form law. The one draw that reached R2 took only its **count** half — summing
the Poisson weight analytically while still *sampling* the shifted-Beta jump sizes —
and is **indistinguishable from the full R2 reference** (1.24x, 10/16, p = 0.455). The
convolution, the part V1 established cannot be recalled, is worth nothing here once the
count is summed out. **Design a non-recallable reduction for the step that carries the
variance, not for the step that is merely unfamiliar.**

*(b) Composition recurs inside a reduction, and a two-level ladder can hide it.* A rung
written after the screen (`r2a-countonly`) splits R2 in half: the count alone is 2.91x
(12/16, **p = 0.077**), the convolution on top is 1.96x (12/16, **p = 0.077**), and only
R2 whole clears at 5.70x (13/16, p = 0.021). Each half is unresolved at 16 seeds and
only their composition is significant — the same structure as the designed R2/R3
finding, one level down and not designed. The lesson for authoring is procedural:
**a ladder whose rungs are the reductions you intended can miss the reduction a solver
actually performs**, and the fix costs $0 — write the missing rung after the screen and
re-run the ladder.

**7.10 — The atomic lattice. BUILT 2026-12-27 as `O1`
([`win-candidates-9`](win-candidates-9/BUILD.md)); both columns unrun.** The only §7.7
bullet still open, and the one N1 claimed and §7.9 took back. `O1` is L1's quarterly
volatility with its regime component replaced by a **64-atom lattice** —
`u_j = 0.0100 + 0.0055 j` with integer weights `2 + (j*j mod 23)` — plus a small smooth
perturbation, graded on a call **triggered by a threshold on the integrated variance**.
The atoms are arithmetic, so the four-quarter sum depends on the configuration only
through the integer index sum and its law is the four-fold discrete convolution of the
weights: **253 atoms, exactly rational**, where the configuration tensor has
`64^4 = 16,777,216`. No quadrature rule applies to an atomic measure, and the weights are
non-smooth in the index on purpose, which closes the one escape — approximating the atomic
measure by a continuous density and recovering L1's machinery.

**Three designs were measured and discarded at $0 first, and the second of them is the
finding worth carrying.** (i) With the payoff smooth in `V`, collapsing the lattice is
capped at **1.20x–1.48x**, and the measured value equals `1/sqrt(1 - share)` to two
decimals at every strike — §7.2's cap again, because **collapsing an atomic latent exactly
IS perfect stratification of it**, so it removes that latent's share and nothing else. (ii)
Worse: a degree-6 polynomial control variate in `V` then earns **7,019x–10,041x** against
the collapse's 5.97x, because `E[V^m]` needs only `E[u^m]`, a 64-term sum over the atoms.
**Moments of sums factor through the components; laws of sums do not** — so *no* reduction
whose content is "build the law of the sum" can be load-bearing while the integrand is
smooth in that sum. That is a general obstruction and it reads back on L1, whose winning
plan was exactly such a control variate and beat the entry's own grid-built reference by
10.5x. (iii) Moving the trigger onto a *discrete functional of the configuration* does not
fix it either: stratify on a regime count, which is Binomial with an exactly computable
`q`, then run a per-stratum control variate with **sub-population** moments —
**126,688x–244,299x**. Conditional moments of sums factor too.

What survives is a **threshold on the scalar itself**: a step in `V` cannot be fitted by a
polynomial in `V` at any degree — measured, the bypass saturates at **2.67x, 3.22x, 3.33x**
at degrees 6, 12 and 20 — and `P(V >= v*)` is not a moment, so no moment-based method
reaches it. Reproducible in [`win-candidates-9/probes/discarded.py`](win-candidates-9/probes/discarded.py).

**The mechanism of the composition is new to the corpus.** Harness-graded at the 16 shared
seeds (`ref_seed_study.json`, the authoritative measurement): the manual's conditional-MC
lever is worth 1.77x (11/16, **p = 0.210 — unresolved**); the control variate **alone**
4.53x (14/16, p = 0.004); the lattice collapse alone 14.02x (16/16); the control variate
**given** the collapse 11.92x (15/16); and the two together **167.13x (16/16)**, or
**195.64x** with stratification in place of the control variate. Collapsing the lattice
does not merely remove variance — it replaces **one sharp indicator in `V` by a sum of 253
small steps**, which is nearly smooth in the continuous latent. So the collapse
**regularises the integrand**, and that is why the same control variate is worth 4.53x
before it and 11.92x after.

The amplification is real at **2.6x**, but it is not the 5.0x the standalone probe implied,
and the probe's framing — that the control variate is worth *nothing* alone — is
**withdrawn**: 2.56x at p = 0.064 over 24 of the probe's own seeds was an unresolved
reading of a real effect, not a null. The probe also had the conditional-MC lever resolved
at 3.00x where the harness cannot resolve it at all. Both reversals go in the record
because the probe was a standalone reimplementation at its own seeds and the harness is
what grades the columns. **A ladder that is not measured through the grading path is not
the entry's ladder**, and this is the second batch in a row where that gap moved a
published number (N1's §7.9 differed 3–4% on two rungs; O1's reverses two verdicts).

**The `constant` hazard is carried for a fourth batch and is, for the first time,
dominated rather than merely unpopular.** Collapsing the lattice and then integrating the
four continuous latents by Gauss-Legendre is deterministic and fails as a `constant` —
confirmed through the real harness before either column ran, seed-invariant at 2.756e-05
across all 24 seeds. But the threshold makes the integrand kinked at locations the solver
cannot know, so that route is also **4.2x–5.8x less accurate** than the sampled estimators
it would replace. A solver has no accuracy reason to take it, and in six one-shot draws
none took it: the hazard has now been carried by four entries and fired on none of
twenty-four draws and nine plans.

Two things an author should take from the build itself. **The truth is the cleanest in the
corpus and it is cheap**: the lattice weights are exact rationals and the density of the
continuous sum is an **exact piecewise polynomial of degree 39** in `fractions.Fraction` —
the per-quarter density is itself a polynomial, so its four-fold convolution is *written
down*, not approximated — leaving only the outer integral to quadrature, split at the
knots and at the cut so every piece is analytic. Route A is stable to **4.7e-16** over node
counts 32–96, an FFT-grid route reproduces it to **8.5e-11** after Richardson at a
confirmed second order, and a 4M-path exact-in-law sample lands at **z = −0.053**. And
**the single-seed trap fired on me during the build**: at seed 1000 the conditional
estimator drew 6.429e-05 against its harness-graded median of 9.617e-04, a 15.0x misread,
on which the lattice collapse looked worth 2.9x where the shared seeds put it at 14.02x.
§5 condition 7 is not a formality; I had to re-measure to catch it.

### 7.10.1 — the Opus column, and what it falsified

**The entry's central premise did not survive its own baseline.** `oneshot.py` at
`--manuals both --reps 3` returned **6/6 PASS for $1.4808 in one turn each**, and **2 of 6
draws collapsed the lattice**, one of them adding a control variate on top. Prediction 1
had said at most 1 of 6 would collapse it and 0 of 6 would do both, naming "2 or more" as
its falsifier; prediction 8 had named the same outcome as the publishable negative. Both
fired.

`c0-manual/rep2` reconstructs the authored top rung unaided: it convolves the 64-element
weight vector four times into the 253-atom law, prices the `X` leg off a 65,537-entry
Black-call table built with scalar `math.erf` and interpolated — a **third distinct answer**
to the sandbox's missing vectorised erf, alongside another draw's rational `erfc` and my
own Hart form — and regresses out a **cubic in theta-sum with exact raw moments it derived
itself** (`256/693`, `1/6`, `256/3003`, all correct), with a 6-sigma fallback guard on the
regression that no rung of mine has. Paired at the shared seeds it sits **statistically at
`r4-collapse-cv` (0.88x, 10/16, p = 0.45) and at `r5-collapse-strat` (1.03x, 11/16,
p = 0.21)**.

**So the barrier §7.7 attributes to unfamiliarity is not there.** A 64-atom lattice with
deliberately non-smooth integer weights, admitting no quadrature rule whatever, was *more*
reachable in one shot than M1's Gauss–Legendre quadrature, which one draw of six found.
Structural novelty is not what keeps a lever out of one-shot reach, and §7.7's second
bullet is not answerable by making a reduction non-quadrature-shaped. Four batches have now
tried to locate the barrier in the *shape* of the reduction (rarity, continuity, dimension,
atomicity) and the only property that has held is **composition depth** — N1, where the
margin required three reductions in a forced order and survived even the manual
best-of-three at 90.7x.

**Headroom, and why the arms are not interchangeable.** Against the naked arm O1 leaves
**195.64x** to the top rung, 16/16; against `manual-best3` it leaves **1.03x**. This is the
first entry in the corpus whose one-shot column reaches the author's ceiling. M1 at least
left 3.49x there and still died at 0.545x; a win here needs the pipeline to beat my own top
rung, as L1 did once by 10.5x. Reporting the naked number alone would be the convenient
reading and it would be wrong.

### 7.10.2 — the pipeline column, and the ceiling that held

**VERIFIED_PASS, pipeline 10, harness-verified 10, $8.8440, 83.8 minutes.** Paired at the 16
shared seeds: **142.314x against `naked-med3`, 142.241x against `naked-best3` and 18.964x
against `manual-med3`, every one 16/16 at p = 0.00003 — and 0.750x (6/16, p = 0.455) against
`manual-best3`.** Three resolved wins and one tie, with the tie on the cell that matters. It
is the pre-registered outcome: §10 of `BUILD.md` named "a collapse to ~1x against
`manual-best3`" as the likely result before the column ran.

**The shipped plan reached the ceiling with more levers than either of my top rungs and
gained nothing by it.** `1-conditional-lattice-collapse-cv` composes all three: the 253-atom
integer convolution, a **degree-4 control variate in theta-sum with exact centred means**
(four binomial self-convolutions from `E[theta^n] = 120 / prod(n/2 + i)`), *and*
**Latin-hypercube stratification of theta in 16 blocks** — `r4-collapse-cv` has the first
two, `r5-collapse-strat` the first and third, and no rung of mine has all three. The centred
design matrix is a better conditioning choice than my raw-moment rung. Paired, it still sits
statistically *at* `r4` (1.174x, 10/16, p = 0.455) and *at* `r5` (1.375x, 9/16, p = 0.804),
and **at the best single one-shot draw** (0.750x, 6/16, p = 0.455; medians 1.137e-04 against
1.022e-04).

Two different programs written by two different processes landed in the same place, and a
third lever on top of them moved nothing. **Past the composition, this entry has no room in
it** — which is a property of the construction, not of either solver, and the honest reading
of a tie that was pre-registered as the likely result.

**The margin rests on one plan of three, as C2's did.** `2-milstein-cv` and
`3-euler-maruyama` sit at 1.620x and 1.051x of `r0-naive`, i.e. *below* `r1-conditional`, and
**both certified at 10**. Correctly: O1's moments are closed form and are a pure control, so
the moment axis cannot see the hinge at all. That is the sharpest instance in the corpus of
certification being orthogonal to the graded margin, and a contrast with N1, where 2 of 3
plans reached depth 3 by independent routes. Ranker regret is nil — the ranker shipped the
pool best — but a pool in which two plans are blind to the graded axis is a thinner result
than a 16/16 headline suggests.

**What not to build**, from §4: pathwise strong-error entries on exactly-samplable
processes (guaranteed 1.00x); step-size discriminators on the moments route (deleted by
substepping); derivation traps (answered 24/24); anything whose answer has a published
closed form; anything where the simplest scheme is exact in law.

---

## 8. Corrections an author must not inherit

Five claims in the existing record are wrong or overstated. They are corrected here and in
place where the record allows it.

**8.1 — "All four wins are estimator-variance entries on an exactly-samplable law"**
([`win-candidates-all/README.md`](win-candidates-all/README.md), "What the table says") is
**wrong about D04**. D04's own description states there is *no closed form for the
transition density*; its `ground_truth_kind: exact` refers to the truth being computed
exactly by the harness (backward Kolmogorov, 5.2e-07), not to the law being samplable. Its
margin is discretisation spread, Mechanism B. The corrected regularity is the one in §2:
**four of the six wins are estimator wins and those four are exactly the four that beat
best-of-3** (C2, V1, V5, L1; H08 and D04 are Mechanism B and neither clears it). Do not
conflate *exact ground truth* with *exactly samplable law* — the first
is a property of the harness, the second of the solver's options, and only the second
closes the bias axis.

**8.2 — V5's pre-registered role as a negative control failed.** It was authored to show
~1x, with the stated falsification that a margin comparable to V1's would mean the margin
is the draw lottery. It returned 32.7x against V1's 65.5x. It does not sink the batch,
because `BUILD.md` §3a had already retired the rarity hypothesis *before* any spend — the
ladder gives V5 18.4x against V1's 35.7x, so V5 shares the lever in full and was never a
valid control for the actual mechanism. The lottery hypothesis is excluded instead by
best-of-3, which V5 clears at 8.260x, 16/16. **A control has to be a control for the
mechanism you ended up with, not the one you proposed.**

**8.3 — A reference estimator you build as the ceiling is not a ceiling.** U2's gate was set
3.7x inside what `r3'` — the best estimator I could write — achieves, on the argument that a
gate below the i.i.d. floor is legitimate when a better estimator exists. Opus then reached
**0.0767%, 13x past `r3'`**, in one turn, naked, at the screen's average of about
$0.22 a unit. V1's pipeline plan also beat
`r3'`. Assume any reference ceiling is beatable by roughly an order of magnitude and do not
set a gate that depends on it.

**8.4 — A single-seed verdict is not evidence.** Stated in condition 7 and repeated here
because it has now reversed a conclusion in three separate batches: wc4 reversed three of
four verdicts, wc5's single graded seed misread a unit by 29.8x, and this programme's
earlier "H10 win was one draw" and "W10 103x win" both evaporated the same way.

**8.5 — A ladder measured outside the grading path is not the entry's ladder.** Every
authored batch here first measures its reduction ladder with a standalone probe, because a
probe is quick and costs nothing. Two batches running, that probe has disagreed with the
harness-graded ladder at the shared seeds, and the gap is widening: on N1 it reproduced
five of seven rungs to every printed digit and differed 3–4% on two, which changed no
verdict; on O1 it **reversed two verdicts in opposite directions** — the conditional-MC
lever went from a resolved 3.00x to an unresolved 1.77x (p = 0.210), and the control
variate alone went from an unresolved 2.56x to a resolved 4.53x (p = 0.004), which cost O1
its "the named lever is worth nothing alone" framing. Use the probe to *design*; publish
only `ref_seed_study.py`-style numbers, graded through `runner.run_solver` and
`verify._functional_errs` at `verify.seed_study_seeds()`. The two are different statistics
on different samples and only one of them is what the columns are scored by.

---

## 9. The limits of all of this

**n = 9.** The win-candidates table carries an Opus comparison on **22 entries** (23 rows,
C2 twice) and eight of them win; the notable-hardened suite contributes **8 usable
head-to-heads** of which H08 is the only win. Against those same arms
sit six entries that lose a resolved comparison — W10 at 0.118x and G02 at 0.318x lose to
the *median*, not just the oracle, and C1, W15, G01 and G03 lose to best-of-3. On the
best-of-3 axis the corpus tally is **7 entries won against 6 lost** (8 winning rows, C2
counted twice), the rest unresolved — and **two of the seven, M1 and O1, do not survive the
manual arm's best-of-three** (0.545x and 0.750x), which the table's naked convention does not
show.
Nothing here supports a general accuracy claim; `paper-results-review.md` §5 says so and
this document agrees.

**The six estimator wins may still be close to one idea, but much less so than when this
was written.** C2, V1 and V5 are all "stratify or enumerate an exactly-samplable latent whose
value function has no closed form," which risked the regularity in §2 being measured three
times and discovered once. L1 (§7.2, run 2026-12-26) widens it: the latent is continuous and
the winning plan does **not** stratify it at all — it subtracts an exact-rational polynomial
control variate in the conditioning scalar, a lever absent from the other three and from the
ladder the entry was designed around. So the class is "condition on a scalar whose value
function is closed form, then kill the residual variance in that one scalar by any exact
means", with stratification only one such means. M1 (§7.6, run the same day) widens it once more:
its conditional is **two-dimensional**, so the class is no longer confined to a scalar
latent at all. N1 (§7.9) widens it a third time, along a different axis: its margin comes
from **composing three reductions in a forced order**, and the shipped plan reaches it by
a route the entry was not designed around — deterministic quadrature on one latent pair
and jittered 2-D stratification on the other. The class is now "condition on whatever has
a closed form, then remove the residual variance by any exact means, composing as many
such steps as the construction allows". O1 (§7.10) adds no new lever to the class and is
instead its first measured **saturation point**: three exact means composed — collapse,
control variate and stratification — land statistically where two do, so the class has an
end, and this construction reaches it.

**The two-latent question is answered, and the answer relocates the difficulty.** `M1`
(`win-candidates-7`, §7.6) is L1 with the payoff damped by a second functional of the same
volatility path, so the conditional depends on the two half-path variances separately rather
than only on their sum. Its ladder, paired at the 16 shared seeds, measures the lever's
**1-D form at 1.55x and statistically unresolvable (11/16, p = 0.21)** against a **2-D form
41.77x beyond it (16/16, p = 0.00003)**, and the pipeline column is a **resolved win at
10.102x / 10.101x, both 16/16, p = 0.00003**. So the class extends past a one-dimensional
conditional.

What it cost to learn that is the more useful part. The baseline reached further on M1 than
on any previous estimator entry: five of six draws stopped at a one-dimensional treatment —
three of them reproducing the authored `r1-conditional` reference to 1.9e-16 at every seed —
but **one of six integrated the second latent out with a 12x12 Gauss-Legendre tensor**, a
technique absent from the manual, and that single draw is *better than the plan the pipeline
shipped* (4.126e-04 against 5.829e-04). Against the manual arm's best-of-three the pipeline
is **0.545x, 6/16, p = 0.45**. So M1 is the first win in the corpus whose margin does not
survive the strongest baseline reduction, and the binding constraint on this axis is now
**how often the baseline finds the lever, not how large the lever is** — a different
quantity, and the one §7.7 would have to attack.

**N1 settles that quantity, and composition depth does buy reach** (§7.9). Requiring
three composed reductions lowered the hit rate as the depth hypothesis predicted — 1 of
6 reached the second and **0 of 6 the third** — leaving the strongest baseline 10.62x
short of the depth-3 reference where M1's sat 3.49x short. The pipeline then took it:
**90.672x against the manual best-of-three, 16/16, p = 0.00003**, where M1's margin died
at 0.545x against the same reduction. So the estimator axis is not exhausted, and the
pre-registered publishable negative is not this batch's outcome.

Two things that keeps honest. The headroom-to-margin step was **not** predictable from
headroom alone — C1 carried 783x in and returned 1.000x — so N1 confirms depth works
here, not that measured headroom converts in general. And N1's central *claim*, that
R3 is worthless before R2, was never put at risk: across eighteen one-shot draws and
three pipeline plans, nothing took R3 without first removing the jump layer, so the
0.55x null rests entirely on my own reference solver. That is a limit of the test.

**A general obstruction, found while authoring O1 and not before** (§7.10). The class in
this document is "condition on whatever has a closed form, then remove the residual
variance by any exact means." Measured at $0: **a polynomial control variate needs only
the MOMENTS of the conditioning scalar, and moments of a sum factor through the
components, while the law of a sum does not.** So when the integrand is smooth in that
scalar, a control variate — a lever `references/sde_manual.md` *names* — reaches four
orders of magnitude while the hardest available reduction, building the law of the sum
exactly, is worth 6x. Three consequences. It explains L1's winner, which was exactly such
a control variate and beat the entry's own grid-built reference by 10.5x. It means any
future entry whose lever is "build the law" must break polynomial approximability of the
payoff in that scalar — O1 does it with a threshold, and the bypass then saturates at 3.3x
up to degree 20. And it is a caution about this corpus's levers generally: enumerating or
stratifying an exactly-samplable latent, the shape of C2, V1 and V5, may be reachable by a
named lever on any entry whose payoff is smooth, which none of those three columns tested.

**O1 falsifies the atomicity hypothesis, and narrows where the barrier can be** (§7.10.1,
column run 2026-12-27). The entry was built so that *no quadrature rule applies*: a
64-atom lattice with deliberately non-smooth integer weights, whose four-fold sum lives on
253 atoms. Prediction: at most 1 of 6 draws would collapse it, 0 of 6 would collapse it and
add a variance reduction. **2 of 6 collapsed it and 1 of 6 did both** — convolving the
weight vector four times unaided, pricing the diffusion leg off a 65,537-entry Black-call
table it built with scalar `math.erf`, and regressing out a cubic in the surviving latent
with exact raw moments it derived itself. Paired at the shared seeds that draw sits
**statistically at my own top rung** (0.88x against `r4-collapse-cv`, p = 0.45; 1.03x
against `r5-collapse-strat`, p = 0.21), leaving the strongest baseline reduction **1.03x**
of headroom where the naked arm leaves 195.64x.

So structural novelty is not the barrier. Four batches have now located the difficulty in
the *shape* of the reduction — rarity (wc5), continuity (L1), dimension (M1), atomicity
(O1) — and three of the four were reachable in one shot. The only property that has
survived is **composition depth** (N1), where the margin needed three reductions in a
forced order and cleared even the manual best-of-three at 90.7x. An author choosing the
next entry should read that as: do not ask what is *unfamiliar*, ask how many exact steps
must be chained before the margin appears.

O1's pipeline column (§7.10.2) closes the batch consistently with that: **142.314x against
the naked arm, 16/16, but 0.750x (6/16, p = 0.455) against `manual-best3`** — the
pre-registered tie. The shipped plan composed *three* exact means where my top rungs each
composed two, and landed statistically at both of them and at the best one-shot draw. So the
ceiling was not merely reached twice by coincidence; it is where this construction ends.

O1 also costs the corpus a claim it was built to make. Its own §7.10 argued the manual's
named lever (control variates) is worth *nothing* without the collapse; harness-graded at
the shared seeds it is worth a **resolved 4.53x**, and the amplification from the collapse
is 2.6x rather than 5.0x. See §8.5 — the retracted number came from a standalone probe,
not from the grading path.

**The baseline adapts.** `where-the-pipeline-wins.md` §8 measured that the one-shot
re-chooses its scheme when the problem statement moves, and the wc5 screen measured the
same thing on technique: Opus wrote plain conditional MC on V1/V5 and reached for
stratification and importance sampling only on U2. **Technique tracked entry difficulty,
not knowledge setting** — which is the confirmation that the manual carries no lever on
this axis, and the warning that difficulty calibrated against today's reflexes is not
stable. O1 is the sharpest instance yet: the two draws that went deepest were **both in the
manual arm**, and the manual names only the one lever (control variates) that O1's ladder
makes the weaker half of the pair.

---

## 10. Sources

- [`where-the-pipeline-wins.md`](where-the-pipeline-wins.md) — corpus-wide ledger, feature
  analysis F1–F4 and A1–A3, 2026-12-02
- [`win-candidates-all/README.md`](win-candidates-all/README.md) — all 21 authored entries,
  seed-resolved, with `paired_all.py`
- [`plan-harden-notable.md`](plan-harden-notable.md) §29–31, §40 — H08
- [`win-candidates-3/README.md`](win-candidates-3/README.md) + `c2-pipeline/` — C1 and C2,
  the floor measurements, `floors_vr.py` / `headroom_vr.py`
- [`win-candidates-4/README.md`](win-candidates-4/README.md) — D01–D04, the route control
- [`win-candidates-5/PROPOSAL.md`](win-candidates-5/PROPOSAL.md),
  [`BUILD.md`](win-candidates-5/BUILD.md), [`README.md`](win-candidates-5/README.md) —
  V1/V5/U2, the estimator ladder, the eight design probes
- [`paper-results-review.md`](paper-results-review.md) — what may and may not be claimed
- `references/sde_manual.md` — the baseline's knowledge arm; lever coverage re-verified
  2026-12-25
