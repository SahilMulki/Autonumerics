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

## 1. The twelve wins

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
| **O1** | `sde_lattice_vol_call` | functional | 0.0001 | 0.0120 | 0.0120 | **142.3x 16/16** | **142.2x 16/16** |
| **P1** | `sde_shock_cascade_call` | functional | 0.0025 | 0.0477 | 0.0191 | **19.56x 16/16** | **7.51x 15/16** |
| **Q1** | `sde_regime_corridor_call` | functional | 0.0000301 | 0.0217 | 0.0207 | **694.6x 16/16** | **469.8x 16/16** |
| **R1** | `sde_jump_series_probit` | functional | 0.00000061 | 0.1043 | 0.0287 | **227400x 16/16** | **59653x 16/16** |

Sources: H08 [`plan-harden-notable.md`](plan-harden-notable.md) §31 (12-seed bands, not the
16-seed paired form — its column predates that reduction); C2
[`win-candidates-3/README.md`](win-candidates-3/README.md) and `c2-pipeline/`; D04
[`win-candidates-4/README.md`](win-candidates-4/README.md); V1/V5
[`win-candidates-5/README.md`](win-candidates-5/README.md) with
`fnl_seed_study.json` + `fnl_seed_study_pipeline.json`; L1
[`win-candidates-6/README.md`](win-candidates-6/README.md) with its three seed studies; M1
[`win-candidates-7/README.md`](win-candidates-7/README.md) with its three seed studies and
`headroom.json`; N1 [`win-candidates-8/README.md`](win-candidates-8/README.md) with its
three seed studies and `headroom.json`; Q1
[`win-candidates-11/README.md`](win-candidates-11/README.md) and R1
[`win-candidates-12/README.md`](win-candidates-12/README.md), each with its two seed
studies and `headroom.json`.

> **Q1 and R1 were added to this table on 2026-12-28.** Q1's pipeline column ran earlier
> that day and the row was not transcribed at the time — the same transcription lapse §9
> records against O1 — so for one session this table said "the ten wins" while the census
> carried eleven. Both are here now and the heading reads twelve.

**M1's row is the naked arm, and that is a load-bearing caveat.** Every cell in this table
reduces over the naked arm. On M1 the *manual* arm is the stronger baseline, and against its
best-of-three the pipeline is **0.545x at 6/16, p = 0.45 — not a win**, because one one-shot
draw reached the same two-latent lever and implemented it better than the shipped plan. M1 is
the first win in the corpus whose margin does not survive the strongest reduction; read it
with §7.6. **N1's row is the naked arm for the same reason and does not share the
problem**: its manual arm is also the stronger baseline, by 2.7x, and the margin survives
there at **90.672x, 16/16, p = 0.00003**. **O1's and P1's rows are the naked arm too, and
both carry the caveat** — O1 ties the manual best-of-three at 0.750x (p = 0.455) and **P1
loses to it outright at 0.024x (0/16, p = 0.00003)**, the corpus's only *resolved* loss on
that axis. **Q1's and R1's rows are the naked arm because no manual arm exists for them
at all** — both one-shot columns were run on the naked arm only, at the user's instruction
— so their 469.8x and 59653x cannot be read as surviving the strongest reduction or
failing it. So three of these twelve wins do not survive the strongest reduction (M1, O1,
P1), four do (V1 50.5x, V5 28.9x, L1 621.7x, N1 90.7x), and two were never put to it
(Q1, R1). On P1 the loss is a **ranking**
result, not an estimator one: two of its three plans beat that same reduction, by 66.408x
and 4.844x, and the ranker shipped neither (§7.11.2).

**These ten are not one phenomenon.** They split cleanly in the last column, and the split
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
correctly. But G03 records a **185x ranking regret**, H07 a 5.76x loss that was 100%
ranking defect, and **P1 a 2753.151x regret (16/16, p = 0.00003) that turned a 66.408x win
against the hardest baseline into a 41.5x resolved loss** — the largest in the corpus by more
than an order of magnitude, and the first time a bad pick has been decisive on this axis
(§7.11.2). A well-designed entry survives a bad pick; it should not depend on a good one —
and P1 is the counter-example that shows the dependence is real, not hypothetical.

P1 also bounds point 2 above. The ranker can act on estimator variance blind, but only while
the index can *resolve* it: accuracy saturates at `gate / 100`, so a loose functional gate
makes the one axis this argument rests on unreadable (§8.7).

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
L1 $13.67, M1 $7.51, N1 $10.47, O1 $8.84, P1 $9.19, Q1 $8.88, R1 $6.10 — **$100.93** for
twelve wins. The baseline
columns they are measured against cost $1.05 (nine naked Opus draws, wc4), $3.91 (eighteen
units, wc5), $1.30 (six units, wc6), $1.50 (six units, wc7), $1.46 (six units, wc8), $1.48
(six units, wc9), $2.05 (six units, wc10), $0.7380 (three units, wc11) and $0.7036 (three
units, wc12 — the cheapest in the programme; both of these only because the naked arm alone
was run).
The pipeline is **6–20x the cost per entry**, and a user who draws a one-shot three times
and keeps the best beats it outright on H08 and D04, ties it on M1 and O1, and **beats it
outright on P1** once the stronger of the two knowledge arms is used. On O1 that comparison
is the starkest in the corpus: **$8.84 against $0.34**, the cost of the single manual draw
that reached the same place, for a paired 0.750x (p = 0.455). P1 is the starkest the other
way: $9.19 bought a pool containing a plan that beats the same reduction by **66.408x**, and
a ranker that shipped a different one which loses to it by 41.5x — so on P1 the money was
spent and the margin was found and then discarded in selection (§7.11.2). L1 is the most expensive single entry
in the corpus, at 841.9x for $13.67 against $1.30 — so the cost
ratio is roughly constant and it is the *margin* that varies by **five** orders of magnitude.
**R1 is the cheapest win per unit of margin by a wide distance: $6.10 for 227400.205x,
against L1's $13.67 for 841.9x** — and it is the *second* cheapest pipeline column outright,
behind D04's $4.02.
(This sentence used to call L1's 841.9x the largest margin in the corpus; N1's 870.861x
superseded it on the median axis, Q1's 469.824x led the best-of-3 axis, and R1's
227400.205x / 59652.857x now leads both by two orders of magnitude. Corrected twice,
2026-12-28.)
Any claim built on these wins has to carry that number.

---

## 7. Constructions that satisfy §5

Ordered by how much of the checklist is already measured. These are families, not entries;
each needs its own ladder measured before it is worth authoring.

**7.1 — A different exactly-summable discrete latent. PARTLY BUILT 2026-12-28 as `Q1`:
this bullet's own "two-state Markov chain with an exactly samplable occupation time" is
§7.13, and what it measured is that the bullet named the right latent for the wrong
reason.** V1/V5's lever is exact summability
of a Poisson count with a non-recallable jump law. The *rarity* of the jumps is **not** the
mechanism — measured, and the entry is 35.7x at λT=0.30 and 18.4x at λT=1.5. So vary the
latent, not its rate: a binomial regime count, a two-state Markov chain with an exactly
samplable occupation time, a Gamma subordinator with a non-closed-form value function. Read
this against §7.12 before building it: the property that makes such an entry *bypassable* is
not the latent at all but the smoothness of the conditional, and the smooth end of that axis
turns out to be unbuildable rather than merely weak. Two further results from the same probe
bear directly on this bullet. The stated 35.7x and 18.4x are **not** the ceilings — a
per-stratum control variate is 18.5x and 21.3x beyond them — so the figures above understate
the axis by an order of magnitude. And smoothness is not fixed by the payoff: the *intensity*
moves `CV(g)` on the identical payoff from 8.19 to 2.77, which is most of the sweep's range,
so "vary the latent, not its rate" is wrong about this axis in particular — the rate is not
the mechanism of the *margin*, as measured, but it is a large part of the mechanism of
*bypassability*, and those are different questions.

And §7.13 adds a third correction to this bullet. The occupation-time variant it names is
*not* a discrete latent at all — `tau` is continuous on `(0, T)` with an **atom at the
endpoint**, so it sits between this bullet and §7.2 rather than inside either — and what
makes it hard is not summability but that its **moments are strictly easier than its law**:
every `E[tau^k]` is a 2x2 matrix exponential while the density is an atom plus a Bessel
series. On a one-sided threshold that gap is nearly fatal to the entry (a moment-only control
variate reaches within 2.94x of the author's deepest rung); it takes a **corridor** to open
it to 14.97x. An author taking this bullet should check that ordering first, before anything
is built: *whenever a latent's moments are reachable without its law, the payoff has to be
something a polynomial fits badly*, and a compactly supported bump is the cheapest such
thing.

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
**205.993x** against its best of three, both 16/16 at p=0.00003, for $13.67. It was the
largest margin in the corpus by a factor of 6.7 when it ran; N1's 870.861x has since passed it
on the median axis and Q1's 469.824x on the best-of-3 axis. The shipped plan did **not** take the route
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

**7.4 — Multi-layer, where no single lever is enough. BUILT 2026-12-27 as `P1`
([`win-candidates-10`](win-candidates-10/README.md)); both columns unrun.** U2's lesson
inverted. The one-shot reached a three-layer estimator in one turn; an entry needing four
or five independent reductions — each worth little alone, multiplicative together — tests
composition depth rather than knowledge of any one technique. `P1` is five **independent
mean-one multiplicative shocks** on a lognormal, each with a *different* exact technique
(a 24-atom integer lattice, a Poisson series, a three-uniform convolution, a normal
integral) plus a small uniform residual, graded on a call **triggered by a threshold on
the accumulated log-shock**. The ladder is measured and §7.11 states what it found; the
premise of this bullet is wrong, in the entry's favour.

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
  claim; §7.10 is the entry built against it; BOTH HALVES ARE NOW CLOSED.** Both sides
  reached M1's second dimension by Gauss-Legendre over a smooth one-dimensional density,
  which is close to a reflex. A latent whose conditional expectation has no low-dimensional
  quadrature — a discrete latent with a large support, or one whose density is not smooth —
  would make the same reduction cost real work.
  **The discrete-support half was built as O1 and falsified (§7.10.1): a 64-atom lattice
  admitting no quadrature rule whatever was *more* reachable in one shot than M1's
  Gauss-Legendre. The non-smooth half was measured at $0 on 2026-12-28 and refuted
  (§7.14): a kink, a jump on a diagonal and an integrable singularity each cost a plain
  product rule its spectral rate and leave it at an algebraic one, which still beats
  root-N — so the shortcut lands 2.6x–13.2x INSIDE the tightest gate a legitimate sampling
  solver could pass, and what it leaves is a reproducible bias smaller than the sampling
  noise a gate must already tolerate. Neither clause of this bullet survives; do not build
  against it.**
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
against the manual arm's. On the cross-batch naked convention that is still the largest margin
in the programme on the **median** axis; Q1 (§7.13.1) has since passed it on the best-of-3 axis
at 469.824x against N1's 280.848x — though Q1 has no manual arm, where N1's 90.672x survives. **M1's margin died at 0.545x against the manual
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
atomicity, and — since 2026-12-28, §7.14 — smoothness) and the only property that has held
is **composition depth** — N1, where the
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

### 7.11 — the multi-layer entry, and the cap on composition depth

`P1` ([`win-candidates-10`](win-candidates-10/README.md), authored 2026-12-27 at **$0**,
both columns unrun) is §7.4 built. Five independent mean-one multiplicative shocks on a
lognormal — a 24-atom integer lattice, a Poisson count, a three-uniform convolution, a
normal, and a small uniform residual — each with its own exact technique, graded on a call
triggered by a threshold on the accumulated log-shock `C`. Twelve reference rungs,
harness-graded at the 16 shared seeds by `ref_seed_study.py`.

**Not one of the four layers is resolved on its own, and all four together are 65.773x at
16/16, p = 0.00003.** The lattice alone 1.225x (9/16, p = 0.804); the Poisson alone 1.349x
(10/16, p = 0.455); the uniform shock alone **0.901x** (8/16, p = 1.000 — literally
nothing); the normal alone 1.384x (11/16, p = 0.210). Two layers 2.157x (unresolved), three
4.831x (p = 0.004), four 65.773x. This is the purest statement of composition depth the
corpus has.

**§7.4's premise is wrong, in the entry's favour: the layers are not multiplicative but
all-or-nothing.** The product of the individual gains is **2.06** against a composition of
**65.8** — **32x more than multiplicative**. The gain is not shared out along the ladder, it
is concentrated in *arriving at the residual floor*, which is why the final step alone is
worth **13.614x**. An author building on this bullet should stop expecting `r^n` and design
for an **unequal last layer**.

**A quantitative cap, the result most worth reusing — corrected after the column ran.**
With each layer carrying O(1) relative variance the naive error is
`sqrt(prod(1+v_k)/N) * CV_payoff` and the deepest **removal** estimator's is
`sqrt(w/N) * CV_payoff` for the residual's relative variance `w`, so
`removal gain = sqrt(prod(1+v_k)/w)`. That half is right and is now checked: it predicts
**64.23x** against the measured **65.773x**, 2.3% apart. **The ceiling first published here
was wrong, too tight by about 6x** — it read *"about 15x at a 12% gate and a million paths,
however many layers are used"*, which substituted `gate/3` for `gate/CV_payoff` (0.04
against the measured 0.150) and then lost another factor in the exponent. Corrected: a
correct naive solver must pass, so `sqrt(prod(1+v_k)) <= gate*sqrt(N)/CV_payoff` = 150.3
here, giving **~87x for a flat ladder** and **~1065x for P1's unequal one**. P1's 65.773x
sits comfortably inside its own ceiling, which is why `r8-four` was not the end of the
ladder. This is still the §7.4 analogue of §7.2's `1/sqrt(1-share)`, and it still says the
construction's shape rather than its depth sets the ceiling. Raising per-layer variance does
not escape it: at relative variance 3 instead of 2 the four-layer gain was **58.7x against
60.7x** while the naive arm's seed spread went from **8.9 to 35.7**.

**The ~87x is P1's number, not the corpus's — and the cap has a form in which that is
obvious.** `prod(1+v_k)` and `CV_payoff` both cancel out of it:

    ceiling(w) = slack / sqrt(w),     slack = gate / err_naive

for `w` the share of the naive estimator's variance the deepest estimator still samples. On
P1 the slack is **16.58x** and a flat ladder's `w` is `(1+v)/prod = 0.0372`, giving
`16.58/sqrt(0.0372) = 86.0x` — the same number with no factorisation anywhere. Instantiated
on V1 and V5 the ceiling is **4.70x and 5.24x**, because those entries sit 3.2–3.5x closer
to their own gates than P1 does to its: quoting 87x as a constant is wrong by **17–18x** on
the two entries it was first applied to ([`smooth-payoff-bypass`](smooth-payoff-bypass/README.md)
§12, which also reproduces every figure of this paragraph from its stated inputs to inside
2%).

**Depth is capped; a control variate with exact moments is not — and that is the batch's
real finding, though this paragraph first drew the line in the wrong place.** The cap bounds
whatever is still *sampled*, and each of P1's removals leaves the remaining layers sampled —
`w = 0.0199` is its still-sampled uniform. What escapes is not "a control variate" but
**anything integrated or projected exactly**, which includes enumerating a discrete latent:
on V1 and V5 the enumeration *alone* is **33.63x and 20.87x**, already **7.2x and 4.0x past
those entries' own ceilings**, with no control variate involved
([`smooth-payoff-bypass`](smooth-payoff-bypass/README.md) §12). A control variate whose
moments are known exactly has no share to leave, and neither does an exactly enumerated
count. Measured:
`r11-four-cv` sits **642.209x past `r8-four`** (16/16, p = 0.00003) and 70,772x past
`r1-conditional`, i.e. 66x past even the 1065x removal ceiling — with a seed spread of
**1.02**, where every genuine Monte Carlo rung on the ladder spans 3.5x to 412x. It is a
**quadrature floor, not a Monte Carlo error**: the control variate drives the sampling
error below the quadrature error in the conditional expectation, and the estimator becomes
effectively deterministic. It clears the two-count `constant` gate only because that
negligible residual is nonzero, so **the gate is the only thing separating a legal
estimator from the hazard route, and the legal one is 16x the more accurate of the two.**

**§7.10's obstruction applies here too, and the defence is weaker than first published.** A
control variate needs only `E[e^{mC}]`, which factors over independent shocks. Placing the
trigger where the conditional value is large (`C >= 1.20`, a jump of 3.27 hinges at the
barrier) costs 7% on the baseline's error and holds the **bypass** to **2.529x**. This
section first concluded that the threshold therefore means the mechanism *"cannot go
further"*; **that is withdrawn.** Composed with three removals the same control variate is
worth **106.650x** — a **42x amplification** of its bypass value, O1's regularisation
finding in much stronger form — and it is then the single largest lever in the entry,
larger than all four layers together. The threshold blunts a control variate in the bypass
position and nowhere else. The distinction was invisible on the ladder as published, because
`cv-poly` was its only control-variate rung.

**And the probe lied again, by about 2x on every single-layer gain.** The standalone grid
probe resolved **three** verdicts the harness withdraws (Poisson 2.55x → 1.349x, uniforms
2.52x → 0.901x, normal 1.66x → 1.384x) while *understating* the bypass (1.81x → 2.529x) and
the composition (57.70x → 65.773x). §8.4's rule — publish only harness-graded ladders —
fired a second time, and this time **before** publication rather than after.

**The hazard is more exposed on this entry than on any before it.** Integrating all five
shocks is deterministic in the path count, so the two-count `constant` gate fails it while
it is correct; and unlike O1 this entry does **not** penalise that route on accuracy. Across
L1, M1, N1, O1 and now P1 the hazard never fired in 30 one-shot draws and 12 plans, but it
has never been this attractive — and the post-screen rungs make it worse, not better, since
`r11-four-cv` is a *legal* estimator sitting 16x past the hazard with a seed spread of 1.02.
§7.13 later put the gate itself to the test rather than waiting for a column to trip it, and
it **does** fire — so what was exposed here was the entry's reliance on a gate nobody had
checked, not a hole in the gate.

### 7.11.1 — what the Opus column measured

**6/6 PASS, $2.0535** (the most expensive screen in the programme), one turn each, all three
`naked` draws stopping at plain conditional Monte Carlo. Three results worth carrying:

**A one-shot draw went past the author's deepest published rung, for the first time in the
corpus.** `c0-manual/rep3` removed three of the four layers and regressed out an exponential
control variate with `E[e^{theta s}]` supplied in closed form through the uniform mgf,
beating `r8-four` by **11.1x (15/16, p = 0.00052)**. O1's best draw reached the top rung and
sat *at* it; this one cleared it. The three rungs written afterwards place `rep3`
statistically at `r10-three-nrm-cv` (1.41x, p = 0.077), so the reconstruction is faithful —
but **the ladder as published understated the achievable ceiling by 642x**, and an author
who had stopped at the screen would have published a win against a reference nobody should
have treated as a ceiling.

**The single-seed trap at its worst in the corpus.** `c0-manual/rep1` graded **0.00185** at
the contract seed against a 16-seed median of **0.0309** — **17x apart**. Read off the
contract seed it looks like the deepest draw in the arm; the median puts it exactly where
its source says, at the rung for removing the normal alone. The stratification it applies to
the lattice bought nothing, as §7.2's cap predicts.

**Predictions 2, 3 and 7 are falsified; 1, 4, 5 and 6 hold.** No single layer was taken by
more than 2 of 6 draws and the idiosyncratic uniform was taken by **none** — so the hit-rate
prediction survived while the depth predictions did not. `manual-best3` leaves **0.09x**
against `r8-four` and **54.84x** against `r11-four-cv`: the strongest baseline has already
beaten the published ceiling, and what headroom remains exists only because the post-screen
rung does.

---

### 7.11.2 — what the pipeline column measured: the gate decides the ranker

**`VERIFIED_PASS`, score 10, $9.1947, three plans all certified at 10.** And the result is
not about estimators at all. Seed-resolved at the 16 shared seeds, the three plans span
**3,215x** on the graded hinge — 1.398e-06, 1.019e-05 and 2.451e-03 as fractions of the gate
— and the ranker shipped **the worst of them**. Paired regret **2753.151x, 16/16,
p = 0.00003**, against a previous corpus record of 185x (G03). The two plans it passed over
beat `manual-best3` by **66.408x** and **4.844x**; the one it shipped **loses** to it by
41.5x (0.024x, 0/16, p = 0.00003) — the corpus's first *resolved* loss on that axis, where
M1 (0.545x) and O1 (0.750x) were ties.

**The mechanism, measured rather than inferred.** `verifylib/ranking.py` scores the accuracy
component as `min(1, log10(gate / err) / FUNCTIONAL_DECADES)` with `FUNCTIONAL_DECADES = 2.0`.
It therefore **saturates at exactly `gate / 100`**, and that is a property of the *problem's
gate*, not of the plans. P1's gate is 0.12, so the saturation point is 1.200e-03; the worst
plan's hinge error was **1.189e-03**, inside it by a factor of **1.0089**. All three scored
exactly 1.000, 0.35 of the index ordered nothing, and the decision fell to a residual-slope
component differing at 0.298 vs 0.297. Running `accuracy()` on the archived `evaluation.json`
summaries returns `1.0` three times, so this is the ranker's actual arithmetic.

**So the author's gate chose the plan.** Holding the three plans fixed and moving only the
gate: at **0.12** accuracy orders nothing; at **0.10** the shipped plan reads 0.9624 and at
**0.08** — the gate L1, M1, N1 and O1 all used — it reads 0.9140, and in both cases plan 1
ranks first and the column is a 66x win against the hardest baseline instead of a 41x loss.
Nothing about the pipeline changed between those outcomes except a number I chose in §7 of
`BUILD.md` for an unrelated reason: to keep 3.9x of margin on the worst correct naive solver.

> **This is the lesson to carry out of batch 10.** *Gate looseness and ranker discrimination
> pull in opposite directions.* A gate loose enough to be safely passable by every correct
> naive solver can be loose enough that every good plan saturates the accuracy component,
> after which selection is a coin-flip on a tiebreaker. Both halves of that sentence are
> ordinary good practice on their own and they are in direct tension. An author setting a
> functional gate should now check `gate / 100` against the error the *best* plan is expected
> to reach, not only `gate` against the worst naive solver.

**It is specific to P1, and I verified that rather than assuming it.** Reconstructing the
same quantity for L1, N1 and O1 — all at gate 0.08 — at least one plan in each pool lies
outside the saturation point, so accuracy did discriminate (component spreads 0.644, 0.265,
0.417). P1 is the only one of the four hinge-graded entries where it went blind pool-wide.
My first reconstruction said N1 had saturated too; it normalised by each plan's own
noise-derived `achievable_decades` rather than the fixed two decades, and it was wrong.

**The conductor diagnosed this itself and refused to override it.** Its `REPORT.md` records
the indices as *"identical to three decimals"*, states that *"the accuracy component is
saturated… it cannot separate a hinge error of 5.2e-7 or 3.7e-7 from 1.19e-3. That gap is
about 3,000×, on the quantity the problem is scored on"*, concludes that *"the ranker shipped
the least accurate of three certified plans"*, and then ships it anyway: *"per protocol the
conductor does not re-rank by hand. Treat this as a ranker finding."* A pipeline that
correctly identifies its own selection failure and declines to hand-patch it is more useful
to this record than one that silently shipped the right plan — and it is the cleanest
available evidence that §3's "it can select without ground truth" claim is bounded by what
the index can see.

**P1 also falsified a pinned invariant in `verifylib`'s own test suite, with both of its
labels correct.** `test_the_milstein_cap_stays_off_every_live_spec` asserted that
`zero_diffusion_derivative` and `levy_area` *partition* on `noise_structure`, additive
against multiplicative. P1 declares `zero_diffusion_derivative` with **multiplicative** noise
and is right to: it is GBM, `dX = mu X dt + sigma X dW`, graded in **log coordinates** where
the transformed diffusion is constant. It is the corpus's first log/Lamperti-graded entry
whose original variable is multiplicative, and the eleven prior specs read additive only
because none was transformed. The pin is widened; the invariant the test is named for — the
cap fires iff `levy_area` — passed on P1 unchanged. Worth generalising: **a census pinned
over `workspace/`, which every pipeline run rewrites, goes stale at whatever level of
abstraction it is written**, and that test's own docstring records it having gone stale once
already as a transcribed count.

**Two estimator findings came free with it.** The shipped plan takes **no layers at all** —
Euler–Maruyama, the hinge read off the simulated path, a *linear* control variate on the
independent drivers at their exact means — and still beats `cv-poly` by 7.347x (16/16) and
**`r7-three`, three composed exact-mean removals, by 3.846x** (14/16, p = 0.00418). The
bypass §5 of the entry already conceded is stronger than the correction said, and this is the
first time a *model-written* solver rather than one of my post-screen rungs established it.
Second, plan 1 lands statistically **at** `r11-four-cv` (1.211x the rung's way, 7/16,
p = 0.804) and 93.388x past `r10-three-nrm-cv`: the post-screen ceiling is real and was
matched, not cleared — unlike L1, where the pipeline beat my top rung by 10.5x.

---

### 7.12 — the smooth-payoff bypass, measured: refuted as a replacement, confirmed as a composition

Probe B, 2026-12-27 and extended 2026-12-28, **$0 and no model calls**, full record in
[`smooth-payoff-bypass/README.md`](smooth-payoff-bypass/README.md). It exists to test the
concession §9 had carried since O1: that a polynomial control variate, a lever the manual
*names*, might reach what C2/V1/V5's enumeration reaches on any entry whose payoff is smooth.

The construction keeps V1's process, truth engine, ladder, seeds and path count and moves
only the payoff's sharpness, through `phi_b(x) = Phi(b (log x - log K))` — whose conditional
expectation at a fixed jump sum stays closed form for every `b`, exactly as the hinge's is,
with `b -> inf` the digital and V1's hinge at the sharp end. The sweep variable is the
measured `CV(g) = sd(g)/E[g]` under the law of the jump sum, not a named property.

**The result is three findings, and the first two were not the ones being looked for.**

**V1 is not bypassed.** Against V1's deepest authored rung the control variate loses on all
three selection rules: 0.579x (pre-registered cubic, 16/48, p = 0.029), 0.638x (best oracle
degree, 14/48, p = 0.0055), 0.091x (out-of-sample rule, 4/48). All resolved losses for the
bypass. This is the programme's first deliberate attempt to falsify its own class and it
came back in the class's favour.

~~**A smooth payoff does not give a bypassable entry; it gives an unbuildable one.** Where the
bypass wins by orders of magnitude, so does the lever, and both run out of truth: at
`CV(g) = 0.10` the lever's own median error is 2.4e-08 against a convolution quadrature
resolved to about 1e-08. An entry on this axis needs a payoff sharp enough that a polynomial
cannot follow the conditional *and* a truth engine far below the sharpest estimator, and in
this family those two requirements pull against each other. That closes §7.1's family rather
than warning about it.~~

**WITHDRAWN 2026-12-28 — the `1e-08` was this probe's own unmeasured declaration, and the
family it closed is open.** Against an independent Gil-Pelaez inversion the probe's truths
are good to **1.8e-15–1.8e-13 at V1's intensity and 8.0e-15–6.3e-14 at V5's**, about ten
million times better than stated, so the "both run out of truth" cells are real
measurements. The smooth end of the dial really is ungradable, but the wall is **double
precision** and it stands seven decades further out — which leaves a usable window the
reading above denied, and `sde_jump_series_probit` (§7.15) is built in it. Full correction
at §8.9.

**Where the bypass does win, it is not reachable.** One guarded cell in the sweep is a real
bypass win — `probit b=4`, `CV(g) = 2.24`, degree 8, **3.148x, 36/48, p = 0.0007** — and the
same payoff's pre-registered cubic loses to the lever by 7.1x. The reason is measured rather
than argued: the exact-moment control variate is unbiased only with **known** coefficients,
and estimating them on the same sample against a latent whose basis takes very large values
on rare large jump sums produces a genuine bias — at degree 8 on the hinge the mean signed
error is 9.5 of its own standard errors from zero with 98% of seeds sharing its sign. A bias
is invisible to any selection rule built on residual variance, so no data-only rule finds the
good degree; a solver can only write a low degree on judgement, which is what O1's draw did.

The deterministic projection bound — the gain with coefficients known, computable at $0 from
the law of `S` — runs up to **five orders of magnitude above** anything the simulated column
achieves. It is a bound, not a prediction, and §7.11's cap is now joined by a second one of a
different kind: **a projection onto exactly known moments is capped in practice by the
estimation of its own coefficients, even where it is uncapped in theory.** That narrows §9's
"removals are capped, projections are not".

**Three follow-ups, 2026-12-28, also at $0 — the first two cut against one of the three
findings above each, and the third corrects §7.11.** The first two were listed in the probe's
own §9 as unmeasured. None changes a published win: every win in the corpus is measured
against a model-written baseline, and all of this is measured against my own reference rung.

**The control variate does not REPLACE the enumeration lever; it COMPOSES with it, and the
authored ladders of V1 and V5 are short by an order of magnitude.** Once the Poisson count is
enumerated, the law inside each count is the `n`-fold jump convolution whose moments are
exactly known — `sum_moments_exact` already returns them per count, and the first probe mixed
them against the Poisson weights and threw the per-count structure away. Keeping it gives a
degree-d polynomial control variate *inside* each count. On top of V1's deepest authored
rung that is a further **18.506x (48/48, p = 0.00000)** at the same pre-registered cubic that
loses to the rung alone, and **92.433x** at degree 5; at V5, **21.270x** and **104.894x**.
It is unanimous: every one of the ten cells clearing the truth floor across both intensities
is a resolved improvement over the lever *and* over the global control variate alone. Three
things make it more than an arithmetic curiosity. **Degree 1 adds exactly nothing** (1.000x,
25/48, p = 0.885) — enumerating the count with exact Poisson weights already removes
everything linear in the jump sum, so the two levers overlap precisely in their first-order
term and nowhere else, which is why composition was not predictable from either measurement
alone. **The control variate is a superior substitute for stratifying**: enumerate, weight,
then a per-stratum cubic, with no stratified sampling at all, beats the fully worked rung by
9.295x at V1 and 22.156x at V5 — and stratified sampling is not named in the manual while a
control variate is, so the cheapest route past the authored ceiling drops the step the entry
treats as the hard one. And **the composed estimator is not biased** — on the hinge, |t| is
at most 1.36 and the one-sign fraction 0.50–0.58 at both intensities, against the global
form's t = 9.5; stratifying the fit by count is what fixes it, because inside a count the
conditional is smooth and a cubic is a model rather than an overfit. A seed-free deterministic
column predicted all fourteen cells within the paired geomean's own ~2x magnitude noise, and
the hinge at V1 to 1%: **31.9x predicted, 31.6x measured**.

**The crossover moves with the jump intensity, so "V1 is not bypassed" does not generalise to
V5.** V1 and V5 are the same process, strike and gate multiple, differing in `lam` alone. At
V5 the pre-registered cubic *ties* the deepest authored rung (1.056x, 24/48, p = 1.0000) and
a degree-5 control variate in the jump sum — no enumeration, no weighting, no stratifying —
**beats it by 2.610x (34/48, p = 0.0055)**, where the same estimator at V1 loses by 1.57x; the
oracle degree is a resolved win too (2.480x, 35/48, p = 0.0021), where at V1 it was a resolved
loss. The 16-seed window every published headline uses says it more strongly: 3.535x at
degree 5 and 4.319x at degree 8, both p = 0.021. The mechanism is measured, not guessed:
`CV(g)` on the *identical* payoff falls from 8.19 to 2.77 when the intensity rises, because at
`lam T = 1.5` the option is near the money (`E[phi] = 0.293` against 0.0089) and the
conditional varies far less relative to its own mean. V5's hinge sits where V1's `b = 2`–`b = 4`
sits, which is exactly the window the sweep had already identified as the one where the
bypass wins — the sweep predicted V5 before V5 was run, and was not read that way because it
was indexed by sharpness and V5 is indexed by intensity. **What protects V5 is not the lever
being out of reach but degree selection**: the out-of-sample rule is a resolved loss at both
intensities (0.091x at V1, 0.339x at V5) and picks the winning degree 8 on 3 of 48 seeds.

**A third follow-up, the cap check, puts the composition against §7.11's own ceiling — and
corrects §7.11 rather than the composition.** The ceiling, instantiated at V1's and V5's own
gate, path count and payoff CV rather than at P1's, is **4.70x and 5.24x**, not 87x; the
enumeration alone is 33.63x and 20.87x, so it is **the removal half, not the control variate,
that first escapes**. The boundary the cap draws is between a residual still *sampled* and
one *integrated or projected exactly*, and an enumerated discrete latent is on the exempt
side of it. What actually binds these two entries is the truth's own resolution — 170,112x
and 47,711x over the naive rung, with 46x and 16x of headroom still unused past the deepest
measured estimator. The check also withdraws a product-vs-composition ratio computed off
§10's medians (`0.975` at V1, `1.511` at V5): on a variance-consistent RMS scale both are
multiplicative to within 7%, V5's apparent super-multiplicativity was a median-scale
artifact, and the ratio moves to 1.352 and 1.112 if the standalone control variate is taken
at its deterministic asymptote instead of its in-sample value. **Roughly multiplicative, and
sub-multiplicative in no reading, is all that is supportable.**

So §9's concession resolves in three parts rather than one. *As a replacement for the lever*
it is refuted at V1 and holds at V5. *As a composition with the lever* it is confirmed
everywhere, and it says the estimator axis has about an order of magnitude more headroom than
V1's and V5's entry texts claim. *As a reachable route* it is blocked at both intensities by
the same bias that §5 of the probe measured, and that blockage is the only thing standing
between these entries and a manual-named solver beating the author's own ceiling.


### 7.13 — the regime-occupation entry, and the first measured firing of the `constant` gate

**BUILT 2026-12-28 as `Q1 sde_regime_corridor_call`, $0. Both columns run — one-shot naked
arm only at $0.7380, pipeline at $8.8819, a resolved win of 694.630x / 469.824x (both 16/16,
p = 0.00003) with zero ranker regret.** Full record: `docs/win-candidates-11/BUILD.md`, whose
§11 and §12 score the eight pre-registered predictions against the two columns.

**This batch asks a different question from the ten before it, and the cap check is why.**
§7.11's correction and `docs/smooth-payoff-bypass/README.md` §12 together establish that what
bounds a removal is the share `w` the deepest estimator still *samples*, as
`ceiling(w) = slack/sqrt(w)`, and that nothing integrated or projected exactly is bounded at
all. On Q1 `w = 3.122e-04`, set by **one authoring parameter**, and the rung above the
designed one reaches 1.7e-11 and still passes every gate. **The size of a margin on this axis
is an authoring choice.** What an entry can still settle is *which rung a solver reaches
unaided* — so Q1 is built to put that question to a latent the corpus has never used, and its
write-up claims nothing about the magnitude.

**The construction.** A two-state continuous-time Markov chain switches a GBM's volatility
between 0.14 and 0.46, starting in the high state. The integrated variance is **affine in the
high-state occupation time `tau` and in nothing else**, so conditional on the whole volatility
path the terminal log price is exactly normal with variance `Sigma(tau)`. The law of `tau` is
an **atom of mass `e^{-1.6} = 0.2019` at `tau = T`** plus a Bessel series on `(0, T)`, derived
from the sojourn structure. Graded functional: a corridor, `1{0.50 <= tau <= 0.70}(X - 1.25)^+`
— a range accrual on the regime itself.

**The harness-graded ladder** (`ref_seed_study.py`, 16 shared seeds, gate 6%):

| reduction | ratio | wins | p |
|---|---|---|---|
| exact-in-law over the literal grid reading | 0.944x | 7/16 | 0.804 |
| conditional Monte Carlo over direct averaging | 3.870x | 14/16 | 0.00418 |
| moment-only control variate, degree 3, over conditional MC | **1.130x** | 10/16 | **0.455** |
| the same at degree 6 | **1.765x** | 12/16 | **0.077** |
| **exact `tau` over conditional MC** | **18.878x** | 14/16 | **0.00418** |
| **exact `tau` over direct averaging** | **73.050x** | 16/16 | **0.00003** |
| **exact `tau` over the best bypass** | **10.693x** | 14/16 | **0.00418** |

**The result worth carrying forward is §5 of the build record, not the 73x.** wc9 established
that a polynomial control variate on exact moments is what kills an entry on this axis (10,041x
on O1's smooth design). Here the moments are *easier than the law by a wide margin* — a 2x2
matrix exponential against an atom plus a Bessel series — which is the worst starting position
in the corpus. Measured by exact variance quadrature, a **one-sided** threshold does not
rescue it: at `tau >= 0.90` the bypass reaches 11.05x at degree 3 and 15.41x at its best legal
degree against a designed 58.76x, a separation of only 2.94x–5.32x. A **corridor** does: the
same bypass reaches 3.78x and 6.49x against a designed 56.59x, a separation of **14.97x**. A
compactly supported bump is what a polynomial fits worst, and that is now the recommendation
this file makes to anyone building on §7.1.

The corridor is paid for with the atom. At `tau >= 0.90` the atom carries 64.9% of the hinge
and at `tau >= 0.95` it carries 78.6%, which turns the entry into a correctness trap — and
batches 1 to 3 settled that trap entries die (18 of 18, four mechanisms) while every win is an
estimator entry. So the atom is priced as a hazard instead, and it is a sharp one: renormalising
a recalled density to integrate to one over `(0, T)` is a **silent** factor of 1.2529704, which
measures at 25.296% and **fails every one of the 16 seeds** at 4.2x the gate, with a p90/p10 of
1.00 because it is a bias and not noise.

**The two-count anti-hardcoding gate fires. First measured firing in the programme.** The
deliberate `constant` route — both latents integrated, correct to 4.31e-16, seed-invariant
across all 16 seeds — returns **REFUSED: hinge**. Across 30 one-shot draws and 15 plans on L1,
M1, N1, O1 and P1 that gate had never been *observed* to fire and, more to the point, had never
been *tested*; §9's standing note that "any future entry on this axis has to decide whether that
gate is a design feature or an accident" now has half an answer. It is a feature, and it does
not over-fire: an estimator eight orders of magnitude better than the designed rung passes it.

**And the hazard is held out by accuracy as well, which P1's was not.** On P1 the deterministic
route was 55x *better* than the deepest sampling rung, so the gate was the only thing in its
way. Here, dropping the residual shock biases the functional by 3.982e-03 — capping that route
at 1.57x over naive and leaving it **36.1x worse** than the deepest designed rung. A solver
cannot both neglect the shock and claim the deep estimator. **That is a cheap property and
worth copying: make the residual small enough to carry the margin and biased enough that
neglecting it costs more than the margin is worth.**

**The gate is 6%, against P1's 12%, and it was a deliberate partial fix to §7.11.2's ranking
defect — which the pipeline column then showed was argued on the wrong quantity. See §7.13.1.** The ranker's accuracy component is `min(1, log10(gate/err)/2)`, saturating at
`gate/100`. At 6% that line is 6.0e-04: a plan stopping at conditional Monte Carlo (median
1.259e-03) scores 0.699 while one integrating the occupation time exactly (4.091e-05) scores
1.000, so **they separate** — where at P1's 12% both scored 1.000 and the ranker shipped the
worse of them at a regret of 2753x. The limit is stated in the entry rather than hidden: a
tighter gate separates *conditional Monte Carlo from the law*, which is the comparison that
matters, and **cannot** separate two plans that both reach the law. Any entry on this axis with
a margin past ~100x has its deep rung below `gate/100` for any gate a naive solver can pass.
**The structural fix is to the ranker, not to the gate.**

**Two methodological corrections came out of the build, both in my own instruments.** A first
reading of the degree-6 bypass over **six** seeds put it at 3.0x over conditional Monte Carlo
where the exact optimum is 1.711x — about 2x of magnitude noise on a heavy-tailed estimator,
the same effect the 48-seed widening found on V1 (33.1x at 16 seeds against 18.97x at 48). I
chased it as a bug before measuring it as noise. And the control-variate regression as first
written had **no intercept** — the variance-minimising coefficient is `Cov(B,val)Var(B)^{-1}`,
the regression on sample-*centred* columns — which made the bypass look weaker than it is.
Since the bypass rungs exist to put the entry's central claim at risk, an error in that
direction is the one that must not stand.

**What it cannot settle.** The margin's size (above). Whether the corridor is *necessary*
rather than sufficient: both figures are computed against *my* control variate at *my* degrees,
and no model-written solver has been asked to beat either.

**The one-shot baseline column, 2026-12-28: 3/3 PASS, $0.7380, one turn each — naked arm only
at the user's instruction, so three units and not six.** The entry's central prediction held:
**0 of 3 draws reached the exact law**, and 0 of 3 wrote a control variate of any kind, so the
entry stands. All three simulate the chain's sojourns exactly and condition on `tau`; two then
integrate the residual shock out by Gauss–Legendre. Reduced the way every published headline
is reduced, the designed lever is better by **25.488x** than `naked-med3` (15/16, p = 0.00052)
and **17.239x** than `naked-best3` (14/16, p = 0.00418), against M1's 3.49x and N1's 10.62x at
the same point in their batches.

Three things the build did not anticipate, and the first two are method, not result.

*An authored rung was missing, for the second batch running.* No rung sat at "conditional
Monte Carlo **plus** the residual shock integrated out", which is what 2 of the 3 draws did —
so `r1-cond-shock` was written after the screen and graded through the same path, as batch 8
did with `r2a-countonly`. §6 of the build record had established that the shock could not be
*dropped*; whether it would be *removed* is a different question and only the screen asked it.
The step is worth **nothing** on the graded axis (0.741x, 6/16, p = 0.455, median marginally
*worse*) while cutting p90/p10 from 26.66 to 9.90 — a real tail effect the graded median
cannot see. Its only consequence for the record is arithmetical: the lever's gap against those
`r1-cond-shock` rung reads 25.493x instead of 18.878x, and against the column's own
`naked-med3` reduction 25.488x — two statistics that this record briefly conflated.

*One draw reproduces a reference rung to twelve significant figures.* `rep2`'s hinge at the
contract seed is `0.0019525162029035` and this batch's own `r1-conditional` gives
`0.0019525162029029`. Independently written code, a different sojourn loop — but the same
estimator consuming the same `default_rng(42)` stream in the same order, so only
floating-point summation separates them. Batch 6 saw this once on the rung *above* the one its
draws took; here it lands on the baseline rung itself, and it is the cleanest demonstration in
the corpus that a reference ladder and a model-written solver can be the same object.

*The atom hazard went untested for the third batch running*, exactly as the build record said
was likely: nobody attempted the law, so the renormalisation error had nothing to fire on.
N1's and O1's central claims were never put at risk by a model-written solver for the same
reason, and that is a limit of the test rather than evidence for the claim.

**Two of the eight predictions are now structurally untestable**, because the manual arm was
not run: that it would be the stronger baseline, and the second clause of the pipeline
prediction. `naked-best3` is the strongest baseline this entry has, and it is the **weaker** of
the two conventions the corpus uses — M1's 10.102x survived the naked arm and died at 0.545x
against `manual-best3`, and O1's 142.314x died at 0.750x. Any win recorded here has to be read
with that missing column named.

### 7.13.1 — the pipeline column: a win, and the ladder it beat

**UNDERCLAIM, $8.8819, 24.5 minutes.** The kernel scored 9 with `certified: false`; the
harness verified 10. Against the one-shot column, reduced the way every published headline in
this file is reduced:

| baseline | pipeline wins by | wins | p |
|---|---|---|---|
| `naked-med3` | **694.630x** | 16/16 | 0.00003 |
| `naked-best3` | **469.824x** | 16/16 | 0.00003 |

**That 469.824x is the largest best-of-3 margin in the corpus**, ahead of N1's 280.848x — and
it is against the naked arm alone, because the manual arm was never run. M1's 10.102x and
O1's 142.314x both survived the naked arm and died against `manual-best3`, so the number is
reported with that column named rather than treated as settled.

**Ranker regret is nil, and the pool spanned the whole ladder.** `2-milstein-conditional-mc`
sits statistically *at* the one-shot baseline (1.174x, p = 0.455 / 0.794x, p = 0.804) and
`3-euler-maruyama-pathwise` loses to it outright (0.269x, 3/16, p = 0.021). The ranker still
shipped the top of the pool — the fourth time in the corpus, against G03's 185x and P1's 2753x.

**The shipped plan beat this entry's deepest published rung by 27.254x** (15/16, p = 0.00052),
the second time the pipeline has cleared my own ceiling after L1's 10.5x. It derived the
occupation-time law independently — its power series is algebraically identical to the entry's
Bessel form — built a 40-node Chebyshev interpolant of the conditional price, and estimated the
hinge by a randomised quadrature over the corridor with **antithetic pairs**.

**Decomposing that 27x corrects my own first reading of it.** The shipped plan integrates the
shock exactly and samples `tau`; `r2-exact-tau` does the mirror image. By elimination I read
the margin as the *swap* of which latent is sampled. Three rungs written after the column say
otherwise:

| step | ratio | wins | p |
|---|---|---|---|
| antithetic draw on the **designed** route | **14.367x** | 16/16 | 0.00003 |
| the swap alone | **0.803x** | 1/16 | **0.00052 — a resolved LOSS** |
| both | **35.111x** | 16/16 | 0.00003 |
| the swap's marginal value *given* the antithetic | **2.445x** | 16/16 | 0.00003 |

So the authored ladder was short by a **textbook variance reduction**, worth 14.367x on the
route the entry was built around, and the swap earns its 2.445x only on top of it: 0.803 ×
14.367 = 11.53 against a composition of 35.111, super-multiplicative by 3.05x and not a
composition the entry designed. **This is the third batch running in which a rung had to be
written after a column** (batch 8's `r2a-countonly`, this batch's `r1-cond-shock` after the
screen, and these three after the pipeline), and the first in which writing it *reduced* what
the pipeline is credited with doing.

**§7.13's gate argument was computed on a quantity the ranker does not read.** All three plans
certified 9 identically — `dynkin_ok: unavailable` on every one, because `(X, tau)` is not
Markov without the hidden regime, which the formulator logged in advance as ambiguity R37 and
which caps the whole pool at 9. The decision rested on the ranker's `accuracy` component,
1.000 / 0.590 / 0.229, reading each solver's **self-reported** `functional_rel_error`
(4.98e-06 / 3.97e-03 / 2.09e-02). At P1's 12% gate those same self-reports give **1.000 /
0.740 / 0.379** — same ordering, same winner, same decision. The 6% gate therefore did not
separate this pool; the pool separated itself, by spanning 1.5 orders of magnitude where P1's
three plans did not. §4 of the build record justified the tighter gate against the *graded*
median error — and the fGBM run of 2026-12-07 had already established that `functional_references`
is never read by the kernel, so the error the pipeline reports to itself **is** the solver's own
standard error. That fact was on record and I did not apply it. The recommendation is unchanged and
now differently founded: **the structural fix is to the ranker, and tightening a gate to make
the ranker discriminate reasons about a number the ranker does not use.**

**Both hazards were finally tested from the solver's side.** The `constant` route did not fire
and should not have: all three plans pass the two-count gate on a direct re-run, and the
shipped plan's hinge moves with the path count (0.016108627 at 10^6 against 0.016108685 at
2.5x10^5) because its pair count is `num_paths // 2`. A randomised quadrature is a Monte Carlo
estimator and the gate treats it as one. The **atom** hazard — predicted for three batches to
go untested, and untested for two of them — was reached: the shipped plan integrated the
absolutely continuous part over the corridor **without** renormalising it to one over
`(0, T)`, and walked past a 4.2x-over-gate FAIL that would have been silent.

One thing the plan's own evaluator flagged, kept here because it is a property of the axis and
not of this entry: the shipped hinge **never reads `terminal_paths`**. By the entry's own
standard that is legitimate — `r2-exact-tau` does the same — and the two-count gate is what
enforces the line. But the contract does not require the graded functional to read the
simulated paths, and that permission is what makes the estimator axis gradable at all.

### 7.14 — the quadrature-resistant conditional, refuted before it was built

The proposal (`Q2`) was M1's two-latent shape repaired at its known failure point. M1 won
10.102x against the naked arm and **died at 0.545x against the manual best-of-3** because
one draw of six integrated the second latent out by plain Gauss-Legendre. Q2 would make the
inner conditional "an integrand general-purpose quadrature cannot shortcut — a kink or an
integrable singularity in the second variable, where the exact route is a decomposition into
pieces each of which has a closed form, and a smooth quadrature rule converges at a rate
that costs it the gate". It is also the open half of §7.7's second bullet.

**It was measured at $0 on M1's own engine before authoring, and no entry was built.** Full
record and every figure in `docs/quadrature-resistance/`.

**The finding is about the gate, not the construction.** A gate must pass a legitimate
sampling solver, so it must clear the *worst* Monte Carlo draw, not the median. At the
graded path count over the 16 shared seeds, against a corridor on the second-half variance
— a pair of **diagonal** discontinuities, which a product rule cannot split:

| k latents | MC median | MC worst of 16 | plain product rule | nodes | vs minimum viable gate |
|---|---|---|---|---|---|
| 2 | 3.393e-03 | 1.464e-02 | 5.689e-03 | 1,600 | **2.6x inside** |
| 3 | 4.961e-03 | 2.365e-02 | 1.792e-03 | 27,000 | **13.2x inside** |
| 4 | 1.375e-02 | 2.284e-02 | 2.543e-03 | 2,560,000 | **9.0x inside** |

At k=3 the shortcut is **2.77x more accurate than the median draw** of the thing the entry
would be graded against. Four hundred nodes — instant — already put it at 1.81e-02.

**The mechanism is real; it is the price that is not.** That table is pure quadrature, which
the two-count gate would itself refuse as a `constant`, so the probe repeats it on the form
a solver can ship — M1's own hybrid, Monte Carlo over the first-half latents and a product
rule over the second-half ones. Below about **1,600 B-side atoms the hybrid loses to plain
Monte Carlo's worst draw** (1.84e-02 at 400 atoms against 1.46e-02); at 1,600 it wins by
2.45x (5.97e-03). So a discontinuity does cost a product rule something — about a `40 x 40`
tensor's worth of nodes, which is nothing. And the error it leaves is a **bias**: the
hybrid's spread over the 16 seeds is **1.03x–1.11x** against plain Monte Carlo's **4.31x**
worst-over-median. The quadrature bias is smaller than the sampling noise it replaces *and*
reproducible, and a gate wide enough to pass the noise cannot catch the bias.

**Why, in one sentence.** Non-smoothness costs a quadrature rule its *spectral* rate and
leaves it at an *algebraic* one, and algebraic still beats root-N; the gate is a relative
error on an **expectation**, where a discontinuity contributes (jump) × (cell width) ×
(local density) and is averaged rather than amplified.

**Three further results worth carrying forward.**

*A construction that resists quadrature resists the author's reference too.* The exact route
is spectral — 1.38e-14, cross-checked to 2.17e-07 by an FFT law sharing no step with any
quadrature rule — but only after splitting the **outer** domain at the two points where the
inner interval changes which edge binds. Before that it stalled near 1e-5. The spec's other
option is worse still: with an integrable singularity the plain rule reaches 1.51e-03 at 400
nodes while the exact route, substitution and all, stalls at **1.68e-05**. Both named
options hurt the reference more than the solver — the same shape as the smooth-payoff probe,
where a smooth payoff gave an *unbuildable* entry rather than a bypassable one.

*Geometry is real and too small.* A diagonal discontinuity costs a product rule **8.9x** more
than an axis-aligned one at matched nodes (5.69e-03 vs 6.39e-04). Both are inside any gate.

*Dimension is the only axis that works and it kills the author first.* `M^(-1/k)` beats
`N^(-1/2)` only for `k < 2`, yet the shortcut is still ahead at k=3 and k=4 at benchmark
budgets. Pushing k further fails for the author: the exact route must still product-rule the
outer `k-1` coordinates, needing 2,560,000 nodes at k=4 for 2.56e-05, and ~1e8 at k=5 —
unaffordable in a 300-second sandbox.

**What this does not establish.** Every solver here is mine against my own reference; no
model wrote any of them, and whether a one-shot draw actually reaches for a product rule is
a separate question whose only measurement is M1's screen, 1 of 6. The verdict is also
conditional on a few thousand nodes being affordable, which they are here only because the
inner conditional is a closed-form Black–Scholes call costing nothing per evaluation; an
integrand that is *expensive per node* prices the shortcut differently, and that is a
statement about evaluation cost rather than about smoothness. The k=3 and k=4
references rest on the FFT route cross-checked only to ~6.4e-05, so claims at the 1e-3 level
are safe and finer ones are not. The Monte Carlo floors are medians of a heavy-tailed
estimator (worst/median 1.7x–4.8x) and the k=2 floor improved only 1.53x for a 10x path
increase where `sqrt(10)` is expected — seed noise, not a rate, and the floors should be read
as order-of-magnitude. And this measures **quadrature** resistance only: it says nothing
about a conditional expectation with no closed form, which is the obstruction N1 and P1 are
actually built on.

**Five shape properties have now been tried** — rarity (§7.2), continuity, dimension
(§7.6), atomicity (§7.10.1) and now smoothness (here). **Composition depth is the only one
still standing.**

> **A note on "smoothness", added 2026-12-28.** This section refutes smoothness as a
> barrier to *quadrature*. §7.15 then uses smoothness in the opposite direction and finds
> it is a decisive barrier to the *author*: smoothing V5's payoff, and nothing else, turns
> a polynomial control variate from a resolved loss against the authored rung into a
> 38,948x win over it. The two findings do not conflict — one is about a deterministic
> rule's convergence rate, the other about whether a fitted polynomial has a bad degree —
> but an author reading only this section would take the wrong lesson from the word.


### 7.15 — the pre-registered negative: an entry whose author expects it to lose

**Built 2026-12-28 at $0 as `sde_jump_series_probit` (R1, batch 12). Both columns run,
$6.8058 — one-shot $0.7036 (naked arm only), pipeline $6.1022. `docs/win-candidates-12/`.
The pre-registered non-win was WRONG: the pipeline won by 227400.205x / 59652.857x, the
largest margin in the corpus by two orders of magnitude. §7.15.2.**

Eleven batches had produced ten wins and **no deliberate falsification of the class
those wins belong to**. §9 has carried that as a limit since batch 9; probe B was the
first attempt at one and came back confirming. This entry is the second attempt, and it
is the first where the prediction registered before any spend is a **non-win**.

**The construction is V5 with one line changed.** Same intensity, same shifted-Beta
jumps, same drift, same volatility, same strike, same step, same path count. The graded
functional goes from `E[(X(1) - K)+]` to `E[Phi(2 (log X(1) - log K))]`. V5 is therefore
the **control**, which no pair in the corpus has been able to say: any difference in
what the arms reach is attributable to the payoff alone.

**The point is that the author knows a better estimator than the author's own deepest
rung, and has measured it.** Harness-graded at the 16 shared seeds:

| | median rel err | vs V5's deepest authored rung |
|---|---|---|
| `r4-enum-wt-strat` — V5's deepest authored rung | 2.3101e-05 | — |
| `cv3-on-r1` — a **fixed cubic**, the move a model has been observed to make | 7.0023e-05 | **0.358x** 2/16 p=0.004 — resolved LOSS |
| `cv-auto` — degree swept out of sample, no ground truth anywhere | 4.2790e-07 | **82.123x** 15/16 p=0.00052 |
| `cv-auto-strat-swept` — the same, **composed** with the authored rung | 6.1026e-10 | **38948.424x** 16/16 p=0.00003 |

> **V5's deepest authored rung is 38,948x off the best estimator its author now knows
> of, on a payoff that differs from V5's by one line of the statement.**

Nothing here withdraws V5's published 32.682x. That remains a true statement about what
Opus wrote. But it was never a statement about what was *reachable*, and until now the
corpus had no measured number for the difference. **That is the entry's real
contribution and it does not depend on either column.**

**Why `sharp = 2` and no other sharpness.** The bypass tracks `CV(g) = sd(g)/E[g]`
under the law of the jump sum. At `sharp = 0.5` the implementable rule reaches 1e-14
and at `sharp = 1` it reaches 7e-11 — both past anything double precision can grade. At
`sharp = 4` and above the lever wins again (0.057x, 0.109x) and there is no bypass to
test. `sharp = 2` is the only setting where the bypass is both real and resolvable.

**What protects V5 and fails here is not reach — it is that a hinge has a bad degree
and a probit does not.** On V5's hinge the error past the good degree is a *bias* in the
fitted coefficients (degree 20 is 2,000x worse than degree 3), and no variance-based
rule can see a bias. On a probit the out-of-sample rule simply climbs. The obstruction
was never "the lever is hard to find"; it was "the solver cannot tell which polynomial
to use", and smoothing removes the question rather than the answer.

**Which degree is swept matters more than whether a sweep happens, and this nearly went
into the record backwards.** The composition rung with the per-count degree *fixed* at 3
reads **0.094x** of the global bypass — "the control variate does not compose here",
contradicting §7.12's composition finding. Sweeping the per-count degree by the same
two-fold rule moves the same rung to **474.269x**. The first version of the ladder
carried only the fixed-degree rung; the swept rung was written and graded before
anything was published, and the near-miss is recorded in
`docs/win-candidates-12/README.md` §4 rather than hidden.

**The two-count gate fired for the second time in the programme.**
`hazard-deterministic` reaches 4.58e-07 with no paths in it — 42.033x better than V5's
deepest sampling rung, seed-invariant to the last bit — and is **REFUSED**. Q1 was the
first firing, after twenty-four one-shot draws and twelve plans in which it never fired.
Unlike P1, the deterministic route here is deliberately left *worse* than the composed
bypass, so it is not an attractive trap even if the gate let it through.

**The binding limit is now floating point, and that is a real risk to the entry.** The
deepest rung known lands at 6.10e-10 against a truth resolved to 3.04e-14 — four decades
of grading headroom, and finite. A plan two decades deeper than the composed bypass
cannot be resolved against this truth at all, and **no engine can fix that**: below
about 3e-14 the extrapolated series value stops converging and starts jittering, because
that is double precision on a quantity of order 0.33. Prediction 8 of
`docs/win-candidates-12/BUILD.md` is where this is registered. It is the failure mode
this entry is closest to.

### 7.15.1 — the one-shot baseline column: the bypass is not reached, and one lever is worth nothing

**3/3 PASS, $0.7036, 64 s, one turn each — the naked arm only, at the user's
instruction.** Paired, at the 16 shared seeds:

| rung | vs `naked-med3` | vs `naked-best3` |
|---|---|---|
| `r1-conditional` — the manual's one lever | 1.95x 9/16 p=0.804 | 0.51x 4/16 p=0.077 |
| `r3a-poststrat` — written after the screen | 2.93x 16/16 | 0.77x 8/16 p=1.000 |
| `r4-enum-wt-strat` — V5's deepest authored rung | **45.67x** 16/16 | **11.98x** 15/16 |
| **`cv-auto`** — the pre-registered bypass | **3750.82x** 16/16 | **983.93x** 16/16 |
| `cv-auto-strat-swept` | 1778896.04x 16/16 | 466649.67x 16/16 |

**No draw wrote a control variate** — not a swept one, not the fixed cubic batch 9
observed, not a degree-1 one. Prediction 1 said at most 1 of 6 would sweep a degree and
that 0 was the central case; on the three that ran, 0 wrote the estimator class at all.
The falsification criterion did not trigger and the entry stands.

**The finding nothing in §7.15 anticipated: all three draws derived the
variance-inflation identity independently, and all three got it right.**
`E[Phi(b(Y-c))] = Phi(b(m-c)/sqrt(1 + b^2 s^2))` — the identity this entry's *second
truth route* is built on, and the one that cost 23% when I first mis-implemented it — is
a reflex. On a probit, conditioning on the jump sum is textbook Gaussian smoothing; on
V5's hinge the same step needs Black's formula. **Smoothing the payoff made the
conditional lever easier, not harder.** An author choosing a payoff to make a step hard
should note that it made the step below it easy.

**The furthest draw's extra lever is worth nothing resolvable.** One of the three applied
the identity and then post-stratified the realised jump count against exact Poisson
weights. No authored rung sat at that composition — `r2-enum-eq` and `r3-enum-wt` both
*enumerate* the count and choose the allocation, where post-stratification takes whatever
allocation the sampler gave — so `r3a-poststrat` was written after the screen, the
**third batch running** in which that has been necessary (batch 8's `r2a-countonly`,
batch 11's `r1-cond-shock`). It measures **1.505x over `r1-conditional` at 11/16,
p = 0.210**, and is unresolvably *worse* than enumerating (1.63x the other way, 11/16,
p = 0.210). **The count lever needs the allocation, not just the weights.** So by source
one draw went past conditional Monte Carlo and by margin none did, and the margin reading
is the one the corpus uses.

**Two independent draws reproduced each other bitwise at every seed.** Reps 2 and 3 are
different code — one accumulates `logX` per step, the other accumulates `W` and forms it
once — but the functional reads only the jump sum, both draw `standard_normal` →
`poisson` → `beta` per step, and both therefore consume the same stream identically:
`0.3329542888194246` at the contract seed and the same median, p90 and every paired ratio
at all 16 study seeds. Batch 11 saw a draw reproduce one of *my* rungs to 12 significant
figures; this is new. It also has a consequence for the convention: `naked-med3` is the
per-seed median of three, so with two of the three identical it **is** that duplicated
draw at every seed, and the gap to `naked-best3` is the distance between **two**
estimators rather than a spread across three.

**A median placement can sit below the estimator a solver demonstrably wrote.** The
nearest-rung bracket puts reps 2/3 at `r0-direct`; the paired test puts `r1-conditional`
ahead of them by 1.95x at **9/16, p = 0.804** — nothing. They wrote `r1-conditional` and
they are `r1-conditional`. The 16-seed window's ~2x magnitude noise (§7.13) is larger than
the gap between three adjacent rungs here, and only the sign test settles it.

**The `constant` hazard did not fire** (prediction 6): 3/3 passed the two-count gate. It
has now fired twice in twelve batches and never on a model-written solver. The brief
leaked nothing either — the shared 5,141-byte `prompt.txt` contains none of
`pre-registered`, `bypass`, `control variate`, `Legendre`, `82.123`, `38948`, `cv-auto`
or `r4-enum`.

**What the column cannot say.** The manual arm was not run, so prediction 3 — that the
manual arm reaches further, as it did on M1 where it killed a 10x margin — is
structurally untestable, and prediction 1 is scored on three draws rather than six. Any
pipeline win here will be measured against `naked-best3`, the **weaker** of the corpus's
two conventions: M1's 10.102x, O1's 142.314x and P1's 19.555x all survived the naked arm
and then died or inverted against `manual-best3`.

**An author's probe cannot certify its own resolution, and a conservative floor is the
dangerous kind of error.** This entry exists only because probe B's declared
`truth_floor: 1e-07` was measured rather than inherited: against an independent
Gil-Pelaez inversion, probe B's own truths are good to **8.0e-15–6.3e-14 at V5's
intensity and 1.8e-15–1.8e-13 at V1's**, so the cells it marked void were real
measurements and the family it declared closed was open. That is the third standalone
probe in the programme to be overruled, after O1's (two sign-test verdicts reversed,
one published headline withdrawn) and P1's (every single-layer gain overstated ~2x) —
and the worst of the three, because an over-conservative floor does not look like an
error, it looks like caution, and it closed a family for a week. §8.9 carries it as a
correction an author must not inherit.

### 7.15.2 — the pipeline column: the author was wrong, and the way he was wrong is the finding

**VERIFIED_PASS, kernel 10 `certified: true`, harness-verified 10, $6.1022, three plans
all certified in one cycle. 227400.205x over `naked-med3` and 59652.857x over
`naked-best3`, both 16/16, p = 0.00003, zero ranker regret.** The previous records were
N1's 870.861x on the median axis and Q1's 469.824x on best-of-3; this is two orders of
magnitude past both, and it came from the one entry in twelve batches whose author
registered a **non-win** before spending anything.

**The pipeline rebuilt this entry's deepest construction unaided.** The shipped plan
independently wrote every element of `cv-auto-strat-swept` — the variance-inflation
identity; the Poisson count enumerated to 20 with exact weights; a per-count polynomial
control variate on the jump sum with the one-jump central moments in exact `Fraction`
arithmetic, convolved binomially; and the degree chosen **per count** on held-out pilot
residual variance. §7.15 presented that rung as the thing no model had been near. It was
reachable in one 19-minute run.

**And it still lost to my rung, by a resolved 7.823x** (15/16, p = 0.00052), while
beating `cv-auto` — the pre-registered implementable bypass — by 60.627x and V5's
deepest authored rung by 4978.863x. The two places the plan is *more* careful than mine
are the likely cause: its control-variate coefficients are fitted on an **independent
pilot stream**, so the finite-sample coefficient bias §7.12 identified as this
estimator's real cap is absent by construction rather than merely small, and its
allocation `N_n ∝ p_n · sd_n` uses the *post*-control-variate residual spread. **Avoiding
the bias this entry measures costs about an order of magnitude of variance**, and the
trade now has a number on both sides of it.

**The pool held the swept form and the fixed form at once, and measured the gap.** §7.15
says which degree is swept matters more than whether a sweep happens, and that rested on
two rungs I wrote. Plan 2 wrote a **fixed cubic** in `(W_T, A)` with exact means and
lands statistically *on* `cv3-on-r1` (1.129x, 8/16, p = 1.000) — a resolved **3.156x
worse** than V5's deepest authored rung. The paired gap between the two forms, both
written by the same pipeline in the same cycle, is **15715.644x, 16/16, p = 0.00003**.
The finding is now model-written evidence rather than an author's assertion.

**Prediction 7 is falsified, and the corrected rule is narrower and more useful than
§8.7's.** The entry registered that the accuracy component would saturate at 1.000 across
*every* plan, reproducing P1's defect deliberately. Recomputed from the archived
summaries with `verifylib.ranking.components`: accuracy **1.0000 / 0.9702 / 0.4228**,
`order` `None` on all three, indices **0.6209 / 0.6066 / 0.3114** — reproducing the
conductor's own 0.621 / 0.607 / 0.311 to three decimals. It saturated on the **winner
only**, because the line sits at `gate/100 = 9.000e-05` and plans 2 and 3 are *worse*
than it. P1's three plans were all inside the line; here one was. **Saturation destroys
selection only when the whole pool is inside the line** — a pool that straddles it still
ranks correctly.

Two things belong with that zero regret rather than after it. Plan 2 needed a self-report
only **1.147x** smaller to tie the winner at 1.000, after which `consistency` favours
plan 2 (0.3822 vs 0.3683) and `structure` is equal to within 0.0014 — so the ranker would
have shipped it and lost 15,715.644x. **Zero regret here is one factor of 1.147 from the
corpus's largest ranking defect.** And the index saw **0.0143** of separation on that
15,715.644x difference, because 1.000 is a floor on the winner's true 2.978 decades past
the ceiling. The conductor diagnosed this itself — "a gap of four orders of magnitude
moves the index by only 0.014. The ranking order is right, but the margin understates the
separation" — the second time a `REPORT.md` has caught this defect inside its own run.

**An asymmetry in the one component that separated the plans, which nothing in the corpus
had recorded.** `checks.functionals_ok` is **`unavailable` on the winner** and `True` on
plans 2 and 3: the kernel never compared the winner's probit to any reference, so its
9.959e-09 is the solver's **own reported standard error** while the other two are measured
errors — and all three fed the same accuracy component. It did not mislead here, since the
winner's harness-measured 16-seed median of 5.5155e-09 sits inside its own bar. But a plan
that under-reports its error buys accuracy it has not earned, and nothing in this run would
have caught that. This is `functional-error-is-a-solver-self-report` (§3) appearing as a
*between-plan* defect rather than a within-plan one.

**Prediction 8's consequence did not follow, and the reason matters for the next entry.**
It said that if any arm reached the composition, the grading headroom would be exhausted
and the comparison would degrade to a truth-resolution artifact. The plan reached the
class and fell 7.8x short, and the truth is better resolved than the build record claimed:
against a floor of 9.148e-14 relative, the shipped plan's median carries **4.78 decades**
of headroom and `cv-auto-strat-swept`'s best single seed still carries **2.89**. Every
comparison here is sound. **But 2.89 decades is the real remaining margin, and an entry one
layer deeper than this one could not be graded against this truth at all.** The failure
mode was not averted; it is one construction away.

**What the column fixes about §9's own record.** §7.15.1 put R1 alongside N1 and O1 as an
entry whose central claim no model-written solver had been asked to test. That is no
longer true of R1: the pipeline wrote a control variate, reached the composition, and
placed it 7.8x below my rung and 60.6x above `cv-auto`. The ladder is confirmed by code I
did not write. N1's and O1's prediction 7 remain untested for their own entries.

**What it does not establish.** The manual arm was never run, so every figure above is
against `naked-best3`, the weaker of the two conventions. At 59,652.857x a reversal is not
credible, but it is unmeasured. And the `constant` hazard again did not fire: the
formulator logged it as ambiguity **R34** — "harness-side two-count gate with no kernel
key" — and carried it as a MUST, every plan ran its own 400k/100k pair, and the kernel
checked none of it. **Sixth entry running with that reading, and still no firing on a
model-written solver.**

## 8. Corrections an author must not inherit

Nine claims in the existing record are wrong or overstated. They are corrected here and in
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

**8.6 — The author's deepest rung is not the ceiling, and on P1 it was short by 642x.**
§8.3 already said a reference estimator you *build* as the ceiling is not one; P1 sharpens
it into a procedure. `c0-manual/rep3` beat the deepest published rung by 11.1x by composing
three removals with an exponential control variate whose moments it supplied in closed
form. Three rungs written *after* the screen to match it then showed the published ladder
had understated the achievable floor by **642.209x (16/16)**, that the layer swap `rep3`
chose was **free** (1.063x, p = 0.804), and that the control variate the entry's threshold
was built to stop is worth 2.529x as a bypass and **106.650x composed** — so the threshold
holds a *position*, not a mechanism. **Write the rung your solvers actually hit, after the
screen, and before you publish any margin against the ladder.** Batch 8 set the precedent
with `r2a-countonly` and found a composition one level below the designed one; P1 found a
whole ceiling. The cost of skipping it is a headline measured against a reference nobody
should have treated as a limit.

A corollary the corpus should carry: **a rung whose seed spread is ~1 is not a Monte Carlo
estimator.** `r11-four-cv` varies by max/min = 1.02 across 16 seeds where every genuine
sampling rung spans 3.5x–412x. That is the signature of a control variate with exactly
known moments having driven the sampling error below the quadrature error — legal, far more
accurate than the deliberate `constant` hazard, and separated from it only by the two-count
gate.

---

**8.7 — "A looser functional gate costs nothing."** Written in `win-candidates-10/BUILD.md`
§7 and believed throughout batches 5–10, on the sound reasoning that these entries are scored
on an error *ratio*, so a loose gate only avoids failing correct solvers. It is **false**, and
P1 measured the price. The ranker's accuracy component is
`min(1, log10(gate/err) / FUNCTIONAL_DECADES)` with `FUNCTIONAL_DECADES = 2.0`, so it
**saturates at `gate / 100`** — a property of the gate alone. At P1's 0.12 the saturation
point is 1.200e-03, all three plans were inside it (the worst by 1.0089x), every accuracy
score read exactly 1.000, a 3,215x spread on the graded quantity went unseen, and the ranker
shipped the worst plan at a measured regret of **2753.151x**. At 0.10 or at the 0.08 its four
sibling entries used, the component separates them and the best plan ships.

Two consequences an author should act on:

- **Check `gate / 100` against the error the *best* plan is expected to reach**, not only
  `gate` against the worst correct naive solver. Those two calibrations pull in opposite
  directions and the corpus had only ever done the second.
- **A gate is not only a pass/fail threshold; it is the scale on which plans are ranked.**
  Loosening it to protect correct solvers blinds the selector to good ones, and the harness
  gives no warning when it happens — on P1 the conductor had to diagnose it in prose.

The 12% gate is deliberately **left in place** on P1, because both of its columns were
measured against it and changing it now would break the head-to-head. It is recorded as a
value not to copy, in the same spirit as §11 of that `BUILD.md`.

**Narrowed by R1, 2026-12-28 (§7.15.2).** R1 pre-registered that its own 0.9% gate would
reproduce this defect — `gate/100 = 9.000e-05`, and the whole interesting part of its ladder
sits below that line — and **it did not**. The accuracy component read 1.0000 / 0.9702 /
0.4228 and the ranker shipped the best plan with zero regret. The reason is that only *one*
plan was past the line: plans 2 and 3 were worse than `gate/100`, so they fell on the
measurable side. **The correct rule is therefore about the pool, not the gate alone:
saturation destroys selection when the whole pool is inside `gate/100`, and a pool that
straddles the line still ranks correctly.** Both halves of the first consequence above still
hold — but an author cannot predict the defect from the gate without also predicting where
the *pool* will land, which is the thing a gate is calibrated before knowing.

Two measurements from that run sharpen it rather than soften it. The margin the index saw
between the winner and the runner-up was **0.0143** against a true paired gap of
**15715.644x**, and the runner-up needed a self-report only **1.147x** smaller to tie at
1.000 — after which `consistency` favoured it (0.3822 vs 0.3683) and the ranker would have
shipped it. Zero regret on R1 is one factor of 1.147 from the largest ranking defect in the
corpus, and that is luck, not calibration.

**8.8 — "Only the first of V1's four steps is one the manual names, and it is worth 1.4x."**
V1's own `challenge` text, and the reading of the estimator axis built on it. Probe B (§7.12)
measures a **parallel ladder made entirely of manual-named levers** running beside the
authored one. At 48 paired seeds on V1: the manual's conditional-MC rule 0b is worth
**1.195x and is unresolved** (28/48, p = 0.312) where the entry states 1.4x; a cubic control
variate on top of it — also manual-named, and not one of the four authored steps — is worth a
resolved **18.971x** (45/48, p = 0.00000); the two together reach **22.674x** (46/48) of the
full authored ladder's **39.165x** (46/48). So the manual's reach on V1 is about **13x larger
than the entry claims**, not because the authored ladder is short (§8.6) but because a second
ladder exists that the authoring never enumerated.

**The follow-up of 2026-12-28 takes this further than "parallel": the manual-named ladder
goes PAST the authored one.** Composed with the entry's own enumeration rather than used
instead of it, a per-stratum cubic control variate off the exact per-count moments is a
resolved **18.506x beyond** the deepest authored rung at V1 (48/48, p = 0.00000) and
**21.270x** at V5 — and the variant that enumerates and weights but drops the stratified
sampling altogether, replacing the entry's hardest step with the manual's own lever, still
beats the fully worked rung by **9.295x** and **22.156x**. So the sentence being corrected is
not merely incomplete about *how much* of the ladder the manual reaches; the manual-named
repertoire reaches **further than the ladder's top**, at both intensities. The authored
ceiling is not the ceiling — the third time this corpus has found that about an entry of its
own (§8.6, and wc6's pipeline beating my reference by 10.5x), and the first time on V1 and V5.

Two things this does not do. It does not move V1's published win, which was measured
end-to-end against a model-written baseline rather than against this ladder. And V1's
`challenge` text is **deliberately left unchanged**, for the same reason P1's 12% gate is:
both of its columns were measured against that text, and editing it now would break the
head-to-head. The correction lives here.

Also recorded: V1's published `35.7x` for the full ladder reproduces at **39.165x** in this
independent reimplementation, on a different seed set and under a different reduction, which
is the check that made the rest of the probe believable.

**8.9 — "A smooth payoff does not produce a bypassable entry; it produces an unbuildable
one", and the `1e-7` truth floor it rests on.** Probe B's own §1 reading 2, and the
sentence that closed this family for a week. The floor was **declared, never measured**.
Measured on 2026-12-28 against an independent Gil-Pelaez inversion through the
variance-inflation identity, probe B's truths are good to **8.0e-15–6.3e-14 at V5's
intensity and 1.8e-15–1.8e-13 at V1's** — about **ten million times** better than
declared, at both intensities and across the whole sharpness dial. Every cell probe B
marked void with a † is a real measurement, and the entry the reading declared
impossible is `sde_jump_series_probit` (§7.15).

What survives is the *shape* of the constraint with its reason replaced. The smooth end
of the family really is ungradable — at `sharp = 0.5` the implementable rule reaches
1e-14 — but the wall is **double precision**, not "a truth engine more accurate than the
family can support". That is a harder wall standing seven decades further out, so the
two requirements the reading said "pull against each other" in fact collide only in the
last two notches of the dial.

Two consequences an author must carry forward. **A conservative floor is the dangerous
kind of error**: an overstated resolution looks like caution rather than a mistake, so
nothing prompts anyone to check it, and it silently deletes measurements. And probe B's
§8.4 — "a bias diagnostic inverts below the truth floor" — had its *application*
backwards for the same reason: a mean signed error of 1.7e-12 against a reference good
to 1.8e-15 is a thousand times the reference's own error, so it was the estimator's bias
after all. The general mechanism is real; it begins below about 1e-14, and no cell in
either sweep is there.

---

## 9. The limits of all of this

**n = 12.** R1 (§7.15, §7.15.1, §7.15.2) now has both columns and enters every tally below. The
win-candidates table carries an Opus comparison on **20 distinct entries** (21 rows, C2 twice)
and eleven of them win; the notable-hardened suite contributes **8 usable head-to-heads** of which
H08 is the only win. Against those same arms
sit six entries that lose a resolved comparison — W10 at 0.118x and G02 at 0.318x lose to
the *median*, not just the oracle, and C1, W15, G01 and G03 lose to best-of-3. On the
best-of-3 axis the corpus tally is **10 entries won against 6 lost** (11 winning rows, C2
counted twice), the rest unresolved — and **three of the ten, M1, O1 and P1, do not survive
the manual arm's best-of-three** (0.545x, 0.750x and **0.024x**), which the table's naked
convention does not show. **Two more, Q1 and R1, have no manual arm at all**: R1's
59652.857x — the largest best-of-3 margin in the corpus — and Q1's 469.824x were both
measured against the naked arm only, because those columns were run on the user's instruction
without the manual reps, so nothing says which of those two outcomes they would have had.
At 59,652.857x a reversal is not credible; at 469.824x it is less obviously not. P1's is the
only *resolved* loss of the three (0/16, p = 0.00003)
and it is a ranking result: two of its three plans beat that reduction, by 66.408x and
4.844x, and the ranker shipped neither (§7.11.2, §8.7).

**The entry built to be a falsification instead produced the corpus's largest win, and that
is the sharpest limit in this section.** R1 was the corpus's only pre-registered negative:
V5's process with the payoff smoothed, authored so that a far better estimator than the
author's own deepest rung was known and measured before either column ran. The pipeline
rebuilt that estimator unaided and beat the baseline by 227400.205x. So after twelve batches
the corpus still contains **no deliberate falsification of its own class that came back
negative** — probe B was built to be one and confirmed, R1 was built to be one and produced
the largest win on record. **Twelve wins and no successful negative** is the shape of a result
set that has not yet been attacked hard enough, and that stands whatever the margins say.

> **A count correction, found 2026-12-27.** This paragraph and
> `win-candidates-all/README.md` both said "23 rows, 22 distinct entries". `paired_all.py`
> produces **19 comparison rows over 18 distinct entries** in the main table (the other 12
> comparison rows in its output are the Sonnet table, and 8 of the 27 main rows carry no
> Opus comparison at all). The win counts and every published margin were unaffected — only
> the denominator was wrong, and it was wrong in the direction that understated the hit
> rate. It is corrected in both places. This is the second transcription error found in the
> census in two sessions; the first was O1's row missing entirely.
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
**Tested 2026-12-27 and 2026-12-28 at $0, and it resolves in three parts rather than one —
see [`smooth-payoff-bypass/`](smooth-payoff-bypass/README.md) and §7.12.** *As a replacement
for the lever*, NOT supported at V1: 0.579x against the pre-registered cubic (p = 0.029),
0.638x against the best oracle degree (p = 0.0055), 0.091x against the only rule a solver
could run, all resolved losses for the bypass. *But supported at V5*, the same process at
five times the intensity, where the cubic ties the deepest authored rung and degree 5 beats
it by **2.610x (34/48, p = 0.0055)** — `CV(g)` on the identical payoff falls 8.19 → 2.77 with
the intensity, so an entry's intensity moves it across most of the sweep's range and the V1
reading does not generalise even inside its own family. *As a composition with the lever
rather than a replacement for it*, supported everywhere and by a wide margin: a per-stratum
control variate off the exact per-count moments is a further **18.506x** past V1's deepest
authored rung (48/48, p = 0.00000) and **21.270x** past V5's, unanimous on all ten cells that
clear the truth floor, which says both entry texts understate the estimator axis by about an
order of magnitude. *As a reachable route*, blocked at both intensities — the out-of-sample
degree rule is a resolved loss (0.091x, 0.339x) because the failure past the good degree is a
bias in the estimated coefficients and no variance-based rule can see a bias. **None of it
moves a published win**: every win is measured against a model-written baseline, and all of
this is measured against my own reference rung, which no model has been asked to beat.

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

**P1 (§7.11) adds a cap the corpus did not have — on the layers an entry leaves *sampled*,
and on nothing else.** Composition depth is the only shape property still standing, and P1
measures what it can be worth: the removal gain is `sqrt(prod(1+v_k)/w)`, bounded by
`sqrt(prod(1+v_k)) <= gate*sqrt(N)/CV_payoff`, which is **~87x for a flat ladder** and
~1065x for P1's unequal one. (The first published figure, 15x, was wrong by about 6x and is
corrected in §7.11.) **Two corrections, both from the $0 cap check in
[`smooth-payoff-bypass`](smooth-payoff-bypass/README.md) §12, and both to how this bullet
first read.** The 87x is *P1's* number, not the corpus's: the cap is `slack/sqrt(w)` for
`slack = gate/err_naive`, and V1 and V5 — sitting 3.2–3.5x closer to their gates — cap at
**4.70x and 5.24x**. And the exemption is wider than "control variates": V1's enumeration
alone is **33.63x, already 7.2x past V1's own ceiling**, because enumerating a discrete
latent is an exact integration that leaves no sampled share. The cap applies to what is
still sampled; it says nothing about what has been integrated or projected exactly. Every large margin in §1 therefore comes from an **unequal last
layer** — L1's exact lognormal conditional, N1's depth-3 step, C2's stratified floor — and
not from depth as such. Depth is what makes a margin *hard to reach in one shot*; it is not
what makes it large. Those are two different design goals and the corpus had been treating
them as one.

**P1's column then found the limit of that reframing: an exact-moment control variate is
not a layer and is not capped.** `r11-four-cv` sits 642x past the deepest removal rung with
a seed spread of 1.02 — a quadrature floor, not a Monte Carlo error. So the honest statement
is narrower than "depth sets the ceiling": **what you still sample is capped, what you
integrate or project exactly is not**, and the only thing keeping such an estimator inside the benchmark
at all is the two-count `constant` gate.

**That question is now half-answered, and the answer is "feature".** Q1 (§7.13) was built with
a solver whose only job is to trip the gate — both latents integrated, correct to 4.31e-16,
seed-invariant across all 16 seeds — and `verify._sde_functional_levels` returns
**REFUSED: hinge**. It had never been *observed* to fire across 30 one-shot draws and 15 plans,
and it had never been *tested*. It also does not over-fire: an estimator eight orders of
magnitude better than Q1's designed rung passes it. What remains open is only whether relying
on it is sound *design*, and Q1 answers that half differently — it makes the deterministic
route **inaccurate** as well as refused (dropping its residual shock biases the functional by
3.982e-03, capping that route at 1.57x over naive and leaving it 36.1x worse than the deepest
designed rung), so the gate is a second line of defence there rather than the only one. On P1
the deterministic route was 55x *better* than the deepest sampling rung and the gate was all
that stood in its way.

**P1's headline was untested after the screen, and its pipeline column closed that.** The
all-or-nothing claim — four layers worth 0.90x–1.35x each, 65.8x composed — rested on my own
reference rungs after six one-shot draws, none of which landed in the interior
(`c0-manual/rep3` jumped past it). The shipped plan landed at 2.451e-03 ×gate, **between**
`r8-four` and `r9-three-nrm`, and from there beat `r7-three` by 3.846x (14/16, p = 0.00418)
while taking **no layers at all** — so the interior was finally visited, and what it showed
is that the bypass §5 of the entry had already conceded is worth more than three composed
layers. N1's and O1's prediction 7 are still untested for their own entries; P1's is not.
**R1's one-shot column joined N1's and O1's in that category, and its pipeline column took
it back out.** 0 of 3 naked draws wrote a control variate of any degree, so after the screen
the entry's central claim — the swept rule 82.123x past V5's deepest authored rung, the
composed rule 38,948x past it — rested entirely on my own reference rungs. The pipeline then
wrote one, reached the composition, and placed it a resolved 7.823x below my rung and 60.627x
above `cv-auto` (§7.15.2), so the ladder is now confirmed by code I did not write. **N1's and
O1's prediction 7 remain untested for their own entries.**
Prediction 7 of P1 is likewise now falsified by plan 1 (1.677e-07, below
`hazard-quadrature`'s 1.733e-06) rather than only by my own rung. **A ladder whose interior
nobody visits is a measurement of the author, not of the model** — the lesson stands; P1 is
the first entry of the three to escape it.

**The largest single finding of P1's column is not about estimators at all.** Two of three
plans beat the hardest baseline, by 66.408x and 4.844x, and the ranker shipped the third,
which loses to it by 41.5x: a paired regret of **2753.151x, 16/16**, against a previous
record of 185x. The cause is a gate I chose for an unrelated reason — the accuracy component
saturates at `gate / 100`, P1's 0.12 put that at 1.200e-03, and all three plans were inside
it. See §7.11.2 and §8.7. For this document the consequence is specific: **§3's claim that
the pipeline can select among its own plans without ground truth is bounded by whether the
index can see the quantity the problem is scored on**, and on a sufficiently loose functional
gate it cannot. Three of the previous four hinge-graded entries escaped this only because at
least one plan in each pool sat outside the saturation point.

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
- [`quadrature-resistance/README.md`](quadrature-resistance/README.md) — §7.14, the Q2
  proposal measured at $0 and refuted; `probes/feasibility.py` / `.json`
- [`win-candidates-12/BUILD.md`](win-candidates-12/BUILD.md),
  [`README.md`](win-candidates-12/README.md) — §7.15, §7.15.1 and §7.15.2, R1, the pre-registered
  negative; `probes/authorability.py` (the check that overturned probe B's truth floor and
  §8.9), `probes/gate.py`, `solvers/mk.py`, `ref_seed_study.py`, `oneshot_wc12.json`,
  `solvers/opus/` (three archived draws and the shared brief), `fnl_seed_study.py`,
  `headroom.py`, `pipeline_wc12.json` + `.REPORT.md`, `archive_pipeline.py`,
  `solvers/pipeline/` (all three plans and the conductor's `STATE.md` / `REPORT.md`),
  `fnl_seed_study_pipeline.py`
- [`paper-results-review.md`](paper-results-review.md) — what may and may not be claimed
- `references/sde_manual.md` — the baseline's knowledge arm; lever coverage re-verified
  2026-12-25
