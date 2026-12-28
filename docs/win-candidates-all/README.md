# The authoring programme, all 27 entries, seed-resolved (2026-12-28)

Every entry authored across the eleven `win-candidates` batches, in one table. Built by
`paired_all.py` from the recorded seed studies only — it computes nothing new and
reproduces each batch's own published headline exactly (D04 = 2.409x 13/16, D01 =
1.358x, D02 = 0.809x, C2 rep1 = 96.4x / 48.2x, C2 rep2 = 126.4x / 63.2x).

## Method, and why it is not a ratio of medians

Both sides were re-graded at the **same 16 seeds** (`verify.seed_study_seeds`,
1000..1015), so every comparison is **paired seed by seed** and the shared
Monte-Carlo noise cancels. The reported ratio is the **geometric mean of the 16
per-seed ratios** (baseline / pipeline; >1 favours the pipeline), with a two-sided
sign test over which side won each seed. A ratio of medians is not the same number
and does not reproduce the record — on D04 it gives 1.70x where the paired
reduction gives 2.409x.

Baselines are reduced across their three recorded draws **per seed**, two ways:
`median3` (what a user who draws three times and takes the median gets) and `best3`
(an oracle a one-shot cannot run, because picking it needs the answer).

Every cell is the same metric: **the worst graded quantity as a fraction of its own
declared gate.** Lower is more accurate. This is `verify.moment_frac_tol` on
moment-graded entries, the functional error over `functional_tol` on functional
entries, and the strong error over `pathwise_tol` on the four pathwise entries.

## The table

`✔` = pipeline wins the sign test at p<0.05. `✗` = the baseline wins it.

| id | slug | pipeline | Opus med3 | Opus best3 | Sonnet med3 | Sonnet best3 | vs Opus med3 | vs Opus best3 |
|---|---|---|---|---|---|---|---|---|
| W02 | `sde_engel_chain` | 0.7558 | 0.7539 | 0.7539 | 0.7539 | 0.7539 | 1.00x | 1.00x |
| W03 | `sde_verhulst_logistic` | 0.5129 | 0.5129 | 0.5129 | 0.5129 | 0.5129 | 1.00x | 1.00x |
| W04 | `sde_gompertz_stiff_log` | 0.4884 | 0.4879 | 0.4879 | 0.4879 | 0.4879 | 1.00x | 1.00x |
| W05 | `sde_dufresne_functional` | 0.1729 | 0.1729 | 0.1717 | 0.1729 | 0.1717 | 1.00x | 0.99x |
| W08 | `sde_double_barrier_monitoring` | 0.0416 | 0.0867 | 0.0478 | 0.0867 | 0.0478 | 1.565x 9/16 | 0.985x 7/16 |
| W09 | `sde_reflected_bm_local_time` | — | — | — | — | — | never pipeline-run | — |
| W10 | `sde_cir_integrated_bond` | 0.1056 | 0.0078 | 0.0061 | 0.0417 | 0.0068 | **0.118x 1/16 ✗** | **0.053x 1/16 ✗** |
| W15 | `sde_hawkes_near_critical` | 0.0511 | 0.0666 | 0.0260 | 0.1182 | 0.0264 | 1.518x 12/16 | **0.553x 2/16 ✗** |
| W16 | `sde_besq_absorption` | — | — | — | — | — | never pipeline-run | — |
| C1 | `sde_delay_additive_noninteger` | 0.2621 | 0.2621 | 0.1898 | 0.2621 | 0.0000 | 1.000x 4/16 | **0.544x 0/16 ✗** |
| **C2** rep1 | `sde_fractional_gbm_young` | 0.0021 | 0.2067 | 0.0993 | 0.1273 | 0.0931 | **96.408x 16/16 ✔** | **48.191x 16/16 ✔** |
| **C2** rep2 | `sde_fractional_gbm_young` | 0.0014 | 0.2067 | 0.0993 | 0.1273 | 0.0931 | **126.358x 16/16 ✔** | **63.162x 16/16 ✔** |
| G01 | `sde_arrhenius_stiff` | 0.0864 | 0.0620 | 0.0258 | 0.1189 | 0.0378 | 0.752x 7/16 | **0.347x 2/16 ✗** |
| G02 | `sde_monostable_cubic_stiff` | 0.1345 | 0.0691 | 0.0691 | 0.2615 | 0.0588 | **0.318x 1/16 ✗** | **0.318x 1/16 ✗** |
| G03 | `sde_localised_stiff_rational` | 0.0867 | 0.0364 | 0.0311 | 0.0940 | 0.0510 | 0.681x 6/16 | **0.387x 3/16 ✗** |
| D01 | `sde_divergence_form_generator` | 0.0474 | 0.0668 | 0.0217 | 0.0353 | 0.0314 | 1.358x 12/16 | 0.570x 4/16 |
| D02 | `sde_stratonovich_specified` | 0.0381 | 0.0306 | 0.0286 | 0.0734 | 0.0389 | 0.809x 7/16 | 0.679x 6/16 |
| D03 | `sde_flux_form_fokker_planck` | 0.0222 | — | — | — | — | no baseline screen | — |
| **D04** | `sde_lamperti_route_control` | 0.0432 | 0.0887 | 0.0429 | 0.0550 | 0.0320 | **2.409x 13/16 ✔** | 1.255x 8/16 |
| U2 | `sde_jump_series_subfloor` | not run | 0.1595 | 0.0458 | — | — | withdrawn | — |
| **V1** | `sde_jump_series_moderate` | 0.0022 | 0.1209 | 0.0386 | — | — | **65.539x 16/16 ✔** | **21.053x 15/16 ✔** |
| **V5** | `sde_jump_series_common` | 0.0050 | 0.1404 | 0.0408 | — | — | **32.682x 16/16 ✔** | **8.260x 16/16 ✔** |
| **L1** | `sde_vol_mixture_quarters` | 0.0000 | 0.0056 | 0.0019 | — | — | **841.892x 16/16 ✔** | **205.993x 16/16 ✔** |
| **M1** | `sde_variance_damped_call` | 0.0006 | 0.0056 | 0.0056 | — | — | **10.102x 16/16 ✔** | **10.101x 16/16 ✔** |
| **N1** | `sde_jump_damped_call` | 0.0001 | 0.0457 | 0.0151 | — | — | **870.861x 16/16 ✔** | **280.848x 16/16 ✔** |
| **O1** | `sde_lattice_vol_call` | 0.0001 | 0.0120 | 0.0120 | — | — | **142.314x 16/16 ✔** | **142.241x 16/16 ✔** |
| **P1** | `sde_shock_cascade_call` | 0.0025 | 0.0477 | 0.0191 | — | — | **19.555x 16/16 ✔** | **7.510x 15/16 ✔** |
| **Q1** | `sde_regime_corridor_call` | 0.0000 | 0.0217 | 0.0207 | — | — | **694.630x 16/16 ✔** | **469.824x 16/16 ✔** |
| **R1** | `sde_jump_series_probit` | 0.0000 | 0.1043 | 0.0287 | — | — | **227400.205x 16/16 ✔** | **59652.857x 16/16 ✔** |

**R1 is the largest margin in this table by two orders of magnitude, and it is the one entry
whose author registered a NON-win before spending anything.** Both columns are run. The
prediction was wrong, and the way it was wrong is the finding: the pipeline rebuilt the
entry's own deepest construction unaided — the variance-inflation identity, the exact-weight
Poisson enumeration, a per-count polynomial control variate off exact rational moments, and
a per-count out-of-sample degree sweep — and still landed a **resolved 7.823x short of it**
(15/16, p = 0.00052), while beating the implementable bypass `cv-auto` by 60.627x. Ranker
regret was **zero**. Its process is V5's verbatim with the payoff smoothed to a probit, and its
harness-graded ladder puts an implementable control-variate rule **82.123x** past V5's
deepest authored rung (15/16, p = 0.00052) and the same rule *composed* with that rung
**38948.424x** past it (16/16, p = 0.00003) — while the fixed cubic a model has actually been
observed to write is a resolved **loss** at 0.358x. So R1 measures *reach*, not optimality,
and `docs/win-candidates-12/BUILD.md` registers eight predictions before either column runs.
Whatever it returns, the figure above already says something about this table: **V5's
published 32.682x was never a claim about what was reachable**, and the gap between the two
had never been measured until now.

**R1's baseline cells are three naked draws, not six**, run that way at the user's
instruction, and two of the three are the same estimator twice — bitwise identical at all 16
seeds — so `naked-med3` (0.1043) *is* that duplicated draw at every seed and `naked-best3`
(0.0287) is the only cell that sees the third. All three draws derived the
variance-inflation identity and **none wrote a control variate**, so the column sits
statistically at the one lever the manual names and leaves **983.93x** to the implementable
bypass (16/16) and 466,650x to the composed one. A pipeline win here will be measured against
that, which is the weaker of the corpus's two baseline conventions: M1's 10.102x, O1's
142.314x and P1's 19.555x all survived the naked arm and then died, or inverted, against
`manual-best3`.

**R1's 59652.857x is the largest best-of-3 margin in the table and Q1's 469.824x is the
second**, ahead of N1's 280.848x — and both come from **three** baseline units, not six. That column was run on the naked arm only, at
the user's instruction, so no `c0-manual` rows exist for this entry and `naked-best3` is the
strongest baseline it has. That is the **weaker** of the two conventions this table carries:
M1's 10.102x and O1's 142.314x both survived the naked arm and died against `manual-best3`
(0.545x and 0.750x), and P1's win inverted outright to 0.024x. Nothing says which of those Q1
would have done, and the row should be read with that missing column named.

What the one-shot column did: **0 of 3 draws built the law of the occupation time** and 0 of 3
wrote a control variate of any kind. All three condition on `tau` after simulating the chain's
sojourns exactly; two then integrate the residual shock out by Gauss–Legendre, a step the
paired ladder measures at 0.741x (6/16, p = 0.455) — nothing. Against the entry's designed
rung the column leaves **25.488x** on `naked-med3` (15/16, p = 0.00052) and **17.239x** on
`naked-best3` (14/16, p = 0.00418), where M1 and N1 left 3.49x and 10.62x at the same point.

What the pipeline did: shipped the **pool best** (zero ranker regret, the fourth time in this
table) — a randomised quadrature over the occupation-time law with an **antithetic** corridor
draw, which beat the author's deepest published rung `r2-exact-tau` by 27.254x (15/16,
p = 0.00052). The other two plans bracket the baseline: one ties it (1.174x / 0.794x, both
unresolved) and one loses to it (0.269x, 3/16, p = 0.021). Three rungs written after that
column decompose the 27x: the antithetic draw alone is 14.367x, swapping which latent is
sampled is a resolved **loss** at 0.803x, and the two together 35.111x — so the authored
ladder was short by a textbook variance reduction, in the direction that flatters the pipeline.

Q1's own reference ladder is harness-graded and published in
[`../win-candidates-11/README.md`](../win-candidates-11/README.md): the moment-only bypass
is unresolved at 1.130x (p = 0.455) and 1.765x (p = 0.077) while integrating the occupation
time against its own law is a resolved **18.878x** over the same conditional Monte Carlo and
**73.050x** over direct averaging. Those are reference-against-reference figures, not a
head-to-head, and they belong to the entry rather than to this census.

Sonnet ratios, same reduction, for the entries that have them:

| id | vs Sonnet med3 | vs Sonnet best3 |
|---|---|---|
| W08 | 1.565x 9/16 | 0.985x 7/16 |
| W10 | **0.389x 2/16 ✗** | **0.077x 1/16 ✗** |
| W15 | 2.031x 10/16 | 0.543x 5/16 |
| C1 | **1.000x 0/16 ✗** | **0.000x 0/16 ✗** |
| C2 rep1 / rep2 | **63.793x ✔** / **83.611x ✔** | **43.858x ✔** / **57.483x ✔** |
| G01 | 1.442x 12/16 | **0.418x 3/16 ✗** |
| G02 | **1.624x 15/16 ✔** | **0.370x 2/16 ✗** |
| G03 | 1.518x 10/16 | 0.708x 5/16 |
| D01 | 0.779x 7/16 | 0.645x 4/16 |
| D02 | 1.936x 11/16 | 0.916x 6/16 |
| D04 | 1.372x 10/16 | 0.676x 4/16 |

## What the table says

**Eleven resolved wins against Opus: C2, D04, V1, V5, L1, M1, N1, O1, P1, Q1 and R1.** Of
the **21 comparison rows** (C2 counted twice; **20 distinct entries**), eleven entries clear
the sign test in the pipeline's favour. R1 does it at **227400.205x** on 16/16 seeds — two
orders of magnitude past anything before it, and from the one entry whose author registered a
non-win; N1 at 870.861x on 16/16; L1 at 841.892x; Q1 at 694.630x on 16/16; O1 at 142.314x on
16/16; C2 at 96–126x
on 16/16; V1 at 65.5x and V5 at 32.7x, both 16/16, p=0.00003; P1 at 19.555x on 16/16;
M1 at 10.102x on 16/16; D04 at 2.409x on 13/16.

> **Count corrected 2026-12-27, updated 2026-12-28.** This paragraph said "23 entries … 23
> rows … 22 distinct entries". `paired_all.py` produces **20 comparison rows over 19 distinct
> entries** in the main table — its other 12 comparison rows are the Sonnet table below, and 8
> of the 27 main rows (W02–W05, W09, W16, D03, U2) carry no Opus comparison. No margin or win
> count was affected; the denominator was simply too large. The counts here moved from 19/18
> to 20/19 when Q1's pipeline column ran on 2026-12-28, and to **21/20** when R1's ran the
> same day.

**Ten of the eleven also beat Opus's best of three** — R1 (**59652.857x**, 16/16, the largest
on this axis), Q1 (469.824x, 16/16), N1 (280.848x, 16/16), L1 (205.993x, 16/16), O1
(142.241x, 16/16), C2 (48–63x), V1 (21.053x, 15/16, p=0.00052), M1 (10.101x, 16/16), V5
(8.260x, 16/16) and P1 (7.510x, 15/16, p=0.00052). D04 does not (1.255x, 8/16, p=1.00).
Until batch 5, C2 was the only entry in 21 to clear that bar.

**R1 and Q1 lead that axis on three baseline units rather than six**, because both one-shot
columns were run on the naked arm only; see the note under the table. The three entries whose naked-arm wins
died against the manual arm are the reason that matters.

**M1's win carries a qualification the table cannot show, and it is the important one.**
Every cell here reduces over the *naked* arm, for comparability across the 18 compared entries.
On M1 that is the weaker arm, and against the **manual** arm's best-of-three the
pipeline is **0.545x at 6/16, p = 0.45 — not a win**. The cause is a single one-shot
draw that reached the same two-latent lever the pipeline shipped and implemented it
better. So M1 is the first resolved win in the corpus whose margin does not survive the
strongest baseline reduction, and `win-candidates-7/headroom.py` reports all four
reductions for exactly that reason.

**N1 does not repeat M1's failure, and that is the point of the batch.** It carries the
same qualification structurally — the naked arm is again the weaker one, by 2.7x, since
the only draw of six that went past plain conditional MC is in the manual arm — but the
margin survives there: **90.672x against the `manual` best-of-three, 16/16,
p = 0.00003**, alongside 425.057x against the manual median. All four reductions are in
`win-candidates-8/headroom.json`. V1 (50.5x), V5 (28.9x), L1 (621.700x) and N1 all
survive it.

**O1 repeats M1's failure, and it was pre-registered.** O1's naked cells read 142.314x /
142.241x and its `manual-med3` cell 18.964x, all 16/16 — but against **`manual-best3` it
is 0.750x, 6/16, p = 0.455, a tie**. The cause is sharper than M1's: *two* of six draws
reached the entry's designed reduction and one reached the author's **top rung**, which no
one-shot column had done before in this corpus. The shipped plan then composed three exact
variance means where the authored top rungs each composed two, and landed statistically at
both of them *and* at that draw. So **M1 and O1 are the two wins whose margins die against
the strongest baseline**, and in O1's case the entry's own `BUILD.md` §10 named that
outcome before the pipeline ran. All four reductions are in
`win-candidates-9/headroom.json`.

**P1 fails against `manual-best3` too, and it is the first to fail *resolvedly* — but for a
different reason from M1's and O1's.** Its naked cells read 19.555x / 7.510x and
`manual-med3` 9.184x, all 16/16; against **`manual-best3` it is 0.024x, 0/16, p = 0.00003**,
a resolved loss where M1 and O1 were ties. The cause is **not** that the baseline matched the
pipeline's estimator. Two of P1's three plans beat `manual-best3` outright — by **66.408x**
and **4.844x**, both 16/16, p = 0.00003 — and the **ranker shipped the third**, which is the
only one that loses. Paired ranker regret **2753.151x, 16/16**, against a previous corpus
record of 185x (G03). The mechanism is the accuracy component saturating at `gate / 100`:
P1's gate of 0.12 put that at 1.200e-03, all three plans were inside it, all three scored
exactly 1.000, and a 3,215x spread on the graded hinge was invisible to the index. So the
honest reading of P1's row is that **the pipeline's solvers cleared the hardest baseline and
its selector could not tell which plan had done it.** All four reductions are in
`win-candidates-10/headroom.json`; the mechanism is in `win-candidates-10/BUILD.md` §12 and
`why-the-pipeline-wins.md` §8.7.

**Seven of the eight wins are estimator-variance entries on an exactly-samplable law,
and they are exactly the seven that beat best-of-3.** C2, V1, V5, L1, M1, N1 and O1 are
those seven.
D04 is not one of them: its own description states there is no closed form for the
transition density, so its `ground_truth_kind: exact` refers to the harness computing
the truth exactly (backward Kolmogorov, 5.2e-07), not to the law being samplable —
its margin is discretisation spread, and it does not clear best-of-3. None of the
seven is a *derivation* entry. The regularity is therefore sharper than a count of
wins: the pipeline clears the oracle baseline where a better **estimator** exists and
is invisible to a solver that does not reach for it, and ties or loses wherever the
only axis is integrating a given SDE correctly. See
[`../why-the-pipeline-wins.md`](../why-the-pipeline-wins.md) §8.1, which records this
correction and the conflation that caused it.

**Six entries lose a resolved comparison to Opus.** Two lose to its *median*: W10
(0.118x / 0.053x) and G02 (0.318x both ways). Four more lose only to its best-of-3:
C1 (0.544x, 0/16), W15 (0.553x), G01 (0.347x) and G03 (0.387x). So on the best-of-3
axis the tally is **7 entries won (C2, V1, V5, L1, M1, N1, O1) against 6 lost**, with the
rest unresolved — and two of the seven, M1 and O1, win only on the naked convention.

**The four pathwise entries are exact ties — 1.00x to four digits.** W02–W05 put the
pipeline and both baselines on the same answer, because the strong-error route on an
exactly-samplable process has one correct program and everybody writes it. These are
not near-misses; they are the clearest statement in the corpus that an entry whose
only axis is "integrate this correctly" cannot discriminate.

**C1 is the 1.000x that matters.** Its baseline and pipeline agree to 12 digits
because both landed on the i.i.d. sampling floor, leaving the entry's measured 783x
of estimator headroom untouched on both sides. C2 is the same construction with the
headroom *taken*. The pair is the programme's cleanest evidence that the win axis is
the estimator, not the integrator.

**Three entries have no comparison.** W09 and W16 were never pipeline-run and D03 was
never screened, so their cells are structurally empty rather than inconclusive.

**O1's row needs its caveat read with it, more than any other.** O1
(`sde_lattice_vol_call`, `win-candidates-9`, 2026-12-27, both columns run) shows
**142.314x / 142.241x** on this table's naked convention. Both are real and both overstate
the entry: **2 of 6 one-shot draws reached its designed reduction and one reached its top
rung**, and that draw is in the *manual* arm, so the naked cells do not see it. Against
`manual-med3` the pipeline wins 18.964x (16/16); against **`manual-best3` it is 0.750x,
6/16, p = 0.455 — a tie**. O1 is the first entry in this corpus whose one-shot column reached
the top of an authored ladder, and the shipped plan composed *three* exact variance means
where the authored top rungs each composed two and still landed statistically at them. Read
the row as "the naked arm leaves 195.64x and the strongest arm leaves 1.03x". See
[`win-candidates-9/README.md`](../win-candidates-9/README.md).

**Why N1's baseline cells understate the one-shot more than any other row.** The
`naked` convention shown here reduces over three naked draws, and on N1 all three
stopped at plain conditional MC (`r1-conditional`). The **only** draw of six that went
further is in the manual arm — `c0-manual/rep3` sums the Poisson count out with its
weights — so the manual best-of-three is 0.00557x of gate against the naked arm's
0.0151x, a 2.7x gap, and it sits statistically **at** the full-jump-layer reference
(1.09x, 9/16, p = 0.804). The table's 280.848x is therefore the optimistic reading;
**90.672x against the manual best-of-three (16/16, p = 0.00003) is the honest one**,
and it is still a resolved win. See `win-candidates-8/headroom.json`.

**Why M1's baseline cell is the weaker arm.** Its naked arm reproduced the authored
`r1-conditional` reference to 1.9e-16 at every seed, while one manual rep integrated the
second latent out by Gauss-Legendre quadrature — leaving the manual median 3.6x better.
The naked convention is kept for comparability; the qualification is stated above.

**L1 is the clearest single case in the table.** Opus's median sits at 0.0056x of that
entry's gate, 79.9x above the reference ceiling measured at the same 16 seeds; the
pipeline landed at 0.0000060x, which is **10.5x past that ceiling** — by an exact-rational
polynomial control variate rather than the stratification the entry was designed around.
Both C1 and L1 went into their columns carrying large measured headroom (783x and 79.9x);
C1 returned 1.000x and L1 returned 841.892x, so headroom alone predicts nothing and the
distinguishing property is whether the residual is analytically removable. See
[win-candidates-6/README.md](../win-candidates-6/README.md).

**P1's comparison cells are empty because its pipeline column is unrun; its baseline cells
are filled.** `P1` (`sde_shock_cascade_call`, `win-candidates-10`, authored 2026-12-27 at $0,
baseline column run the same day for $2.0535) is the §7.4 multi-layer entry: five
independent mean-one shocks, four exact reductions worth 0.90x–1.35x *each* and **65.773x
composed at 16/16**. It is listed so the census cannot quietly drop an authored entry, which
it did once — **O1's row was missing from this table between its batch and this one**, even
though its prose caveat was written. Its numbers were always in `paired_all.py`'s output;
only the transcription was absent.

**P1's naked cells understate the one-shot by more than any other row.** All three naked
draws stopped at plain conditional Monte Carlo (median 0.0477 of gate) while
`c0-manual/rep3` reached 0.0000485 — the naked median is **983x** worse than
`manual-best3`. That draw beat the author's deepest *published* rung by 11.1x (15/16,
p = 0.00052), the first time in the corpus a one-shot has cleared a ceiling rather than
merely reached it, and three rungs written after the screen showed the published ladder had
understated the achievable floor by **642x**.

What P1 contributes to this table is a **cap and its limit**: the removal gain is
`sqrt(prod(1+v_k)/w)`, bounded by the gate at **~87x for a flat ladder** (the 15x first
published here was wrong by about 6x). Every large margin above — 870.861x, 841.892x,
142.314x — therefore comes from an **unequal last layer**, not from depth. But a control
variate with exactly-known moments is not a layer and is not capped: P1's deepest rung sits
642x past its deepest removal with a seed spread of 1.02, which is a quadrature floor rather
than a Monte Carlo error.

P1's second contribution is about the table's *other* axis and arrived with its pipeline
column: **the gate a row is scored against also sets what its ranker can see.** The accuracy
component saturates at `gate / 100`, so an entry whose gate is loose enough to spare every
correct naive solver can be loose enough that every good plan scores an identical 1.000 —
which is what happened here, at a measured cost of 2753.151x. That is the largest ranker
regret in this table by more than an order of magnitude, and it is invisible in P1's row,
because the row reports the shipped plan. See
[win-candidates-10/README.md](../win-candidates-10/README.md).

## Caveats a reader should carry

- **Pooling is approximate.** The entries share seeds, so trials across rows are not
  independent.
- **The pipeline column is its best recorded rep** where more than one exists. Only
  C2 has more than one, and both of its reps are shown.
- **`best3` is not an achievable baseline.** Picking the best of three draws requires
  the answer; it is the oracle bound, reported because the pipeline's selection step
  is the thing it would have to beat.
- **Batch 5 is graded on the functional axis for both sides**
  (`../win-candidates-5/fnl_seed_study.json` and `fnl_seed_study_pipeline.json`); its
  moment axis is passed by everything and carries no information. Its baseline is the
  Opus **naked** arm, the conservative choice — the manual arm gives the pipeline
  50.478x / 28.866x instead.
- **U2 is withdrawn, not lost.** Opus beat the `r3'` reference estimator on it by 13x,
  so there was nothing left to contest and no pipeline column was run.
- **V1 and V5 have no Sonnet column.** Only Opus was screened on batch 5.
