# The authoring programme, all 25 entries, seed-resolved (2026-12-27)

Every entry authored across the nine `win-candidates` batches, in one table. Built by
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

**Eight resolved wins against Opus: C2, D04, V1, V5, L1, M1, N1 and O1.** Of the 23 entries
with an Opus comparison (23 rows, C2 counted twice; 22 distinct entries), eight clear
the sign test in the pipeline's favour. N1 does it at **870.861x** on 16/16 seeds — the
largest in the programme, just past L1's 841.892x; O1 at 142.314x on 16/16; C2 at 96–126x
on 16/16; V1 at 65.5x and V5 at 32.7x, both 16/16, p=0.00003; M1 at 10.102x on 16/16;
D04 at 2.409x on 13/16.

**Seven of the eight also beat Opus's best of three** — N1 (**280.848x**, 16/16, the
largest on this axis too), L1 (205.993x, 16/16), O1 (142.241x, 16/16), C2 (48–63x),
V1 (21.053x, 15/16, p=0.00052), V5 (8.260x, 16/16) and M1 (10.101x, 16/16). D04 does not
(1.255x, 8/16, p=1.00). Until batch 5, C2 was the only entry in 21 to clear that bar.

**M1's win carries a qualification the table cannot show, and it is the important one.**
Every cell here reduces over the *naked* arm, for comparability across the 23 entries.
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
