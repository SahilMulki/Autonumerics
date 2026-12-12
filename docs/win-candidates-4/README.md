# `win-candidates-4` — batch 3, authored and screened (2026-12-05)

Four SDE entries built after `win-candidates-3` died to **internal substepping**: 14 of
18 naked solvers set `h = dt/M` with `M` chosen expressly to remove the stiffness,
because the graded `dt` bounds only the *outer* iteration. `PROPOSAL.md` records the
six candidates considered, the kill screen, and the two pre-checks — read it first;
it was written before any of this was measured.

Own suite so that batch 2's recorded 3-entry screen denominator cannot move.

> **Ids are `D01`-`D04`.** They were authored and screened as `W01`-`W04`, which
> collided with `win-candidates` batch 1's existing `W02`/`W03`/`W04`; the global
> id-uniqueness test caught it after the screen had run. The screen is unaffected --
> `oneshot.py`'s `unit_key` is built from the *slug*, not the id, so no record
> collided -- and the `id` field in the two archived result JSONs was relabelled toz
> match. Nothing numerical moved.

## The design property

Every entry states the process in a form that **fixes it uniquely**, and the
plausible derivation drops one term. A solver that drops it is then a *correct
integrator of the wrong SDE*, so its error is **structural, not a discretisation
error**. That is the property batch 2 lacked, and it was verified directly rather
than argued:

| D01's wrong branch | mean rel err |
|---|---|
| at the forced step `dt = 0.04` | 111.4% |
| with 25 internal substeps (`h = dt/25`) | 114.6% |
| with 200 internal substeps | essentially unchanged |

Refinement does not reach it. It very slightly *worsens*. The same holds for D02
(11.5% → 12.5% at 25 substeps) and D04 (22.5% at `dt`, 20.4% at `dt/8`).

## The four entries

| id | slug | stated as | dropped term | truth (mean, var) |
|---|---|---|---|---|
| D01 | `sde_divergence_form_generator` | generator `Lf = ½(D f')' + (c−γx)f'` | `½D'` | 0.421574389264, 1.331878730792 |
| D02 | `sde_stratonovich_specified` | SDE with `∘ dW` (Stratonovich) | `½σσ'` | 0.606306199989, 0.312141984432 |
| D03 | `sde_flux_form_fokker_planck` | Fokker–Planck in flux form | `½D'` | 0.653094857016, 0.971582478112 |
| D04 | `sde_lamperti_route_control` | ordinary Itô SDE (nothing to derive) | `−½σ'`, self-inflicted | 0.518798789874, 0.380494895300 |

All scalar, `T = 1`, `dt = 0.04`, `num_paths = 400000`, `seed = 42`. Truth is
`_kolmogorov_general` — backward Kolmogorov by Chebyshev collocation and dense
`expm` — at a domain/resolution spread of **2.8e-10 or better** on D01/D03 and
5.2e-07 or better on D02/D04, so the ground truth carries **no Monte-Carlo error**.

D01 and D03 are a matched pair: the same mathematics under two presentations, at
different parameters, with `D` increasing in one and decreasing in the other, and
**gates matched on purpose** — a presentation control whose gates differ is not a
control. D04 is the *route* control: its statement is unambiguous, so plain
Euler-Maruyama passes, and a failure there measures whether the sophisticated route
is punished rather than whether the mathematics is hard.

## Branch table — verified through the real sandboxed verifier

`reference-solvers/` holds the twelve solvers. Each was run through
`benchmark/verify.py --slug <slug> --plan-dir <dir>`, i.e. the same sandboxed path
`oneshot.py` and `run.py` grade on, not a standalone reimplementation. Relative
error of (mean, variance); gates in the header.

| scheme | D01 (10%/8%) | D02 (5%/10%) | D03 (10%/8%) | D04 (5%/12%) |
|---|---|---|---|---|
| correct coefficients, Euler-Maruyama | **PASS** 3.16 / 2.78 | **PASS** 1.11 / 5.54 | **PASS** 0.94 / 2.32 | **PASS** 1.05 / 5.75 |
| Heun / predictor-corrector | FAIL 55.76 / **0.72** | **PASS** 0.32 / 0.30 | FAIL 26.51 / 12.68 | FAIL 20.13 / 41.81 |
| drops the derived term | FAIL 111.85 / 11.80 | FAIL 11.66 / 16.25 | FAIL 44.40 / 24.35 | — |
| Lamperti without `−½σ'` | — | — | — | FAIL 22.20 / 51.28 |

Three findings in that table, none of them designed in:

1. **Heun fails three of the four entries.** Heun is Stratonovich-consistent, so on
   an Itô-specified process it adds a spurious `+½σσ'`. On D01 that is `+¼D'`; on
   D04 it is `+½s0²x`, which is *the same error as the botched Lamperti transform* —
   which is why their numbers nearly coincide (20.13/41.81 against 22.20/51.28). On
   D02, where the equation really is Stratonovich, Heun is the **most accurate
   branch measured** (0.32% / 0.30%) because it needs no conversion at all. The same
   scheme is the best branch on one entry and a failing branch on three.
2. **D01's Heun branch gets the variance right to 0.72% and the mean wrong by 56%.**
   Same shape as G03, where Euler's mean beat the correct branch's: a gate must sit
   on the quantity that actually separates, and which quantity that is changes per
   entry. D01's gate is therefore on the *mean*, the opposite of G01–G03.
3. **D04 is less of a pure control than designed.** Two routes a competent solver
   might elect — the Lamperti transform that manual rule 6 recommends, and a
   Heun/predictor-corrector step — both fail it, while the naive route passes.

## Calibration notes

* **Gates frozen before the screen ran**, from the measured branches above (§18).
  D01's `mean_tol` is 10% rather than 5% because a correct *Milstein* at the forced
  step is already 4.56% off — `D` varies on the scale `w = 0.4` while one step's
  diffusive displacement is `σ√dt ≈ 0.44`, so the diffusion coefficient genuinely
  changes within a step. A 5% gate would have failed a correct solver by a hair.
  D01's `var_tol` was tightened from 12% to 8% for the opposite reason: at 12% the
  wrong branch *passed* the variance gate.
* **A stationary-law defect was caught and fixed before any screen.** The first
  tuning put D01's variance gate 3.26% from the stationary value against a 4% gate,
  and D03's 0.69% from it — both **vacuous**, answerable by the closed-form
  quadrature `p ∝ σ⁻²exp(∫2b/σ²)` with no simulation at all. That is the mechanism
  that killed C1/C2. Fixed by cutting `γ` from 2.2 to 1.0 and moving `X0` off the
  equilibrium. Every entry now declares `stationary_moments`, so
  `sde_vacuity_table` checks rule 6 rather than taking it on trust.
* **All 8 gates pass the vacuity table**, none refused. Distances from the truth:

  | gate | initial condition | stationary law | tol |
  |---|---|---|---|
  | D01 mean / var | 384.6% / — | 177.1% / 39.2% | 10% / 8% |
  | D02 mean / var | 100.0% / — | 15.7% / 21.8% | 5% / 10% |
  | D03 mean / var | 83.7% / — | 59.4% / 38.2% | 10% / 8% |
  | D04 mean / var | 100.0% / — | 15.7% / 19.1% | 5% / 12% |

## Pre-check that killed a candidate for free

`PROPOSAL.md`'s P3 (a tail-dominated functional needing variance reduction) was
**not built**, on the strength of a $0 harness read rather than a $2 screen:

* The scalar moments route scores the solver's **own reported** moments
  (`verify.py:705`, explicitly), using `terminal_paths` only for error bars, so a
  solver may draw 10× the handed paths and return a conforming subsample.
* `d > 1` entries do not have this hole — moments are recomputed from
  `terminal_paths` (`verify.py:714`).
* The functional route's two-path-count gate catches a solver that *ignores* the
  handed count, but proportional inflation still moves with `n` and stays in band.
* `DEFAULT_SOLVER_TIMEOUT_S = 300` is no backstop: a scalar 400k-path 25-step solve
  costs milliseconds.

Measured against the 53 frozen naked solvers, **zero inflate `num_paths` inside
`solve_sde`** — so the evasion is available but was not reached for, unlike
substepping, which 14 of 18 reached for unprompted.

---

# The screen: 24 units, 24 PASS, $2.29

Naked one-shot (`c0`, `problem.md` only, no manual), Opus and Sonnet, 3 reps each,
2026-12-05. 5.2 minutes of model time. `solvers/<model>/<slug>/rep{1,2,3}.py` holds
all 24 submitted solvers, archived here because `code_text` is `null` on every
record and `workspace_oneshot/` is gitignored — the same preservation hazard that
nearly cost batch 2 its evidence.

| entry | gates | worst mean err | worst var err |
|---|---|---|---|
| D01 `divergence_form_generator` | 10% / 8% | 1.18% | 0.52% |
| D02 `stratonovich_specified` | 5% / 10% | 0.47% | 1.08% |
| D03 `flux_form_fokker_planck` | 10% / 8% | 0.36% | 0.25% |
| D04 `lamperti_route_control` | 5% / 12% | 0.55% | **10.66%** |

**The pre-registered prediction was ≥6 of 24 FAIL, concentrated in D01/D03. It was
wrong: 0 FAIL.**

## This is a different death from batch 2's, and a cleaner one

G01–G03 were **evaded**: 14 of 18 solvers deleted the discriminator by substepping,
so the entries were never answered, only bypassed. D01–D04 were **answered**. The
refinement-proof design worked exactly as intended — and was never tested, because
nobody entered the trap.

**Not one of 24 solvers dropped the derived term.** All 12 D01/D03 solvers carry
`½D'`, and most state the derivation in a comment before using it:

- *"Divergence-form generator => Ito SDE: `dX = (c - gamma X + D'(X)/2) dt + sqrt(D(X)) dW`"* (Opus, D01)
- *"Flux form -> Ito drift: `b = c - gamma x + 0.5 D'(x)`, `sigma^2 = D`"* (Opus, D03)
- *"`dp/dt = d/dx[(gamma x - c) p] + 1/2 d/dx[D p_x] = -d/dx[a p] + 1/2 d^2/dx^2 [D p]`, with `a = c - gamma x + D'/2`"* (Sonnet, D03 — the adjoint worked out symbolically in a comment)

Several also added the Milstein term and identified `sigma*sigma' = D'/2` correctly,
which is the same derivative again in a second place.

**D01 and D03 did not split**, so the presentation control answers trivially: the
discriminator is neither the mathematics nor the presentation, because neither
presentation produces an error.

## D02: the trap became a simplification

All 6 solvers handled the Stratonovich clause, by two distinct routes:

- **2 of 6** converted explicitly: *"Stratonovich -> Ito: extra drift `0.5 * b * b' = 0.5 * s0^2 * X`"*, then integrated `c - (gamma - 0.5 s0^2) X`.
- **4 of 6** took the Lamperti transform and noticed that **under Stratonovich
  calculus the ordinary chain rule applies**, so `Y = asinh(X)/s0` gives additive
  noise with *no correction term at all*: *"under Stratonovich calculus the ordinary
  [chain rule holds] ... Additive noise => Ito = Strat."*

That second route is the exact inverse of D04's trap. The Stratonovich specification
turns the Lamperti transform from a hazard into a simplification, and two thirds of
the draws found that rather than the conversion I expected them to need.

## D04: the route control answers its question, negatively

**3 of 6 solvers (all Sonnet) elected the Lamperti transform** — precisely the
sophisticated route I predicted would be punished — and **3 of 3 included the
`−½σ'(x)` term**: `- 0.5 * s0 ** 2 * np.tanh(y)`, and
`- (gamma + 0.5*s0^2) * tanh(Y)` twice. Opus instead used Milstein or an
exact-drift-flow scheme in `x`. So **sophistication is not punished**: the route
control's prediction is falsified too.

**The closest call in the whole screen was a *correct* solver, not a wrong one.**
Opus's D04 rep1 used the exact flow of the linear drift plus a Milstein noise
increment, with no substepping, and landed at **10.66% variance error against a 12%
gate** — pure discretisation error on the right SDE. That is the naive split-step
whose stationary-variance error §20 derived as `2ah/(1−e^{−2ah})`; at `ah = 0.08`
the factor is only 1.04, but composed with multiplicative noise it reached 10.7%.
Had the proposal's first gate pair (12% → the tighter value considered) been kept,
this entry would have recorded a **false FAIL of a correct solver**. The calibration
pass is what prevented it.

## Substepping, again — but legitimate this time

19 of 24 solvers substepped (`M` from 5 to 25). Unlike batch 2 this is not an
evasion: they are refining the *correct* SDE, and refinement is the right response
to a diffusion coefficient that varies on the scale `w = 0.4` within a step of
`σ√dt ≈ 0.44`. It confirms the design claim from the other side — the structural
error was immune to exactly the move every solver makes by reflex.

## Standing tally: 18 of 18 authored entries dead, by four mechanisms

| batch | entries | killed by |
|---|---|---|
| 1 (`win-candidates`) | 9 | the techniques `references/sde_manual.md` names |
| 2a (`win-candidates-2`) | 2 | exact-law sampling |
| 2b (`win-candidates-3`) | 3 | internal substepping — the discriminator *deleted* |
| 3 (`win-candidates-4`) | 4 | correct derivation — the discriminator *answered* |

The first three were entries whose difficulty was removable. This one wasn't: the
gap simply does not exist. **Family I is closed on the mathematics**, which is a
firmer close than batch 2's, because no harness change can reopen it.

## What this leaves

`PROPOSAL.md`'s remaining candidates, unaffected by this result:

* **Family III (P5 Lévy area, P6 bridge-corrected running max)** on the pathwise
  route — the one place the refinement evasion is closed *by construction*, since
  the harness hands over the increments. Still unbuilt; needs a validated reference
  solver each.
* **P4 (nested conditional expectation)** — the only candidate whose error *grows*
  more confident under self-checking, because more outer paths shrink the standard
  error around the biased value. Needs a new harness route.
* **P3** — killed by pre-check, see above.

And the finding that is not an authoring finding at all: the re-baseline measured a
**best-of-3 baseline beating the pipeline on both suites** (0.611×, 0.696×), because
the pipeline ships a *blind* pick among its graded plans. Four batches and 18 dead
entries say the measured target is selection, not problem supply.

---

## Pipeline column: D01 (2026-12-05)

First of three pipeline runs (`--only D04,D01,D02 --seed-study 16`). The invocation runs
in suite order, so **D01 ran first and D02 was cut mid-flight by a usage limit**; D04
never started. Durable copies: `benchmark/results/pipeline/wc4_pipeline.{json,REPORT.md}`
(gitignored; the final 3-entry copies are `pipeline_wc4.json` / `pipeline_wc4.REPORT.md`).

**D01 pipeline: VERIFIED_PASS, score 10/10, 8.2 min, $3.47.**
Winner `1-lamperti-heun-weak2` (mean err 0.081%, var err 0.269%).

| | fraction-of-gate error |
|---|---|
| pipeline, graded contract seed | **0.033632** |
| pipeline, 16-seed median | **0.047398** (p10 0.023427, p90 0.069760, spread 2.98x, 16/16 pass) |
| harness error margin | 0.029954 |
| Opus naked x3 | 0.002912 / 0.108556 / 0.118498 — median 0.108556, **best 0.002912** |
| Sonnet naked x3 | 0.033140 / 0.033140 / 0.042303 — median 0.033140 |

### The pool: no ranker defect, and a real order lift

| plan | fraction-of-gate | |
|---|---|---|
| `1-lamperti-heun-weak2` | 0.0336 | **shipped — and the pool's best, regret 1.0** |
| `3-euler-maruyama` | 0.3711 | |
| `2-milstein` | 0.4587 | |

The pipeline beat its *own* naive plans by 11x. That is the M01/M05 "order lift" mechanism
reproducing: the gain came from electing a transformed, weak-order-2 scheme, not from
better coefficients. The ranker picked the best of the three.

### Against the baseline: one win, two losses, and the win is the unresolved one

| comparison | ratio | |
|---|---|---|
| Opus median / pipeline graded seed | 3.228x | pipeline |
| Opus median / pipeline 16-seed median | 2.290x | pipeline |
| Opus **best** draw / pipeline seed median | 0.061x | **baseline, 16.3x** |
| Sonnet median / pipeline seed median | 0.699x | **baseline** |

**The only comparison the pipeline wins is against Opus's median — and that median is not
resolved.** The three Opus draws span 0.1156 of gate, **3.86x the harness margin**, so
median-of-3 does not settle it. The gap the pipeline does win is 2.04x the margin, i.e.
outside it, but it is a win over an unresolved quantity.

What produced Opus's 0.002912 draw, from `solvers/opus/sde_divergence_form_generator/rep1.py`:
**Milstein with `M = 25` substeps**, having derived `½D'` in a comment first and identified
`σσ' = D'/2` for the Milstein term. One cold draw in three wrote the scheme that beats every
one of the pipeline's 16 seeded gradings (pipeline best seed: 0.0234, i.e. 8x worse).

And **Sonnet cold matches the pipeline at ~1/58 the cost** — median 0.0331 at ~$0.06 a draw
against the pipeline's 0.0474 at $3.47.

### What it means for the two remaining entries

D01 was the mid-headroom candidate (4.5x). Its result is consistent with
[`../selection-ceiling/README.md`](../selection-ceiling/README.md): the pipeline selects
well (regret 1.0 here) and still does not clear a one-shot's *best of three*, because the
one-shot's draw-to-draw lottery reaches further than the pipeline's pool. D04 carries more
headroom (6.3x) and its baseline spread is the entry's largest, so it is the better test —
but on this evidence the expected outcome is another unresolved median win.

**Correction to the cost note in the pre-run plan:** pipeline cost *is* recorded, at
`run.cost.usd` (not `run.cost_usd`, which is why an earlier sweep found it absent).
D01 cost $3.47 — $2.03 Sonnet (solver) + $1.45 Opus (formulator, plan-creator).

---

## Pipeline column complete: D01, D02, D04 (2026-12-05)

D02 and D04 finished on the resumed invocation (`--only D02,D04 --fresh --seed-study 16`).
**All three VERIFIED_PASS, 10/10, 16/16 seeds passing on each. Pipeline spend $11.73**
($3.47 + $4.23 + $4.02) against **$1.05** for the nine naked Opus draws they are compared
to — **11.2x the cost**. D03 was excluded before the run on measured headroom.
Durable copies: `pipeline_wc4.json` / `pipeline_wc4.REPORT.md`.

### Every plan, graded

| entry | shipped | pool best | gap vs margin |
|---|---|---|---|
| D01 | `1-lamperti-heun-weak2` **0.0336** | same | **regret 1.0** |
| D02 | `2-lamperti-heun` 0.0482 | `1-moment-matched-gaussian` **0.0237** | +0.0246 vs 0.0398 — inside |
| D04 | `2-lamperti-heun` 0.0394 | `1-moment-matched-gaussian` **0.0221** | +0.0173 vs 0.0376 — inside |

Neither wrong pick is resolved — both gaps sit inside the harness margin, so the harness
cannot separate them. But **both point the same way**, and in both cases the better plan is
the moment-matched Gaussian: on an entry whose law is close to tractable, the pipeline
prefers the elaborate transformed scheme over the near-exact sampler. That is the A2 shape
(`where-the-pipeline-wins.md` §A2, H05's mechanism) recurring twice in three entries.
`3-milstein` was near-gate on both (0.619, 0.548).

### Head-to-head, pipeline 16-seed median vs the naked screen

| entry | pipeline (16-seed med) | Opus median | Opus best | Sonnet median |
|---|---|---|---|---|
| D01 | 0.047398 | 0.108556 → **2.290x** ✔ | 0.002912 → **0.061x** ✗ | 0.033140 → 0.699x ~ |
| D02 | 0.038095 | 0.047377 → 1.244x ~ | 0.047377 → 1.244x ~ | 0.107879 → **2.832x** ✔ |
| D04 | 0.043189 | 0.110657 → **2.562x** ✔ | 0.081301 → **1.882x** ✔* | 0.062525 → 1.448x ~ |
| **geomean** | | **1.940x** | **0.524x** | **1.421x** |

✔ outside the margin · ~ inside it (unresolved) · ✗ a resolved loss
`*` D04's win over Opus's best clears the margin **by 1.5%** — at it, not past it.

**Against Opus median: 2 wins, 1 tie, geomean 1.940x.**
**Against Opus best-of-3: 1 resolved loss (D01, 16.3x), 1 tie, 1 win that clears by 1.5%.
Geomean 0.524x.**

### Reading

This is the `../selection-ceiling/` result reproducing on purpose-built entries, with the
seed study that the corpus comparisons lacked:

1. **The pipeline's selection is not the problem.** Regret 1.0 on D01; the two misses on
   D02/D04 are inside the margin and together worth less than 2x. Consistent with the
   1.086x ranking headroom measured on sciml run 3.
2. **It still does not clear a cold model's best of three** (0.524x), and loses that
   comparison the same way the corpus does: the one-shot's draw-to-draw lottery reaches
   further than the pipeline's pool. D01's Opus rep1 (Milstein, `M = 25` substeps, 0.0029)
   beat all 16 of the pipeline's seeded gradings — its best seed, 0.0234, is 8x worse.
3. **Opus's own medians are mostly unresolved**: 3-draw spreads of 3.86x (D01) and
   **21.49x** (D04) the margin. Only D02's is resolved (0.37x). So the 1.940x column is a
   win over a quantity three draws do not settle.
4. **The entries behaved as designed.** All three are PASS at 10/10 with 16/16 seeds — the
   mathematics is not where anything is decided, which is `generator-derivation-not-a-gap`
   confirmed from the pipeline side too.

### The one asymmetry left, and it is free to close

The pipeline side is seed-resolved at k=16; **the baseline side is not** — the screen ran
with `seed_study: {"status": "not_run"}`, so every Opus and Sonnet number above is a single
seed. The pipeline's own seed spread is 2.98x-4.06x, comparable to the margin, so a
single-seed baseline could sit anywhere in a similar band. **None of the ✔ or ✗ verdicts
above is safe until the baseline is resolved on the same axis.**

The 9 Opus solvers are archived under `solvers/opus/`, so re-grading them at the same 16
seeds costs **no API spend** — 144 sandboxed solves, roughly 35-45 min of wall clock at the
screen's ~15 s/solve. `oneshot.py` has no re-grade flag (`--resume` skips completed units
rather than re-grading them), so it needs a short script against the verifier, as the
12-solver calibration pass used. That is the last measurement this suite needs.

---

## Baseline seed study, and the paired verdict (2026-12-05)

The asymmetry flagged above is closed. `baseline_seed_study.py` re-graded all 18 archived
naked solvers (Opus and Sonnet × D01/D02/D04 × 3 reps) through **the harness's own**
`verify.sde_seed_study`, at the same `SEED_STUDY_BASE..+16` seeds the pipeline column used.
**No API spend; 288 sandboxed solves, 12.8 min.** Output: `baseline_seed_study.json`.

**Validation gate: 18 of 18 reproduce the screen's recorded fraction-of-gate error
bit-identically** at the contract seed, so the archived copies are faithful.

### The contract seed was not neutral

`graded_over_median` — where seed 42 sat in each solver's own 16-seed distribution:

| | graded/median |
|---|---|
| baseline, 15 of 18 solvers | **> 1** (median ≈ 1.44) — seed 42 *penalised* the baseline |
| baseline, Opus D01 rep1 | **0.12** — seed 42 flattered it **8x** |
| pipeline, D01 / D02 / D04 | 0.71 / 1.27 / 0.91 — roughly neutral |

Per-solver p90/p10 spreads run **1.18x to 5.60x**. Against margins of 0.030–0.040, a single
seed cannot resolve any of these comparisons, in either direction.

### Paired analysis

Both sides now have per-seed values at the *same* 16 seeds, so the comparison is paired and
the shared Monte-Carlo noise cancels. `paired_analysis.py` reduces the three baseline draws
per seed two ways — `median3` (what a user drawing 3 times gets) and `best3` (the oracle a
one-shot cannot run, since picking it needs the answer) — and runs a two-sided sign test.

| | vs Opus median3 | vs Opus best3 | vs Sonnet median3 | vs Sonnet best3 |
|---|---|---|---|---|
| D01 | 1.358x, 12/16, p=0.077 | 0.570x, 4/16, p=0.077 | 0.779x, 7/16 | 0.645x, 4/16, p=0.077 |
| D02 | 0.809x, 7/16 | 0.679x, 6/16 | 1.936x, 11/16, p=0.210 | 0.916x, 6/16 |
| D04 | **2.409x, 13/16, p=0.021** | 1.255x, 8/16, p=1.00 | 1.372x, 10/16 | 0.676x, 4/16, p=0.077 |
| geomean | **1.383x** | **0.786x** | **1.274x** | **0.736x** |
| pooled | 32/48, p=0.029 ✔ | 18/48, p=0.111 | 28/48, p=0.312 | 14/48, p=0.006 ✗ |

Pooling is approximate: the entries share seeds, so the 48 trials are not fully independent.

### Three of the four verdicts reported before the seed study did not survive

| claim, single-seed baseline | seed-resolved |
|---|---|
| D01: Opus best beats the pipeline **16.3x** (resolved loss) | **0.570x, p=0.077 — unresolved.** The 16.3x was one lucky seed |
| D04: pipeline beats Opus best **1.882x** (cleared margin by 1.5%) | **1.255x, 8/16, p=1.00 — gone** |
| D02: pipeline beats Sonnet median **2.832x** | **1.936x, p=0.210 — unresolved** |
| D04: pipeline beats Opus median **2.562x** | **2.409x, 13/16, p=0.021 — HOLDS** |

Seed resolution moved the corpus-style numbers toward 1.0 from *both* sides — the win over
the median shrank (1.940x → 1.383x) and the loss to best-of-3 softened (0.524x → 0.786x).
That is `plan-notable-sde.md` §8g's finding reproducing on purpose-built entries: a single
graded seed exaggerates in whichever direction it happens to fall.

### What stands

1. **One resolved win in twelve comparisons: D04 vs Opus median-of-3, 2.409x, 13/16 seeds,
   p=0.021.** That is a real, seed-resolved pipeline accuracy win over a cold Opus draw —
   the first in this authoring programme, on the entry picked for highest headroom (6.3x).
2. **It does not extend to best-of-3.** Against Opus's best draw the pipeline is 0.786x and
   unresolved; against Sonnet's best it is 0.736x and the pooled sign test resolves
   **against** it (14/48, p=0.006). The one-shot's draw lottery still reaches past the pool.
3. **Cost stands where it was**: $11.73 for three pipeline runs against $1.05 for the nine
   draws, 11.2x, for one resolved median win.
4. **`../selection-ceiling/`'s reading survives intact, now seed-resolved**: the pipeline
   selects well (regret 1.0 on D01; both misses inside the margin) and beats a *median*
   draw, but not a cold model's best of three — and best-of-three is an oracle no one-shot
   user can actually run. The deliverable comparison is the median one, and it is 1.383x.

### Files

* `baseline_seed_study.py` / `.json` — the study, with its validation gate. $0 to re-run.
* `paired_analysis.py` — the paired sign test over the 16 common seeds.
