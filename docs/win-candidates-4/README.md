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
> collided -- and the `id` field in the two archived result JSONs was relabelled to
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
