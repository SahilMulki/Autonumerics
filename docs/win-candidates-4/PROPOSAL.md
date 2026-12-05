# Win candidates, batch 3 (suite `win-candidates-4`)

Proposed 2026-12-05, after batch 2 closed at **14 of 14 authored entries dead** to a
one-shot baseline. This document records the proposal *as proposed*, before any
measurement, so that what was predicted can be checked against what happened.

## Why the previous two batches died, in one sentence

All three kill mechanisms -- batch 1 (9 entries) to the manual's named techniques,
C1/C2 to exact-law sampling, G01-G03 to internal substepping -- are one failure:
**the entry's difficulty was removable at zero cost to the solver.** The law was
samplable, the technique was named, or the step was subdividable.

## The organising principle for this batch

Stop authoring *technique gaps* ("does the model know scheme X?"). The pipeline's
structural asset over one-shot is not knowledge -- the re-baseline measured an
identical 1.48x/1.52x shrink on two suites whose overlap with the manual's text could
hardly differ more, so the manual carries no suite-specific content. Its asset is
**verification**: it can run a generator/Dynkin residual, an order study, a `dt`
ladder and a seed study, and *notice it is wrong*. One blind draw cannot.

So the target class is: **errors that a diagnostic the pipeline already owns would
catch, and that are invisible from inside a single solve.** The decisive property,
the one G01-G03 lacked, is that **the wrong branch's error must not shrink with
internal refinement.**

## The six proposals

Three families, each aimed at one existing pipeline diagnostic.

### Family I -- wrong generator (caught by a Dynkin/generator residual)

The spec fixes the process; the solver must *derive* its SDE; the plausible
derivation drops a term. The wrong branch is then a correct integrator of the wrong
SDE: it converges cleanly at its stated order, a `dt` ladder shows a flat plateau
that reads as "converged", and substepping changes nothing because the error is not
a discretisation error at all.

* **P1 -- divergence-form generator.** `L f = (1/2) d/dx( D(x) f'(x) ) - gamma x f'(x)`.
  Expanding gives `b = (1/2) D'(x) - gamma x`, `sigma = sqrt(D(x))`. The plausible-wrong
  reading takes "diffusion coefficient `D`, drift `-gamma x`" and drops `(1/2) D'`.
* **P2 -- Lamperti transform without the Ito correction.** An ordinary Ito SDE whose
  Lamperti transform `Y = \int dx / sigma(x)` gives additive noise. The transformed drift
  carries `-(1/2) sigma'(x)`; dropping it is a clean convergent error. Manual rule 6
  ("transform before you split") actively pushes the model onto the trap route.
  **Known weakness, stated before measuring: plain Euler-Maruyama in `x` passes
  without transforming, so the lazy route escapes.** P1 has no lazy escape.

### Family II -- wrong estimator (caught by variance/inner-sample diagnostics)

* **P3 -- tail-dominated functional at the harness's fixed path count.** Grade
  `E[exp(lambda X_T)]` with `lambda` chosen so the expectation is tail-dominated. Plain MC
  misses; the correct route is exponential tilting with the right likelihood ratio
  `exp(-\int theta dW - (1/2)\int theta^2 dt)`, a control variate, or the PDE. Dropping the
  `-(1/2)\int theta^2 dt` term gives a confidently wrong answer with a *tight* CI.
* **P4 -- nested conditional expectation.** `Q = E[ max( E[g(X_T) | X_{T/2}] - K, 0 ) ]`.
  Naive nested MC is biased high by `~ (1/2) f'' Var / M_inner`, and the bias is
  invisible to every check a solver naturally runs: more outer paths shrink the
  standard error *around the biased value*, so self-checking increases confidence in
  the wrong number. Truth is two Kolmogorov solves.

### Family III -- wrong strong order on a grid the harness owns

The pathwise route hands over `dW` on a harness-owned grid, so the solver
*physically cannot refine*. The substepping evasion is unavailable by construction
rather than by rule.

* **P5 -- non-commuting noise, Levy area.** 2-D with `[V1, V2] != 0`, where omitting
  the Levy area caps strong order at 1/2 and the correct branch needs a
  Davie/Wiktorsson approximation.
* **P6 -- running max under an owned grid.** `E[max_{t<=T} X_t]` from handed
  increments: the discrete max is biased low by `O(sqrt(h))` and the fix is the exact
  Brownian-bridge max law. Overlaps BENCHOP's barrier entries in subject matter, not
  in mechanism.

## The pre-authoring kill screen

Any yes -> do not build. This screen would have killed 14 of 14 before a dollar was
spent.

| Check | What it killed in batches 1-2 |
|---|---|
| Does the terminal law have a closed form -- including the stationary `exp(-2V/sigma^2)/Z` for any scalar additive-noise SDE run to relaxation? | C1, C2 |
| Is the discriminator a step-size effect, on the moments route? | G01-G03 |
| Is the required technique named in the manual (rules 0, 0b, 0c, 1, 2, 6)? | batch 1 |
| Can the gate be met by brute force inside the ungated work budget? | G01-G03 again |

## Two pre-checks, run 2026-12-05 before authoring

### Pre-check 1: is `num_paths` as unenforceable as `dt` turned out to be?

**Partly, and the hole is exactly where it hurts Family II.** Measured, not argued:

* **Zero of the 53 frozen naked solvers inflate `num_paths` inside `solve_sde`.** The
  only matches for an inflation pattern are in `__main__` self-test blocks the models
  wrote for themselves. So the evasion is available but was not reached for -- unlike
  substepping, which 14 of 18 reached for unprompted.
* **The scalar moments route trusts the solver's reported moments.** `verify.py:705`
  is explicit: *"The scored moments stay the solver's own reported values -- that is
  the contract, and recomputing them here would silently forgive a solver whose
  report disagrees with its paths."* `terminal_paths` supplies only the standard
  errors, and *"a malformed `terminal_paths` costs only the error bars, so it must
  not change the verdict."* A solver may therefore draw 10x the handed paths, report
  moments from all of them, and return a conforming subsample.
* **Multi-dimensional entries do not have this hole.** For `d > 1` the moments are
  recomputed from `terminal_paths` (`verify.py:714`) and `_orient_paths` requires the
  shape to match the handed count.
* **The functional route catches only the crude version.** `_sde_functional_levels`
  is a real gate -- it re-solves at `n/4` and requires movement plus consistency
  inside `tol_abs * (1 + sqrt(n_hi/n_lo))`, with `level_ignored` recording a solver
  that ignored the handed count. But *proportional* inflation still moves with `n`
  and still lands inside the band, so it is not caught.
* **The work budget is not a backstop.** `DEFAULT_SOLVER_TIMEOUT_S = 300` with
  `cpu_s = timeout_s + 5`. A scalar 400k-path solve over 25 steps costs milliseconds,
  so 100x inflation is free.

**Consequence, decided before building: P3 is not built.** Its difficulty is
estimator variance, and estimator variance is brute-forceable on the scalar moments
route and on the functional route alike. P3 becomes buildable only if it is made
multi-dimensional (closing the hole via the `d > 1` recompute) or if the work budget
is gated. This is the first time this programme has killed a candidate from a $0
harness read rather than a $2 screen.

### Pre-check 2: recon draw

Not a baseline measurement, so §18's calibrate-before-you-measure rule does not
bind. Deferred in favour of going straight to the calibrated screen, because
Family I's four entries are cheap enough that the screen *is* the recon.

## What is being built, and what is not

**Built: four Family I entries.** Family I is the only one of the three that is
immune to *both* known holes -- the error is structural, so neither finer steps nor
more paths touch it -- and it is the cheapest, because the existing
`_kolmogorov_general` gives machine-precision scalar truth.

The four are a controlled set, not four independent bets. Three of them state the
same kind of mathematics in three different ways, so that if some fail and some pass
the result says whether the discriminator is the *mathematics* or the *presentation*
-- the control that batch 2 lacked when §26b's prediction mechanism turned out to be
wrong for reasons the measurement could not separate.

| Entry | Presentation | Dropped term | Is the lazy route (plain EM on the stated coefficients) wrong? |
|---|---|---|---|
| D01 | generator, divergence form | `(1/2) D'` | **yes** |
| D02 | SDE + Stratonovich interpretation clause | `(1/2) sigma sigma'` | **yes** |
| D03 | Fokker-Planck / probability-flux form | `(1/2) D'` | **yes** |
| D04 | ordinary Ito SDE; error is self-inflicted by the solver's own transform | `-(1/2) sigma'` | no -- plain EM passes |

D01 and D03 are the same mechanism under two presentations, at different parameters
and with a different `D`, which is the presentation control. D04 is the route
control: same correction term as D02, but reached only if the model chooses to
transform, so it measures whether sophistication is punished.

**Not built, with reasons:**

* **P3** -- killed by pre-check 1 above.
* **P4** -- best mechanism of the six; needs a new harness route, since a nested
  conditional expectation is not a functional of terminal paths.
* **P5, P6** -- need a validated pathwise reference solver each. Justified next *if*
  Family I bites, because the pathwise route is the one place where the refinement
  evasion is closed by construction.

## Pre-registered prediction

Recorded before the screen ran, in the form §18 requires.

The honest prior is **0 for 14**. Against that, the specific claim being tested is
narrower than "the model will get these wrong": it is that **a one-shot draw has no
way to notice a wrong generator**, because every self-check available to it -- step
refinement, more paths, a convergence study, a second seed -- is satisfied by a
correct integrator of the wrong SDE.

Predicted: **at least 6 of 24 units FAIL**, with the failures concentrated in D01 and
D03 (no lazy escape) and D04 passing most often (plain EM escapes it). If instead
**all 24 pass**, then unaided one-shot derives the Ito SDE from a divergence-form
generator and from a Stratonovich clause without being told to, Family I is dead on
the same terms as Group A, and the remaining live option in this programme is
Family III on the pathwise route -- not more authoring on the moments route.

If D01 and D03 split -- one failing, one passing -- the discriminator is
**presentation**, which is a weaker finding than a mechanism and should not be
authored into a suite.

---

## Outcome (appended 2026-12-05, after the screen)

**24 units, 24 PASS, $2.29. The prediction above was wrong: 0 FAIL, not ≥6.**

The falsification clause fires as written — *"Family I is dead on the same terms as
Group A, and the remaining live option in this programme is Family III on the
pathwise route, not more authoring on the moments route."* With one correction to
its wording: Family I is dead on **firmer** terms than Group A, not the same ones.
Group A was evaded (the discriminator was deleted by substepping); Family I was
answered (not one of 24 solvers dropped the derived term). An evasion can be closed
by a harness change; a non-existent gap cannot be reopened by anything.

The D01/D03 presentation control returned "neither": they did not split, because
neither presentation produced an error. The D04 route control returned "no": 3 of 6
solvers elected the Lamperti transform and 3 of 3 carried the correction, so
sophistication is not punished.

See `README.md` for the full result and the 24 archived solvers.
