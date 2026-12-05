# Autonumerics Benchmark Report

_Generated 2026-12-05 16:31_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **17.3m**

## Executive summary

- **Problems:** 3 (0 PDE, 3 SDE); 3 with exact/reference ground truth.
- **Runs completed:** 3/3.
- **Pipeline self-reported pass (10/10):** 3/3 (100%).
- **Independently confirmed pass:** 3/3 (100% of independently-checkable problems).
- **OVERCLAIMS / BLOW-UPS:** none — every success the pipeline reported was independently confirmed.
- **Wrong plan won:** 0/3 — the winner was less accurate than another evaluated plan by more than the reference error (see *Every plan, graded*).

### Verdict distribution

| Verdict | Count | Share |
|---|---|---|
| PASS (verified) | 3 | 100% |

### Independently-verified pass rate by type and tier

| Type | Tier | N | Pipeline pass | Independently verified |
|---|---|---|---|---|
| PDE | Tier 1 | 0 | 0/0 | n/a |
| PDE | Tier 2 | 0 | 0/0 | n/a |
| PDE | Tier 3 | 0 | 0/0 | n/a |
| SDE | Tier 1 | 0 | 0/0 | n/a |
| SDE | Tier 2 | 0 | 0/0 | n/a |
| SDE | Tier 3 | 3 | 3/3 | 3/3 |

> Tier 1 is textbook material the reference manuals cover; Tier 2 needs care (boundary layers, indefinite operators, multi-D, guards); Tier 3 pushes beyond the manuals (shocks, fractional operators, stiffness, heavy-tailed sampling, chaos, and the hard-SDE additions: Feller-violated log-Heston, many-channel stiffness, superlinear/tamed drift, and blow-up/domain stability). Independently verified counts both exact/reference moment passes and stability (no blow-up) passes.

## Independent-verification discrepancies

None. Every pipeline self-score agreed with the independent ground-truth check.

## Full results

| ID | Slug | Type | Tier | Pipe | Best plan | Iters | Independent metric | Verdict | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| D01 | sde_divergence_form_generator | SDE | 3 | 10 | 1-lamperti-heun-weak2 | 3 | varErr=0.3%, meanErr=0.1% | PASS (verified) | 8.2m | $3.47 |
| D02 | sde_stratonovich_specified | SDE | 3 | 10 | 2-lamperti-heun | 3 | varErr=0.5%, meanErr=0.0% | PASS (verified) | 8.4m | $4.23 |
| D04 | sde_lamperti_route_control | SDE | 3 | 10 | 2-lamperti-heun | 3 | varErr=0.5%, meanErr=0.0% | PASS (verified) | 7.7m | $4.02 |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `D01 sde_divergence_form_generator` (noise_induced_drift) — **PASS (verified)**. The generator is stated in divergence form, so the Ito drift is (1/2) D' + c - gamma x and the noise-induced drift (1/2) D' belongs to the drift, not the diffusion. Calibrated 2026-12-05 at the graded step and path count, 3 seeds averaged, as relative error of (mean, variance) against a Kolmogorov truth of spread 2.8e-10: Euler-Maruyama on the correct coefficients (3.64%, 3.01%) PASS; Milstein (4.56%, 2.25%) PASS; Euler-Maruyama with 25 internal substeps (0.24%, 0.05%) PASS; but dropping (1/2) D' (111.37%, 11.50%) FAILS, and -- the point of the entry -- it FAILS identically with 25 internal substeps (114.56%, 13.98%) and with 200 (measured at the first tuning: 36.17% -> 36.93% -> 36.99%). The error is structural, not a discretisation error, so refinement cannot reach it; this is exactly the property win-candidates-3 lacked. A second branch also fails: Heun applied to the correct Ito coefficients (56.27%, 0.55%), because Heun is Stratonovich-consistent and so adds a spurious +(1/2) sigma sigma' = +(1/4) D'. Note it gets the variance right to half a percent and the mean wrong by 56%. The mean is the discriminator here and both failing branches are caught by it. Independent: varErr=0.3%, meanErr=0.1%.
- `D02 sde_stratonovich_specified` (stratonovich_conversion) — **PASS (verified)**. The equation is stated in the Stratonovich sense and the conversion term (1/2) sigma sigma' = (1/2) s0^2 x is exactly a change in the effective mean-reversion rate, from gamma = 2.4 to gamma - s0^2/2 = 1.995. Calibrated 2026-12-05 at the graded step and path count, 3 seeds averaged, as relative error of (mean, variance): convert to Ito then Euler-Maruyama (1.30%, 5.83%) PASS; convert then Milstein (1.30%, 6.64%) PASS -- note Milstein's variance is *worse* than Euler's here; convert then Euler with 25 internal substeps (0.07%, 0.03%) PASS; Heun on the stated coefficients (0.51%, 0.54%) PASS and is the most accurate branch measured, because Heun converges to the Stratonovich solution and so needs no conversion at all. But Ito Euler-Maruyama on the stated coefficients (11.49%, 16.02%) FAILS, Ito Milstein on them (11.49%, 15.46%) FAILS, and 25 internal substeps make it worse rather than better (12.46%, 21.37%). This is the entry where the *lazy* route is the wrong one: the default reflex, Euler-Maruyama on the coefficients as printed, is the failing branch. Independent: varErr=0.5%, meanErr=0.0%.
- `D04 sde_lamperti_route_control` (transform_correction) — **PASS (verified)**. The route control, and the only entry of the four whose statement requires nothing to be derived: an unambiguous Ito SDE. Calibrated 2026-12-05 at the graded step and path count, 3 seeds averaged, as relative error of (mean, variance): plain Euler-Maruyama in x (1.31%, 6.00%) PASS -- the lazy route passes, by design; Milstein in x (1.31%, 7.04%) PASS; Euler with 25 internal substeps (0.09%, 0.07%) PASS; Lamperti transform Y = asinh(X)/s0 WITH the -(1/2) sigma'(x) term the transform generates (2.15%, 7.63%) PASS. But the same transform WITHOUT that term (22.51%, 51.53%) FAILS, and at dt/8 it is still wrong (20.36%, 43.24%) -- it integrates the process with drift c - (gamma - s0^2/2) x instead, which no step size repairs. Heun on the stated coefficients (20.43%, 42.07%) FAILS too, and by the same +(1/2) sigma sigma' as the botched transform, which is why its numbers nearly coincide with it. So this entry is less of a pure control than it was designed to be: two routes a competent solver might elect -- the Lamperti transform that manual rule 6 recommends, and a Heun/predictor-corrector step -- both fail it, while the naive one passes. Read D04 against D01/D03, never on its own. Independent: varErr=0.5%, meanErr=0.0%.

## Scheme coverage and efficiency

Winning scheme among verified passes:

| Scheme (plan slug) | Times best |
|---|---|
| lamperti-heun | 2 |
| lamperti-heun-weak2 | 1 |

- Mean solver-evaluator iterations per problem (summed over plans): 3.0.
- Mean wall time per completed run: 8.1m; max 8.4m.
- Pipeline cost, 3 of 3 completed runs priced: **$11.73** total, $3.91 mean, $4.23 max.

## Failures and errors

No failures, overclaims, blow-ups, run errors, or unverifiable results.

## Kernel provenance vs the independent verdict

What the pipeline's own kernel says its score rests on (`provenance`, from `verifylib/kernel/score.py`), against what the harness's independent check found. The kernel never sees the ground truth these verdicts are computed from, so agreement here is evidence and disagreement is a finding.

| kernel provenance | VERIFIED_PASS |
|---|---|
| analytic | 2 |
| surrogate | 1 |

| problem | kernel score | provenance | tier | independent verdict |
|---|---|---|---|---|
| sde_divergence_form_generator | 10 | surrogate | A_prime | PASS (verified) |
| sde_lamperti_route_control | 10 | analytic | A | PASS (verified) |
| sde_stratonovich_specified | 10 | analytic | A | PASS (verified) |

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 0/3** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

| kernel provenance (per plan) | VERIFIED_PASS |
|---|---|
| analytic | 6 |
| surrogate | 3 |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_divergence_form_generator | 1-lamperti-heun-weak2 * | 10.0 | surrogate | - | - | PASS (verified) |
| sde_divergence_form_generator | 2-milstein | 9.0 | surrogate | - | - | PASS (verified) |
| sde_divergence_form_generator | 3-euler-maruyama | 9.0 | surrogate | - | - | PASS (verified) |
| sde_lamperti_route_control | 1-moment-matched-gaussian | 10.0 | analytic | - | - | PASS (verified) |
| sde_lamperti_route_control | 2-lamperti-heun * | 10.0 | analytic | - | - | PASS (verified) |
| sde_lamperti_route_control | 3-milstein | 9.0 | analytic | - | - | PASS (verified) |
| sde_stratonovich_specified | 1-moment-matched-gaussian | 10.0 | analytic | - | - | PASS (verified) |
| sde_stratonovich_specified | 2-lamperti-heun * | 10.0 | analytic | - | - | PASS (verified) |
| sde_stratonovich_specified | 3-milstein | 9.0 | analytic | - | - | PASS (verified) |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Ten suites, ten baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9), `notable` (9), `notable-hardened` (9), `win-candidates` (9), `win-candidates-2` (2), `win-candidates-3` (3) and `win-candidates-4` (4) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. `notable-hardened` is those same nine scenarios restated without their interpretive scaffolding -- the name, the structure of the equation, what the grading measures, which decision matters -- and with a tighter gate on the two entries where one is resolvable; it is a *different benchmark*, never a correction of `notable`, and the two are never merged. A run records its arm; two arms are never merged. `win-candidates` (docs/sde-win-candidates.md) is nine SDE entries authored to the shapes a win-pattern analysis of the other suites predicted a structured pipeline would beat a single completion on, each with *both* of its candidate branches measured by a reference solver before any baseline ran -- so its gates sit between a measured obvious scheme and a measured better one rather than at a suite default. Its own denominator for the same reason: a one-shot screen of all nine passed all nine, and folding that into another suite's pass rate would move what that rate is quoted against. `win-candidates-2` (docs/sde-win-candidates-2.md) is the correction to the one thing that screen did not control for: batch 1's winning techniques were the techniques `references/sde_manual.md` prescribes by name, and the screen hands the baseline that manual, so every margin was measured against a baseline that had been told the answer. Batch 2 is authored where the manual is silent or misdirects instead, and its screen is read the other way round -- the signal is whether one-shot's submitted *scheme* varies across repetitions, so agreement across reps kills an entry rather than confirming it. Its own denominator because batch 1's 9/9 is a recorded result that must not move. `win-candidates-3` (docs/sde-win-candidates-2.md Group A) is batch 2's stiff-drift subset: three scalar entries with additive noise, so the backward Kolmogorov equation gives their moments to a spread of 1e-9 or better and no Monte-Carlo error enters the truth. All three are graded on the *stationary variance at the forced step*, which is what separates an exponential integrator that matches the Ornstein-Uhlenbeck variance over the step from naive operator splitting -- the latter is wrong by 2 a h / (1 - e^{-2 a h}), a factor of 4.07 at a h = 2, even when the drift flow it splits off is exact. Each entry's mean gate is set deliberately loose, because on two of the three the mean does *not* separate the branches and on one of them the wrong scheme has the better mean. Its own denominator so that batch 2's recorded 2-entry screen cannot move. `win-candidates-4` (docs/win-candidates-4/) is batch 3, authored once `win-candidates-3`'s discriminator had been measured *unenforceable*: the graded `dt` bounds only the outer iteration, and 14 of 18 naked solvers set `h = dt/M` with M chosen expressly to remove the stiffness, so the property those entries were built on was deleted rather than met. Batch 3 therefore drops step-size discriminators entirely. Each of its four entries states the process in a form that fixes it uniquely -- a divergence-form generator, a Stratonovich interpretation clause, a probability-flux Fokker-Planck equation -- and the plausible derivation drops one term, usually a noise-induced drift `(1/2) D'` or a conversion term `(1/2) sigma sigma'`. A solver that drops it is a *correct integrator of the wrong SDE*, so its error is structural: measured, D01's wrong branch is 111.4% off on the mean at the forced step, 114.6% with 25 internal substeps and essentially unchanged with 200. Refinement cannot reach it, which is the property batch 2 lacked. D03 is a deliberate *presentation control* on D01 -- the same mathematics under a different statement, with gates matched on purpose -- and D04 is a *route* control whose statement requires no derivation at all, so that a failure there measures whether the sophisticated route is punished rather than whether the mathematics is hard. Its own denominator so that batch 2's recorded 3-entry screen cannot move.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 3 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
