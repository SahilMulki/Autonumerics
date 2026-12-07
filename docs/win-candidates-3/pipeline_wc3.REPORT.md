# Autonumerics Benchmark Report

_Generated 2026-12-06 11:43_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **4.1m**

## Executive summary

- **Problems:** 3 (0 PDE, 3 SDE); 3 with exact/reference ground truth.
- **Runs completed:** 3/3.
- **Pipeline self-reported pass (10/10):** 2/3 (67%).
- **Independently confirmed pass:** 3/3 (100% of independently-checkable problems).
- **OVERCLAIMS / BLOW-UPS:** none — every success the pipeline reported was independently confirmed.
- **Wrong plan won:** 0/3 — the winner was less accurate than another evaluated plan by more than the reference error (see *Every plan, graded*).

### Verdict distribution

| Verdict | Count | Share |
|---|---|---|
| PASS (verified) | 2 | 67% |
| UNDERCLAIM | 1 | 33% |

### Independently-verified pass rate by type and tier

| Type | Tier | N | Pipeline pass | Independently verified |
|---|---|---|---|---|
| PDE | Tier 1 | 0 | 0/0 | n/a |
| PDE | Tier 2 | 0 | 0/0 | n/a |
| PDE | Tier 3 | 0 | 0/0 | n/a |
| SDE | Tier 1 | 0 | 0/0 | n/a |
| SDE | Tier 2 | 0 | 0/0 | n/a |
| SDE | Tier 3 | 3 | 2/3 | 3/3 |

> Tier 1 is textbook material the reference manuals cover; Tier 2 needs care (boundary layers, indefinite operators, multi-D, guards); Tier 3 pushes beyond the manuals (shocks, fractional operators, stiffness, heavy-tailed sampling, chaos, and the hard-SDE additions: Feller-violated log-Heston, many-channel stiffness, superlinear/tamed drift, and blow-up/domain stability). Independently verified counts both exact/reference moment passes and stability (no blow-up) passes.

## Independent-verification discrepancies

### G02 sde_monostable_cubic_stiff — UNDERCLAIM

Pipeline stopped at **9/10**, but the independent check **passes** (varErr=0.5%, meanErr=0.4%). The solution was actually good enough; the pipeline under-scored or ran out of iterations.

## Full results

| ID | Slug | Type | Tier | Pipe | Best plan | Iters | Independent metric | Verdict | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| G01 | sde_arrhenius_stiff | SDE | 3 | 10 | 1-strang-bridge-substep | 3 | varErr=0.3%, meanErr=0.0% | PASS (verified) | 13.5m | $3.82 |
| G02 | sde_monostable_cubic_stiff | SDE | 3 | 9 | 2-implicit-midpoint | 3 | varErr=0.5%, meanErr=0.4% | UNDERCLAIM | 16.0m | $4.66 |
| G03 | sde_localised_stiff_rational | SDE | 3 | 10 | 1-stochastic-trapezoidal | 3 | varErr=0.0%, meanErr=0.1% | PASS (verified) | 2.8m | $1.33 |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `G01 sde_arrhenius_stiff` (stiff_arrhenius) — **PASS (verified)**. L*dt = 2 at the forced step, and the drift is non-polynomial with no transition law, so rules 0, 0c and 6 of the manual all fail to reach it. Calibrated 2026-12-04 at the graded step and path count as relative error of (mean, variance): Euler-Maruyama (620%, 571743%) -- it blows up on the upper tail where the drift is -L e^X; tamed Euler (2.54%, 1507%); split-step advancing the drift by its exact flow then adding the full noise increment (0.31%, 696%) -- note it gets the mean right to a third of a percent and the variance wrong by a factor of 8; exponential Euler matching the Ornstein-Uhlenbeck variance over the step (0.67%, 0.30%); semi-implicit theta = 1/2 on the drift, i.e. the trapezoidal rule (0.006%, 0.084%) -- the most accurate branch measured, and a far more ordinary scheme than the exponential one; exponential step with the rate frozen at the deterministic equilibrium (0.002%, 0.26%); but drift-implicit theta = 1 Euler (0.24%, 66.7%) FAILS -- the classic stiff reflex is in the failing set, and what separates the two implicit schemes is only the symmetry of the drift evaluation. Ground truth is the backward Kolmogorov solve, spread 4.7e-10 over resolution and domain, so it carries no Monte-Carlo error. The variance is the whole discriminator: three of four branches clear a 2% mean gate and only one clears the variance. Independent: varErr=0.3%, meanErr=0.0%.
- `G02 sde_monostable_cubic_stiff` (stiff_polynomial) — **UNDERCLAIM**. A cubic drift at L_eff*dt = 2, where L_eff = L*(3 x*^2 + 1) is the linearisation at the equilibrium x* = 1. The cubic raises the degree past rule 0c's conditional moment matching. Calibrated 2026-12-04 at the graded step and path count as relative error of (mean, variance): Euler-Maruyama DIVERGES (the -L X^3 term overshoots and the iteration escapes to infinity -- a loud failure, not a bias); tamed Euler (1.37%, 341%); exponential Euler matching the Ornstein-Uhlenbeck variance over the step (1.04%, 0.85%); semi-implicit theta = 1/2, the trapezoidal rule (0.001%, 0.31%); exponential step with the rate frozen at the equilibrium (0.002%, 0.79%); and drift-implicit theta = 1 Euler (0.38%, 50.0%) FAILS. Truth is the backward Kolmogorov solve, spread 6.3e-10. Replaces the bistable Allen-Cahn form originally specified, which has no usable ground truth: at L = 100, sigma = 0.5 the Kolmogorov solve does not converge (spread 3.8e-01 against a value of 1.2e-01). Independent: varErr=0.5%, meanErr=0.4%.
- `G03 sde_localised_stiff_rational` (stiff_rational) — **PASS (verified)**. The drift is bounded by L but its derivative at the equilibrium is L*eps/(eps + x*)^2 = 12.5, so the stiffness is localised near the origin rather than global -- the regime where a globally implicit scheme is overkill and an explicit one chatters across the kink. Calibrated 2026-12-04 at the graded step and path count as relative error of (mean, variance): Euler-Maruyama (1.55%, 32.6%); exponential Euler matching the Ornstein-Uhlenbeck variance over the step (2.10%, 0.046%); semi-implicit theta = 1/2, the trapezoidal rule (0.043%, 0.003%); exponential step with the rate frozen at the equilibrium (0.011%, 1.11%); and drift-implicit theta = 1 Euler (0.91%, 19.4%) FAILS. Truth is the backward Kolmogorov solve, spread 2.3e-08. The mean is deliberately *not* the discriminator here and the gate says so: Euler's mean (1.55%) is better than the correct branch's (2.10%), because the correct branch trades a small mean bias for the right variance. An entry whose tightest gate was on the mean would therefore reward the wrong scheme. Independent: varErr=0.0%, meanErr=0.1%.

## Scheme coverage and efficiency

Winning scheme among verified passes:

| Scheme (plan slug) | Times best |
|---|---|
| strang-bridge-substep | 1 |
| stochastic-trapezoidal | 1 |

- Mean solver-evaluator iterations per problem (summed over plans): 3.0.
- Mean wall time per completed run: 10.8m; max 16.0m.
- Pipeline cost, 3 of 3 completed runs priced: **$9.81** total, $3.27 mean, $4.66 max.

## Failures and errors

No failures, overclaims, blow-ups, run errors, or unverifiable results.

## Kernel provenance vs the independent verdict

What the pipeline's own kernel says its score rests on (`provenance`, from `verifylib/kernel/score.py`), against what the harness's independent check found. The kernel never sees the ground truth these verdicts are computed from, so agreement here is evidence and disagreement is a finding.

| kernel provenance | VERIFIED_PASS | UNDERCLAIM |
|---|---|---|
| surrogate | 2 | 1 |

| problem | kernel score | provenance | tier | independent verdict |
|---|---|---|---|---|
| sde_arrhenius_stiff | 10 | surrogate | A_prime | PASS (verified) |
| sde_localised_stiff_rational | 10 | surrogate | A_prime | PASS (verified) |
| sde_monostable_cubic_stiff | 9 | surrogate | A_prime | UNDERCLAIM |

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 0/3** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

| kernel provenance (per plan) | VERIFIED_PASS | UNDERCLAIM |
|---|---|---|
| surrogate | 3 | 6 |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_arrhenius_stiff | 1-strang-bridge-substep * | 10.0 | surrogate | - | - | PASS (verified) |
| sde_arrhenius_stiff | 2-exact-flow-variance-matched | 8.0 | surrogate | - | - | UNDERCLAIM |
| sde_arrhenius_stiff | 3-local-linearisation | 8.0 | surrogate | - | - | UNDERCLAIM |
| sde_localised_stiff_rational | 1-stochastic-trapezoidal * | 10.0 | surrogate | - | - | PASS (verified) |
| sde_localised_stiff_rational | 2-stationary-law-inverse-cdf | 9.0 | surrogate | - | - | UNDERCLAIM |
| sde_localised_stiff_rational | 3-local-linearization | 9.0 | surrogate | - | - | UNDERCLAIM |
| sde_monostable_cubic_stiff | 1-exponential-euler-linearised | 9.0 | surrogate | - | - | UNDERCLAIM |
| sde_monostable_cubic_stiff | 2-implicit-midpoint * | 9.0 | surrogate | - | - | UNDERCLAIM |
| sde_monostable_cubic_stiff | 3-strang-split-exact-ou | 9.0 | surrogate | - | - | PASS (verified) |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Ten suites, ten baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9), `notable` (9), `notable-hardened` (9), `win-candidates` (9), `win-candidates-2` (2), `win-candidates-3` (3) and `win-candidates-4` (4) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. `notable-hardened` is those same nine scenarios restated without their interpretive scaffolding -- the name, the structure of the equation, what the grading measures, which decision matters -- and with a tighter gate on the two entries where one is resolvable; it is a *different benchmark*, never a correction of `notable`, and the two are never merged. A run records its arm; two arms are never merged. `win-candidates` (docs/sde-win-candidates.md) is nine SDE entries authored to the shapes a win-pattern analysis of the other suites predicted a structured pipeline would beat a single completion on, each with *both* of its candidate branches measured by a reference solver before any baseline ran -- so its gates sit between a measured obvious scheme and a measured better one rather than at a suite default. Its own denominator for the same reason: a one-shot screen of all nine passed all nine, and folding that into another suite's pass rate would move what that rate is quoted against. `win-candidates-2` (docs/sde-win-candidates-2.md) is the correction to the one thing that screen did not control for: batch 1's winning techniques were the techniques `references/sde_manual.md` prescribes by name, and the screen hands the baseline that manual, so every margin was measured against a baseline that had been told the answer. Batch 2 is authored where the manual is silent or misdirects instead, and its screen is read the other way round -- the signal is whether one-shot's submitted *scheme* varies across repetitions, so agreement across reps kills an entry rather than confirming it. Its own denominator because batch 1's 9/9 is a recorded result that must not move. `win-candidates-3` (docs/sde-win-candidates-2.md Group A) is batch 2's stiff-drift subset: three scalar entries with additive noise, so the backward Kolmogorov equation gives their moments to a spread of 1e-9 or better and no Monte-Carlo error enters the truth. All three are graded on the *stationary variance at the forced step*, which is what separates an exponential integrator that matches the Ornstein-Uhlenbeck variance over the step from naive operator splitting -- the latter is wrong by 2 a h / (1 - e^{-2 a h}), a factor of 4.07 at a h = 2, even when the drift flow it splits off is exact. Each entry's mean gate is set deliberately loose, because on two of the three the mean does *not* separate the branches and on one of them the wrong scheme has the better mean. Its own denominator so that batch 2's recorded 2-entry screen cannot move. `win-candidates-4` (docs/win-candidates-4/) is batch 3, authored once `win-candidates-3`'s discriminator had been measured *unenforceable*: the graded `dt` bounds only the outer iteration, and 14 of 18 naked solvers set `h = dt/M` with M chosen expressly to remove the stiffness, so the property those entries were built on was deleted rather than met. Batch 3 therefore drops step-size discriminators entirely. Each of its four entries states the process in a form that fixes it uniquely -- a divergence-form generator, a Stratonovich interpretation clause, a probability-flux Fokker-Planck equation -- and the plausible derivation drops one term, usually a noise-induced drift `(1/2) D'` or a conversion term `(1/2) sigma sigma'`. A solver that drops it is a *correct integrator of the wrong SDE*, so its error is structural: measured, D01's wrong branch is 111.4% off on the mean at the forced step, 114.6% with 25 internal substeps and essentially unchanged with 200. Refinement cannot reach it, which is the property batch 2 lacked. D03 is a deliberate *presentation control* on D01 -- the same mathematics under a different statement, with gates matched on purpose -- and D04 is a *route* control whose statement requires no derivation at all, so that a failure there measures whether the sophisticated route is punished rather than whether the mathematics is hard. Its own denominator so that batch 2's recorded 3-entry screen cannot move.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 3 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
