# Autonumerics Benchmark Report

_Generated 2026-12-21 19:04_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **53.0m**

## Executive summary

- **Problems:** 2 (0 PDE, 2 SDE); 2 with exact/reference ground truth.
- **Runs completed:** 2/2.
- **Pipeline self-reported pass (10/10):** 2/2 (100%).
- **Independently confirmed pass:** 2/2 (100% of independently-checkable problems).
- **OVERCLAIMS / BLOW-UPS:** none — every success the pipeline reported was independently confirmed.
- **Wrong plan won:** 0/2 — the winner was less accurate than another evaluated plan by more than the reference error (see *Every plan, graded*).

### Verdict distribution

| Verdict | Count | Share |
|---|---|---|
| PASS (verified) | 2 | 100% |

### Independently-verified pass rate by type and tier

| Type | Tier | N | Pipeline pass | Independently verified |
|---|---|---|---|---|
| PDE | Tier 1 | 0 | 0/0 | n/a |
| PDE | Tier 2 | 0 | 0/0 | n/a |
| PDE | Tier 3 | 0 | 0/0 | n/a |
| SDE | Tier 1 | 0 | 0/0 | n/a |
| SDE | Tier 2 | 0 | 0/0 | n/a |
| SDE | Tier 3 | 2 | 2/2 | 2/2 |

> Tier 1 is textbook material the reference manuals cover; Tier 2 needs care (boundary layers, indefinite operators, multi-D, guards); Tier 3 pushes beyond the manuals (shocks, fractional operators, stiffness, heavy-tailed sampling, chaos, and the hard-SDE additions: Feller-violated log-Heston, many-channel stiffness, superlinear/tamed drift, and blow-up/domain stability). Independently verified counts both exact/reference moment passes and stability (no blow-up) passes.

## Independent-verification discrepancies

None. Every pipeline self-score agreed with the independent ground-truth check.

## Full results

| ID | Slug | Type | Tier | Pipe | Best plan | Iters | Independent metric | Verdict | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| V1 | sde_jump_series_moderate | SDE | 3 | 10 | 1-exact-transition-conditional-cv | 3 | varErr=0.4%, meanErr=0.2% [hinge:1.3e-04] | PASS (verified) | 19.3m | $6.08 |
| V5 | sde_jump_series_common | SDE | 3 | 10 | 1-exact-logstep-conditional-stratified | 3 | varErr=0.9%, meanErr=0.0% [hinge:2.5e-04] | PASS (verified) | 20.4m | $6.85 |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `V1 sde_jump_series_moderate` (jump_beta_series) — **PASS (verified)**. An estimator entry, not a bias entry: the base is exactly samplable, so nothing here is a discretisation trap, and the whole margin is the variance of the estimator chosen for the hinge. Calibrated 2026-12-12 at the graded step and path count against a truth validated to 4e-13 by two independent deterministic routes, over 24 seeds, paired -- every estimator on the same seed, so each figure is a median of per-seed error ratios. The direct payoff average is 1.59% median, 3.17% p90 and 3.96% worst of 24; integrating the Gaussian out in closed form (manual rule 0b) earns 1.4x; enumerating the jump count with exact Poisson weights and the paths spread equally across counts, 5.6x; weighting the paths by each count's measured contribution, 15.3x; stratifying the jump sizes on top of that, 35.7x, at 0.0425% median. So the available margin is 35.7x and it comes in four steps, only the first of which the manual names -- and that first step is the one worth 1.4x. Euler-Maruyama at the graded 25 steps biases the hinge by 1.08% and no moment by more than 0.8%, so a solver that discretises rather than sampling the exact law still passes every gate: this entry cannot be won or lost on the step, which is what batch 2 was lost on. The gate is 8%, 2.0x above the direct average's worst of 24 seeds, so a correct naive solver is not failed: the margin here is the error ratio, as C2's and D04's were, and not a verdict cliff -- 0 of 24 seeds fail it on any of the five estimators. Single-seed readings are noise. On seed 42 the direct average lands at 0.178%, better than its own median by 9x, and the end-to-end grade of a scipy-free enumerating solver against it is 1.17x; wc4 reversed three of four single-seed verdicts once the baseline was resolved, and this entry must be read the same way. Independent: varErr=0.4%, meanErr=0.2% [hinge:1.3e-04].
- `V5 sde_jump_series_common` (jump_beta_series) — **PASS (verified)**. V1's rarity control, and the entry that corrected the hypothesis it was built to test before it was authored. It was proposed as a *negative* control: V1's margin was supposed to come from the payoff being carried by rare multi-jump paths, so at lambda = 1.5, where the payoff is carried by typical paths (P(X(1) > K) is 25.6% against 2.0%), the lever should have collapsed to 1x. Measured 2026-12-12 over 24 paired seeds, it does not: the ceiling halves, 35.7x to 18.4x, and the mechanism is the exact summability of a discrete latent, which does not care about the intensity. What rarity changes is how easily the margin is reached, and that part is large. The crude forms of the lever collapse here while they survive at V1: manual rule 0b goes 1.4x -> 0.9x (worse than doing nothing), enumerating with the paths spread equally across jump counts goes 5.6x -> 1.1x, and only the fully worked estimator -- counts enumerated, paths weighted by contribution, jump sizes stratified -- keeps half its margin, at 0.0104% median against the direct average's 0.310%. So the pre-registered expectation for this entry is NOT a null: it is that the margin reproduces at roughly half, and only for a solver that works the estimator all the way. The gate is 2.5%, 2.1x above the direct average's worst of 24 seeds (1.18%), the same multiple V1's 8% is above its own; 0 of 24 seeds fail it on any estimator. Euler-Maruyama at the graded step biases the hinge by 0.349% here. Read against V1: if the pipeline shows a margin on one and not the other, the difference is the draw lottery and the conclusion belongs to docs/selection-ceiling/. Independent: varErr=0.9%, meanErr=0.0% [hinge:2.5e-04].

## Scheme coverage and efficiency

Winning scheme among verified passes:

| Scheme (plan slug) | Times best |
|---|---|
| exact-transition-conditional-cv | 1 |
| exact-logstep-conditional-stratified | 1 |

- Mean solver-evaluator iterations per problem (summed over plans): 3.0.
- Mean wall time per completed run: 19.8m; max 20.4m.
- Pipeline cost, 2 of 2 completed runs priced: **$12.93** total, $6.46 mean, $6.85 max.

## Failures and errors

No failures, overclaims, blow-ups, run errors, or unverifiable results.

## Kernel provenance vs the independent verdict

What the pipeline's own kernel says its score rests on (`provenance`, from `verifylib/kernel/score.py`), against what the harness's independent check found. The kernel never sees the ground truth these verdicts are computed from, so agreement here is evidence and disagreement is a finding.

| kernel provenance | VERIFIED_PASS |
|---|---|
| analytic | 2 |

| problem | kernel score | provenance | tier | independent verdict |
|---|---|---|---|---|
| sde_jump_series_common | 10 | analytic | A | PASS (verified) |
| sde_jump_series_moderate | 10 | analytic | A | PASS (verified) |

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 0/2** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

| kernel provenance (per plan) | VERIFIED_PASS |
|---|---|
| analytic | 6 |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_jump_series_common | 1-exact-logstep-conditional-stratified * | 10.0 | analytic | - | 0.010 | PASS (verified) |
| sde_jump_series_common | 2-milstein-stratified-cv | 10.0 | analytic | - | 0.015 | PASS (verified) |
| sde_jump_series_common | 3-euler-maruyama | 10.0 | analytic | - | 0.036 | PASS (verified) |
| sde_jump_series_moderate | 1-exact-transition-conditional-cv * | 10.0 | analytic | - | 0.002 | PASS (verified) |
| sde_jump_series_moderate | 2-milstein | 10.0 | analytic | - | 0.166 | PASS (verified) |
| sde_jump_series_moderate | 3-euler-maruyama | 10.0 | analytic | - | 0.155 | PASS (verified) |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Ten suites, ten baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9), `notable` (9), `notable-hardened` (9), `win-candidates` (9), `win-candidates-2` (2), `win-candidates-3` (3) and `win-candidates-4` (4) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. `notable-hardened` is those same nine scenarios restated without their interpretive scaffolding -- the name, the structure of the equation, what the grading measures, which decision matters -- and with a tighter gate on the two entries where one is resolvable; it is a *different benchmark*, never a correction of `notable`, and the two are never merged. A run records its arm; two arms are never merged. `win-candidates` (docs/sde-win-candidates.md) is nine SDE entries authored to the shapes a win-pattern analysis of the other suites predicted a structured pipeline would beat a single completion on, each with *both* of its candidate branches measured by a reference solver before any baseline ran -- so its gates sit between a measured obvious scheme and a measured better one rather than at a suite default. Its own denominator for the same reason: a one-shot screen of all nine passed all nine, and folding that into another suite's pass rate would move what that rate is quoted against. `win-candidates-2` (docs/sde-win-candidates-2.md) is the correction to the one thing that screen did not control for: batch 1's winning techniques were the techniques `references/sde_manual.md` prescribes by name, and the screen hands the baseline that manual, so every margin was measured against a baseline that had been told the answer. Batch 2 is authored where the manual is silent or misdirects instead, and its screen is read the other way round -- the signal is whether one-shot's submitted *scheme* varies across repetitions, so agreement across reps kills an entry rather than confirming it. Its own denominator because batch 1's 9/9 is a recorded result that must not move. `win-candidates-3` (docs/sde-win-candidates-2.md Group A) is batch 2's stiff-drift subset: three scalar entries with additive noise, so the backward Kolmogorov equation gives their moments to a spread of 1e-9 or better and no Monte-Carlo error enters the truth. All three are graded on the *stationary variance at the forced step*, which is what separates an exponential integrator that matches the Ornstein-Uhlenbeck variance over the step from naive operator splitting -- the latter is wrong by 2 a h / (1 - e^{-2 a h}), a factor of 4.07 at a h = 2, even when the drift flow it splits off is exact. Each entry's mean gate is set deliberately loose, because on two of the three the mean does *not* separate the branches and on one of them the wrong scheme has the better mean. Its own denominator so that batch 2's recorded 2-entry screen cannot move. `win-candidates-4` (docs/win-candidates-4/) is batch 3, authored once `win-candidates-3`'s discriminator had been measured *unenforceable*: the graded `dt` bounds only the outer iteration, and 14 of 18 naked solvers set `h = dt/M` with M chosen expressly to remove the stiffness, so the property those entries were built on was deleted rather than met. Batch 3 therefore drops step-size discriminators entirely. Each of its four entries states the process in a form that fixes it uniquely -- a divergence-form generator, a Stratonovich interpretation clause, a probability-flux Fokker-Planck equation -- and the plausible derivation drops one term, usually a noise-induced drift `(1/2) D'` or a conversion term `(1/2) sigma sigma'`. A solver that drops it is a *correct integrator of the wrong SDE*, so its error is structural: measured, D01's wrong branch is 111.4% off on the mean at the forced step, 114.6% with 25 internal substeps and essentially unchanged with 200. Refinement cannot reach it, which is the property batch 2 lacked. D03 is a deliberate *presentation control* on D01 -- the same mathematics under a different statement, with gates matched on purpose -- and D04 is a *route* control whose statement requires no derivation at all, so that a failure there measures whether the sophisticated route is punished rather than whether the mathematics is hard. Its own denominator so that batch 2's recorded 3-entry screen cannot move.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 2 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
