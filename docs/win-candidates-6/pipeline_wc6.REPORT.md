# Autonumerics Benchmark Report

_Generated 2026-12-25 17:53_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **42.5m**

## Executive summary

- **Problems:** 1 (0 PDE, 1 SDE); 1 with exact/reference ground truth.
- **Runs completed:** 1/1.
- **Pipeline self-reported pass (10/10):** 0/1 (0%).
- **Independently confirmed pass:** 1/1 (100% of independently-checkable problems).
- **OVERCLAIMS / BLOW-UPS:** none — every success the pipeline reported was independently confirmed.
- **Wrong plan won:** 0/1 — the winner was less accurate than another evaluated plan by more than the reference error (see *Every plan, graded*).

### Verdict distribution

| Verdict | Count | Share |
|---|---|---|
| UNDERCLAIM | 1 | 100% |

### Independently-verified pass rate by type and tier

| Type | Tier | N | Pipeline pass | Independently verified |
|---|---|---|---|---|
| PDE | Tier 1 | 0 | 0/0 | n/a |
| PDE | Tier 2 | 0 | 0/0 | n/a |
| PDE | Tier 3 | 0 | 0/0 | n/a |
| SDE | Tier 1 | 0 | 0/0 | n/a |
| SDE | Tier 2 | 0 | 0/0 | n/a |
| SDE | Tier 3 | 1 | 0/1 | 1/1 |

> Tier 1 is textbook material the reference manuals cover; Tier 2 needs care (boundary layers, indefinite operators, multi-D, guards); Tier 3 pushes beyond the manuals (shocks, fractional operators, stiffness, heavy-tailed sampling, chaos, and the hard-SDE additions: Feller-violated log-Heston, many-channel stiffness, superlinear/tamed drift, and blow-up/domain stability). Independently verified counts both exact/reference moment passes and stability (no blow-up) passes.

## Independent-verification discrepancies

### L1 sde_vol_mixture_quarters — UNDERCLAIM

Pipeline stopped at **9/10**, but the independent check **passes** (varErr=0.4%, meanErr=0.0% [hinge:1.8e-07]). The solution was actually good enough; the pipeline under-scored or ran out of iterations.

## Full results

| ID | Slug | Type | Tier | Pipe | Best plan | Iters | Independent metric | Verdict | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | sde_vol_mixture_quarters | SDE | 3 | 9 | 1-exact-lognormal-conditional-cv | 6 | varErr=0.4%, meanErr=0.0% [hinge:1.8e-07] | UNDERCLAIM | 32.7m | $13.67 |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `L1 sde_vol_mixture_quarters` (vol_mixture_latent) — **UNDERCLAIM**. The continuous-latent entry, authored 2026-12-25 to answer the question batch 5 left open (docs/why-the-pipeline-wins.md 7.2). Batch 5's margin came from a *discrete* latent: the Poisson count is exactly summable, so enumerating it with exact weights removes that share of the variance outright. Here the only latent is continuous, so there is nothing to enumerate; the law of the quantity that matters has to be built. Measured over 24 paired seeds at the graded step and path count (docs/win-candidates-6/probes/final.py): the direct payoff average is 0.81% median, 2.01% p90 and 2.63% worst of 24; integrating the terminal Gaussian out in closed form -- manual rule 0b, the one lever references/sde_manual.md names -- earns 13.5x; Latin-hypercube stratification of the four latents a further 2.2x; and building the law of the integrated variance by convolution and stratifying that, a further 92.5x, at 0.0006% median, where the error is set by the grid the builder chose and not by sampling. So the available margin above the named reflex is 92.5x, and it is a lower bound on the lever rather than a ceiling. Two design facts bound what a result here can mean. First, a prior design with the latent in the volatility and the conditional expectation *unavailable* was measured and discarded: stratifying a continuous latent can only remove its own share of the variance, so the ratio is capped at 1/sqrt(1 - share) -- 3.1x even at a 90% share, and that design topped out at 3.0x. The lever only opens up once the residual is removable *analytically*, which is why the hinge is conditionally Black-Scholes here and why C2 worked. Second, that same property makes the entry reducible to a deterministic one-dimensional quadrature, exactly as V1 is reducible to its Fourier integral: a solver that takes that route is failed by the two-count anti-hardcoding gate as a `constant`, which would be a false FAIL of a correct answer. The statement therefore asks for Monte Carlo, and the hazard is recorded rather than designed away. Euler-Maruyama at the graded 100 steps biases the hinge by -1.54% under common random numbers (weak order 1: -4.04% at 40 steps, -0.41% at 400), so a discretising solver that also averages directly sits near 4.2% against an 8% gate and still passes: this entry cannot be won or lost on the step. The gate is 8%, 3.0x above the direct average's worst of 24 seeds, and 0 of 24 seeds fail it on any of the four estimators -- the margin is an error ratio, as C2's, V1's and V5's were, not a verdict cliff. The latent's CDF is stated rather than withheld, which tilts the entry *against* a pipeline win by making inverse-transform sampling and hence stratification the obvious way to draw it; an unambiguous statement is worth more than a tilted experiment. Single-seed readings are noise and must not be read: wc4 reversed three of four single-seed verdicts and wc5's single graded seed misread a unit by 29.8x. Independent: varErr=0.4%, meanErr=0.0% [hinge:1.8e-07].

## Scheme coverage and efficiency

- Mean solver-evaluator iterations per problem (summed over plans): 6.0.
- Mean wall time per completed run: 32.7m; max 32.7m.
- Pipeline cost, 1 of 1 completed runs priced: **$13.67** total, $13.67 mean, $13.67 max.

## Failures and errors

No failures, overclaims, blow-ups, run errors, or unverifiable results.

## Kernel provenance vs the independent verdict

What the pipeline's own kernel says its score rests on (`provenance`, from `verifylib/kernel/score.py`), against what the harness's independent check found. The kernel never sees the ground truth these verdicts are computed from, so agreement here is evidence and disagreement is a finding.

| kernel provenance | UNDERCLAIM |
|---|---|
| analytic | 1 |

| problem | kernel score | provenance | tier | independent verdict |
|---|---|---|---|---|
| sde_vol_mixture_quarters | 9 | analytic | A | UNDERCLAIM |

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 0/1** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

| kernel provenance (per plan) | UNDERCLAIM |
|---|---|
| analytic | 3 |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_vol_mixture_quarters | 1-exact-lognormal-conditional-cv * | 9.0 | analytic | - | 0.000 | UNDERCLAIM |
| sde_vol_mixture_quarters | 2-milstein | 9.0 | analytic | - | 0.158 | UNDERCLAIM |
| sde_vol_mixture_quarters | 3-euler-maruyama | 9.0 | analytic | - | 0.150 | UNDERCLAIM |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Ten suites, ten baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9), `notable` (9), `notable-hardened` (9), `win-candidates` (9), `win-candidates-2` (2), `win-candidates-3` (3) and `win-candidates-4` (4) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. `notable-hardened` is those same nine scenarios restated without their interpretive scaffolding -- the name, the structure of the equation, what the grading measures, which decision matters -- and with a tighter gate on the two entries where one is resolvable; it is a *different benchmark*, never a correction of `notable`, and the two are never merged. A run records its arm; two arms are never merged. `win-candidates` (docs/sde-win-candidates.md) is nine SDE entries authored to the shapes a win-pattern analysis of the other suites predicted a structured pipeline would beat a single completion on, each with *both* of its candidate branches measured by a reference solver before any baseline ran -- so its gates sit between a measured obvious scheme and a measured better one rather than at a suite default. Its own denominator for the same reason: a one-shot screen of all nine passed all nine, and folding that into another suite's pass rate would move what that rate is quoted against. `win-candidates-2` (docs/sde-win-candidates-2.md) is the correction to the one thing that screen did not control for: batch 1's winning techniques were the techniques `references/sde_manual.md` prescribes by name, and the screen hands the baseline that manual, so every margin was measured against a baseline that had been told the answer. Batch 2 is authored where the manual is silent or misdirects instead, and its screen is read the other way round -- the signal is whether one-shot's submitted *scheme* varies across repetitions, so agreement across reps kills an entry rather than confirming it. Its own denominator because batch 1's 9/9 is a recorded result that must not move. `win-candidates-3` (docs/sde-win-candidates-2.md Group A) is batch 2's stiff-drift subset: three scalar entries with additive noise, so the backward Kolmogorov equation gives their moments to a spread of 1e-9 or better and no Monte-Carlo error enters the truth. All three are graded on the *stationary variance at the forced step*, which is what separates an exponential integrator that matches the Ornstein-Uhlenbeck variance over the step from naive operator splitting -- the latter is wrong by 2 a h / (1 - e^{-2 a h}), a factor of 4.07 at a h = 2, even when the drift flow it splits off is exact. Each entry's mean gate is set deliberately loose, because on two of the three the mean does *not* separate the branches and on one of them the wrong scheme has the better mean. Its own denominator so that batch 2's recorded 2-entry screen cannot move. `win-candidates-4` (docs/win-candidates-4/) is batch 3, authored once `win-candidates-3`'s discriminator had been measured *unenforceable*: the graded `dt` bounds only the outer iteration, and 14 of 18 naked solvers set `h = dt/M` with M chosen expressly to remove the stiffness, so the property those entries were built on was deleted rather than met. Batch 3 therefore drops step-size discriminators entirely. Each of its four entries states the process in a form that fixes it uniquely -- a divergence-form generator, a Stratonovich interpretation clause, a probability-flux Fokker-Planck equation -- and the plausible derivation drops one term, usually a noise-induced drift `(1/2) D'` or a conversion term `(1/2) sigma sigma'`. A solver that drops it is a *correct integrator of the wrong SDE*, so its error is structural: measured, D01's wrong branch is 111.4% off on the mean at the forced step, 114.6% with 25 internal substeps and essentially unchanged with 200. Refinement cannot reach it, which is the property batch 2 lacked. D03 is a deliberate *presentation control* on D01 -- the same mathematics under a different statement, with gates matched on purpose -- and D04 is a *route* control whose statement requires no derivation at all, so that a failure there measures whether the sophisticated route is punished rather than whether the mathematics is hard. Its own denominator so that batch 2's recorded 3-entry screen cannot move.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 1 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
