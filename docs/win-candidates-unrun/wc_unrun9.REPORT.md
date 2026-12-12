# Autonumerics Benchmark Report

_Generated 2026-12-11 14:56_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **108.3m**

## Executive summary

- **Problems:** 9 (0 PDE, 9 SDE); 9 with exact/reference ground truth.
- **Runs completed:** 8/9.
- **Pipeline self-reported pass (10/10):** 5/9 (56%).
- **Independently confirmed pass:** 8/9 (89% of independently-checkable problems).
- **OVERCLAIMS / BLOW-UPS:** none — every success the pipeline reported was independently confirmed.
- **Wrong plan won:** 1/9 — the winner was less accurate than another evaluated plan by more than the reference error (see *Every plan, graded*).

### Verdict distribution

| Verdict | Count | Share |
|---|---|---|
| PASS (verified) | 5 | 56% |
| UNDERCLAIM | 3 | 33% |
| RUN ERROR | 1 | 11% |

### Independently-verified pass rate by type and tier

| Type | Tier | N | Pipeline pass | Independently verified |
|---|---|---|---|---|
| PDE | Tier 1 | 0 | 0/0 | n/a |
| PDE | Tier 2 | 0 | 0/0 | n/a |
| PDE | Tier 3 | 0 | 0/0 | n/a |
| SDE | Tier 1 | 0 | 0/0 | n/a |
| SDE | Tier 2 | 0 | 0/0 | n/a |
| SDE | Tier 3 | 9 | 5/9 | 8/9 |

> Tier 1 is textbook material the reference manuals cover; Tier 2 needs care (boundary layers, indefinite operators, multi-D, guards); Tier 3 pushes beyond the manuals (shocks, fractional operators, stiffness, heavy-tailed sampling, chaos, and the hard-SDE additions: Feller-violated log-Heston, many-channel stiffness, superlinear/tamed drift, and blow-up/domain stability). Independently verified counts both exact/reference moment passes and stability (no blow-up) passes.

## Independent-verification discrepancies

### W02 sde_engel_chain — UNDERCLAIM

Pipeline stopped at **8/10**, but the independent check **passes** (ok). The solution was actually good enough; the pipeline under-scored or ran out of iterations.

### W04 sde_gompertz_stiff_log — UNDERCLAIM

Pipeline stopped at **9/10**, but the independent check **passes** (ok). The solution was actually good enough; the pipeline under-scored or ran out of iterations.

### W05 sde_dufresne_functional — UNDERCLAIM

Pipeline stopped at **6/10**, but the independent check **passes** (ok). The solution was actually good enough; the pipeline under-scored or ran out of iterations.

## Full results

| ID | Slug | Type | Tier | Pipe | Best plan | Iters | Independent metric | Verdict | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 | sde_delay_additive_noninteger | SDE | 3 | 9 | 1-exact-gaussian-kernel | 4 | varErr=0.1%, meanErr=0.0% | RUN ERROR | 60.0m | — |
| D03 | sde_flux_form_fokker_planck | SDE | 3 | 10 | 3-milstein-substepped | 3 | varErr=0.0%, meanErr=0.1% | PASS (verified) | 12.6m | $4.27 |
| W02 | sde_engel_chain | SDE | 3 | 8 | 2-milstein-ce-levy-area | 7 | ok | UNDERCLAIM | 14.4m | $7.48 |
| W03 | sde_verhulst_logistic | SDE | 3 | 10 | 1-pathwise-representation | 3 | ok | PASS (verified) | 24.0m | $4.78 |
| W04 | sde_gompertz_stiff_log | SDE | 3 | 9 | 3-implicit-log-euler | 6 | ok | UNDERCLAIM | 12.1m | $5.74 |
| W05 | sde_dufresne_functional | SDE | 3 | 6 | 2-strang-exact-gbm-factor | 6 | ok | UNDERCLAIM | 12.3m | $5.55 |
| W08 | sde_double_barrier_monitoring | SDE | 3 | 10 | 1-exact-endpoint-bridge | 3 | funcErr[survival:8.5e-04] | PASS (verified) | 11.1m | $4.54 |
| W10 | sde_cir_integrated_bond | SDE | 3 | 10 | 2-exact-chi2-bessel-bridge-cv | 3 | funcErr[bond:1.6e-06] | PASS (verified) | 24.4m | $5.62 |
| W15 | sde_hawkes_near_critical | SDE | 3 | 10 | 2-heun-tau-leap-cv | 3 | funcErr[E_N:1.4e-03 E_lambda:1.7e-04] | PASS (verified) | 18.5m | $4.98 |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `C1 sde_delay_additive_noninteger` (stochastic_delay) — **RUN ERROR**. tau / dt = 0.25 / 0.04 = 6.25 at the graded step, so X(t - tau) never sits on the grid and the interpolation of the delayed value is part of the scheme -- something the manual says nothing about, and something rules 0/0b/0c cannot reach because a delay equation has no transition law. Additive noise makes the solution Gaussian, so both moments are closed form through the deterministic delay equation and the fundamental solution, and it also collapses the manual's rules 1 and 2 to nothing: Euler and Milstein coincide. Calibrated 2026-12-04 at the graded step, as relative error of (mean, variance): first-order Euler with the last grid point at or before t - tau (10.11%, 6.45%), with the nearest grid point (1.99%, 1.29%), with linear interpolation (3.98%, 2.54%); the trapezoid rule on the delay term -- whose two endpoints are both history, so it needs no predictor and is still explicit -- with the same linear interpolation (0.016%, 0.026%). Note the non-monotonicity: better interpolation at first order is WORSE here, because the lookup error partly cancels Euler's own. Only the combination of second order and interpolation lands, which is the F4 method lottery this batch screens for rather than a gradient a solver can climb. Independent: varErr=0.1%, meanErr=0.0%.
- `D03 sde_flux_form_fokker_planck` (noise_induced_drift) — **PASS (verified)**. D01's mathematics under a different presentation -- a probability-flux Fokker-Planck equation rather than a divergence-form generator -- at different parameters and with D decreasing instead of increasing, so the dropped term points the other way. It is the presentation control: matched gates to D01 on purpose, because a control whose gates differ is not a control. Calibrated 2026-12-05 at the graded step and path count, 3 seeds averaged, as relative error of (mean, variance): Euler-Maruyama on the correct coefficients (0.70%, 2.11%) PASS; Milstein (0.46%, 1.58%) PASS; Euler with 25 internal substeps (0.15%, 0.33%) PASS; but dropping (1/2) D' (44.66%, 24.55%) FAILS and is unmoved by 25 internal substeps (45.17%, 26.91%); Heun on the correct Ito coefficients (26.31%, 12.52%) also FAILS, by the same Stratonovich-consistency mechanism as in D01. Both moments separate here, unlike D01 where only the mean does. Independent: varErr=0.0%, meanErr=0.1%.
- `W02 sde_engel_chain` (iterated_integral) — **UNDERCLAIM**. Four states driven by two Brownian channels, the last of them a triple iterated integral. Euler-Maruyama drops the symmetric part of every within-step iterated integral; Milstein keeps it, and needs no Levy area to do so because the symmetric part is a function of the increments alone. Measured at the graded step: Euler 12.24%, Milstein 7.56%, against a gate of 10%. Independent: ok.
- `W03 sde_verhulst_logistic` (reducible_nonlinear) — **PASS (verified)**. Quadratic drift with multiplicative noise at sigma = 1.5. The Bernoulli substitution Y = 1/X linearises it exactly, leaving only a time integral of a stochastic exponential to quadrature. Measured at the graded step: Euler 22.45%, Milstein 6.33%, the exact form with a trapezoidal quadrature 1.58%, against a 3% gate. Independent: ok.
- `W04 sde_gompertz_stiff_log` (reducible_nonlinear) — **UNDERCLAIM**. X log X drift with b = 50, so b*dt = 2 at the graded step and an explicit scheme is outside its stability region. The logarithm satisfies a linear Ornstein-Uhlenbeck equation, which an exponential integrator solves with no stability constraint at all. Measured at the graded step: Euler on X 41.4%, the log-space exponential integrator 4.88%, against a 10% gate. Independent: ok.
- `W05 sde_dufresne_functional` (reducible_nonlinear) — **UNDERCLAIM**. Variation of constants solves this one exactly, leaving Dufresne's exponential functional of Brownian motion to quadrature. The widest technique gap in the suite: measured at the graded step, Euler 20.23%, Milstein 8.56%, the integrating factor 0.52% -- a 39x and a 16x lift, against a 3% gate. Independent: ok.
- `W08 sde_double_barrier_monitoring` (barrier_monitoring) — **PASS (verified)**. The diffusion is exactly samplable, so the entire error is the barrier monitoring. Checking the barrier once per step biases survival high at the Broadie-Glasserman-Kou rate O(sqrt(dt)); the per-step Brownian-bridge crossing probability removes it. Measured at the graded step: grid monitoring is 48.70% high, the bridge 0.25%, against a 2% gate -- a 193x separation and the widest in the suite. Independent: funcErr[survival:8.5e-04].
- `W10 sde_cir_integrated_bond` (integrated_cir) — **PASS (verified)**. The gate sits BELOW the sampling floor, so the discriminator is variance reduction rather than scheme choice. Measured over 32 seeds at the graded 400k paths and dt=0.04, with the exact non-central chi-square transition and a trapezoid: the plain mean has sd 0.0299%, a control variate on int_0^1 r dt (whose mean is exactly theta*T here, since r0 == theta) has sd 0.0086%, and adding the quadratic control (E[Ihat^2] from the CIR covariance) has sd 0.0014%. The trapezoid bias at this step is -0.0018% +/- 0.0015%, i.e. not resolvable from zero, so nothing but noise stands between a solver and the gate. Against the 0.01% gate, and counting the two-path-count consistency band of 3x tol as well, the pass rates are plain 6.2%, linear control variate 81.2%, quadratic 100%; under the screen's median of 3 reps that is about 1%, 93% and 100%. Euler-with-truncation and a left-point sum, the earlier discriminator, is 1.39% out and now fails on bias alone. Independent: funcErr[bond:1.6e-06].
- `W15 sde_hawkes_near_critical` (self_exciting) — **PASS (verified)**. Branching ratio a/beta = 0.9, so the stationary intensity is ten times the baseline and any bias in the jump sampler is amplified by the same 1/(1 - a/beta). One Bernoulli draw per step cannot place two jumps in a step and misses the within-step self-excitation entirely; exact thinning has no step-size error at all. Measured at the graded step: per-step Bernoulli puts E[lambda_T] 2.66% out, thinning 0.035%, against a 1% gate. Independent: funcErr[E_N:1.4e-03 E_lambda:1.7e-04].

## Scheme coverage and efficiency

Winning scheme among verified passes:

| Scheme (plan slug) | Times best |
|---|---|
| pathwise-representation | 1 |
| exact-endpoint-bridge | 1 |
| exact-chi2-bessel-bridge-cv | 1 |
| heun-tau-leap-cv | 1 |
| milstein-substepped | 1 |

- Mean solver-evaluator iterations per problem (summed over plans): 4.2.
- Mean wall time per completed run: 16.2m; max 24.4m.
- Pipeline cost, 8 of 8 completed runs priced: **$42.97** total, $5.37 mean, $7.48 max.

## Error vs work

Each row is one solve of the winning plan at a declared resolution. `evals = paths x steps x stages` is the language-free work axis: `stages` is the plan's *declared* scheme family's cost per step, so a family that is not declared counts as 1 and says so. The slope is the least-squares log-log fit of error against work over the series, reported only where three or more points resolve it.

**W02 sde_engel_chain** — scheme milstein (declared); d log err / d log evals = -0.50; observed order in dt = 0.50

| dt | steps | paths | stages | evals | rel err | solve s | graded |
|---|---|---|---|---|---|---|---|
| 0.04 | 25 | 20000 | 1 | 500000 | 7.558e-02 | 0.007 | * |
| 0.02 | 50 | 20000 | 1 | 1e+06 | 5.318e-02 | 0.013 |  |
| 0.01 | 100 | 20000 | 1 | 2e+06 | 3.766e-02 | 0.025 |  |

**W03 sde_verhulst_logistic** — scheme other (default); d log err / d log evals = -1.01; observed order in dt = 1.01

> The stage count for this series is a **default of 1**, not a declared one: the plan's scheme family is other, which carries no cost per step. `evals` is therefore a **lower bound** on this plan's work, so any comparison against a scheme whose stages are known understates this one's cost.

| dt | steps | paths | stages | evals | rel err | solve s | graded |
|---|---|---|---|---|---|---|---|
| 0.04 | 25 | 20000 | 1 | 500000 | 1.539e-02 | 0.029 | * |
| 0.02 | 50 | 20000 | 1 | 1e+06 | 7.718e-03 | 0.060 |  |
| 0.01 | 100 | 20000 | 1 | 2e+06 | 3.810e-03 | 0.114 |  |

**W04 sde_gompertz_stiff_log** — scheme implicit (declared); d log err / d log evals = -0.88; observed order in dt = 0.88

| dt | steps | paths | stages | evals | rel err | solve s | graded |
|---|---|---|---|---|---|---|---|
| 0.04 | 25 | 20000 | 1 | 500000 | 4.884e-02 | 0.011 | * |
| 0.02 | 50 | 20000 | 1 | 1e+06 | 2.739e-02 | 0.021 |  |
| 0.01 | 100 | 20000 | 1 | 2e+06 | 1.432e-02 | 0.041 |  |

**W05 sde_dufresne_functional** — scheme other (default); d log err / d log evals = -0.99; observed order in dt = 0.99

> The stage count for this series is a **default of 1**, not a declared one: the plan's scheme family is other, which carries no cost per step. `evals` is therefore a **lower bound** on this plan's work, so any comparison against a scheme whose stages are known understates this one's cost.

| dt | steps | paths | stages | evals | rel err | solve s | graded |
|---|---|---|---|---|---|---|---|
| 0.04 | 25 | 20000 | 1 | 500000 | 5.188e-03 | 0.004 | * |
| 0.02 | 50 | 20000 | 1 | 1e+06 | 2.649e-03 | 0.008 |  |
| 0.01 | 100 | 20000 | 1 | 2e+06 | 1.320e-03 | 0.016 |  |

**W08 sde_double_barrier_monitoring** — scheme exact-transition (declared)

| dt | steps | paths | stages | evals | rel err | solve s | graded |
|---|---|---|---|---|---|---|---|
| 0.04 | 25 | 125000 | 1 | 3.125e+06 | 1.119e-03 | 0.060 |  |
| 0.04 | 25 | 500000 | 1 | 1.25e+07 | 8.470e-04 | 0.256 | * |

**W10 sde_cir_integrated_bond** — scheme exact-transition (declared)

| dt | steps | paths | stages | evals | rel err | solve s | graded |
|---|---|---|---|---|---|---|---|
| 0.04 | 25 | 100000 | 1 | 2.5e+06 | 1.605e-05 | 0.373 |  |
| 0.04 | 25 | 400000 | 1 | 1e+07 | 1.560e-06 | 1.610 | * |

**W15 sde_hawkes_near_critical** — scheme other (default)

> The stage count for this series is a **default of 1**, not a declared one: the plan's scheme family is other, which carries no cost per step. `evals` is therefore a **lower bound** on this plan's work, so any comparison against a scheme whose stages are known understates this one's cost.

| dt | steps | paths | stages | evals | rel err | solve s | graded |
|---|---|---|---|---|---|---|---|
| 0.04 | 25 | 50000 | 1 | 1.25e+06 | 1.398e-03 | 0.170 |  |
| 0.04 | 25 | 200000 | 1 | 5e+06 | 1.406e-03 | 0.865 | * |

## Failures and errors

- `C1 sde_delay_additive_noninteger` — **RUN ERROR**: run status = timeout (timed out); var err = 0.1%.  
  log: `benchmark/results/pipeline/logs/sde_delay_additive_noninteger.log`

## Kernel provenance vs the independent verdict

What the pipeline's own kernel says its score rests on (`provenance`, from `verifylib/kernel/score.py`), against what the harness's independent check found. The kernel never sees the ground truth these verdicts are computed from, so agreement here is evidence and disagreement is a finding.

| kernel provenance | VERIFIED_PASS | UNDERCLAIM | RUN_ERROR |
|---|---|---|---|
| analytic | 3 | 3 |  |
| analytic_unvalidated |  |  | 1 |
| surrogate | 2 |  |  |

| problem | kernel score | provenance | tier | independent verdict |
|---|---|---|---|---|
| sde_cir_integrated_bond | 10 | analytic | A | PASS (verified) |
| sde_delay_additive_noninteger | 9 | analytic_unvalidated | A_unavailable | RUN ERROR |
| sde_double_barrier_monitoring | 10 | analytic | A | PASS (verified) |
| sde_dufresne_functional | 6 | analytic | A | UNDERCLAIM |
| sde_engel_chain | 8 | analytic | A | UNDERCLAIM |
| sde_flux_form_fokker_planck | 10 | surrogate | A_prime | PASS (verified) |
| sde_gompertz_stiff_log | 9 | analytic | A | UNDERCLAIM |
| sde_hawkes_near_critical | 10 | analytic | A | PASS (verified) |
| sde_verhulst_logistic | 10 | surrogate | A_prime | PASS (verified) |

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 1/9** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

- `sde_dufresne_functional`: winner `2-strang-exact-gbm-factor` at 1.729e-01, best `1-bridge-conditional-exponential` at 1.717e-01.

| kernel provenance (per plan) | VERIFIED_PASS | UNDERCLAIM | FAIL |
|---|---|---|---|
| - |  | 1 |  |
| analytic | 9 | 9 |  |
| analytic_unvalidated |  | 2 |  |
| surrogate | 5 |  | 1 |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_cir_integrated_bond | 1-exact-chi2-substep-cv | 10.0 | analytic | - | 0.152 | PASS (verified) |
| sde_cir_integrated_bond | 2-exact-chi2-bessel-bridge-cv * | 10.0 | analytic | - | 0.016 | PASS (verified) |
| sde_cir_integrated_bond | 3-milstein-truncated-cv | 10.0 | analytic | - | 0.210 | PASS (verified) |
| sde_delay_additive_noninteger | 1-exact-gaussian-kernel * | 9.0 | analytic_unvalidated | - | - | UNDERCLAIM |
| sde_delay_additive_noninteger | 2-trapezoidal-delay-substepped | 9.0 | analytic_unvalidated | - | - | UNDERCLAIM |
| sde_delay_additive_noninteger | 3-euler-maruyama-substepped | - | - | - | - | UNDERCLAIM |
| sde_double_barrier_monitoring | 1-exact-endpoint-bridge * | 10.0 | analytic | - | 0.042 | PASS (verified) |
| sde_double_barrier_monitoring | 2-em-bridge-kill | 10.0 | analytic | - | 0.023 | PASS (verified) |
| sde_double_barrier_monitoring | 3-em-continuity-correction | 10.0 | analytic | - | 0.078 | PASS (verified) |
| sde_dufresne_functional | 1-bridge-conditional-exponential | 6.0 | analytic | - | - | UNDERCLAIM |
| sde_dufresne_functional | 2-strang-exact-gbm-factor * | 6.0 | analytic | - | - | UNDERCLAIM |
| sde_dufresne_functional | 3-milstein | 6.0 | analytic | - | - | UNDERCLAIM |
| sde_engel_chain | 1-conditional-expectation-taylor | 8.0 | analytic | - | - | UNDERCLAIM |
| sde_engel_chain | 2-milstein-ce-levy-area * | 8.0 | analytic | - | - | UNDERCLAIM |
| sde_engel_chain | 3-euler-maruyama | 8.0 | analytic | - | - | UNDERCLAIM |
| sde_flux_form_fokker_planck | 1-weak2-taylor | 10.0 | surrogate | - | - | PASS (verified) |
| sde_flux_form_fokker_planck | 2-lamperti-heun | 10.0 | surrogate | - | - | PASS (verified) |
| sde_flux_form_fokker_planck | 3-milstein-substepped * | 10.0 | surrogate | - | - | PASS (verified) |
| sde_gompertz_stiff_log | 1-log-exponential-integrator | 9.0 | analytic | - | - | UNDERCLAIM |
| sde_gompertz_stiff_log | 2-substepped-milstein-x | 9.0 | analytic | - | - | UNDERCLAIM |
| sde_gompertz_stiff_log | 3-implicit-log-euler * | 9.0 | analytic | - | - | UNDERCLAIM |
| sde_hawkes_near_critical | 1-exact-event-time-cv | 10.0 | analytic | - | 0.010 | PASS (verified) |
| sde_hawkes_near_critical | 2-heun-tau-leap-cv * | 10.0 | analytic | - | 0.141 | PASS (verified) |
| sde_hawkes_near_critical | 3-exact-cluster-branching | 10.0 | analytic | - | 0.048 | PASS (verified) |
| sde_verhulst_logistic | 1-pathwise-representation * | 10.0 | surrogate | - | - | PASS (verified) |
| sde_verhulst_logistic | 2-lamperti-log-heun | 10.0 | surrogate | - | - | PASS (verified) |
| sde_verhulst_logistic | 3-milstein | 9.0 | surrogate | - | - | FAIL |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Ten suites, ten baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9), `notable` (9), `notable-hardened` (9), `win-candidates` (9), `win-candidates-2` (2), `win-candidates-3` (3) and `win-candidates-4` (4) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. `notable-hardened` is those same nine scenarios restated without their interpretive scaffolding -- the name, the structure of the equation, what the grading measures, which decision matters -- and with a tighter gate on the two entries where one is resolvable; it is a *different benchmark*, never a correction of `notable`, and the two are never merged. A run records its arm; two arms are never merged. `win-candidates` (docs/sde-win-candidates.md) is nine SDE entries authored to the shapes a win-pattern analysis of the other suites predicted a structured pipeline would beat a single completion on, each with *both* of its candidate branches measured by a reference solver before any baseline ran -- so its gates sit between a measured obvious scheme and a measured better one rather than at a suite default. Its own denominator for the same reason: a one-shot screen of all nine passed all nine, and folding that into another suite's pass rate would move what that rate is quoted against. `win-candidates-2` (docs/sde-win-candidates-2.md) is the correction to the one thing that screen did not control for: batch 1's winning techniques were the techniques `references/sde_manual.md` prescribes by name, and the screen hands the baseline that manual, so every margin was measured against a baseline that had been told the answer. Batch 2 is authored where the manual is silent or misdirects instead, and its screen is read the other way round -- the signal is whether one-shot's submitted *scheme* varies across repetitions, so agreement across reps kills an entry rather than confirming it. Its own denominator because batch 1's 9/9 is a recorded result that must not move. `win-candidates-3` (docs/sde-win-candidates-2.md Group A) is batch 2's stiff-drift subset: three scalar entries with additive noise, so the backward Kolmogorov equation gives their moments to a spread of 1e-9 or better and no Monte-Carlo error enters the truth. All three are graded on the *stationary variance at the forced step*, which is what separates an exponential integrator that matches the Ornstein-Uhlenbeck variance over the step from naive operator splitting -- the latter is wrong by 2 a h / (1 - e^{-2 a h}), a factor of 4.07 at a h = 2, even when the drift flow it splits off is exact. Each entry's mean gate is set deliberately loose, because on two of the three the mean does *not* separate the branches and on one of them the wrong scheme has the better mean. Its own denominator so that batch 2's recorded 2-entry screen cannot move. `win-candidates-4` (docs/win-candidates-4/) is batch 3, authored once `win-candidates-3`'s discriminator had been measured *unenforceable*: the graded `dt` bounds only the outer iteration, and 14 of 18 naked solvers set `h = dt/M` with M chosen expressly to remove the stiffness, so the property those entries were built on was deleted rather than met. Batch 3 therefore drops step-size discriminators entirely. Each of its four entries states the process in a form that fixes it uniquely -- a divergence-form generator, a Stratonovich interpretation clause, a probability-flux Fokker-Planck equation -- and the plausible derivation drops one term, usually a noise-induced drift `(1/2) D'` or a conversion term `(1/2) sigma sigma'`. A solver that drops it is a *correct integrator of the wrong SDE*, so its error is structural: measured, D01's wrong branch is 111.4% off on the mean at the forced step, 114.6% with 25 internal substeps and essentially unchanged with 200. Refinement cannot reach it, which is the property batch 2 lacked. D03 is a deliberate *presentation control* on D01 -- the same mathematics under a different statement, with gates matched on purpose -- and D04 is a *route* control whose statement requires no derivation at all, so that a failure there measures whether the sophisticated route is punished rather than whether the mathematics is hard. Its own denominator so that batch 2's recorded 3-entry screen cannot move.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 9 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
