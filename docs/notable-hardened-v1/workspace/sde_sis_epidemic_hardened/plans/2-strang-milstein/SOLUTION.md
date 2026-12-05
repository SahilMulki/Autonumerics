---
id: 2
plan_slug: strang-milstein
scheme: strang-exact-logistic-logit-heun
scheme_family: strang-splitting
strategy: Strang-split the exact logistic drift flow (half steps) around a noise sub-step for the pure-noise SDE dI = sigma I (N - I) dW, taken in the logit coordinate with stochastic Heun (was a scalar Milstein step in I).
---

## SDE Reference

Scalar Ito SDE on (0, N):

    dI = I [ (beta N - mu - gamma) - beta I ] dt + sigma I (N - I) dW,   I(0) = 90

| parameter | value |
|---|---|
| N | 100 |
| beta | 0.5 |
| mu | 20 |
| gamma | 25 |
| sigma | 0.03 |
| I(0) = X_0 | 90 |
| T | 0.5 |

Derived: a = beta N - mu - gamma = 5, f(I) = I (5 - 0.5 I); g(I) = 0.03 I (100 - I);
g'(I) = 0.03 (100 - 2I). Equilibrium I* = 10. Graded call: `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)`.

## Numerical Scheme

- **Method**: Strang splitting — exact logistic flow (dt/2), logit-coordinate Heun noise step (dt), exact logistic flow (dt/2). (Phase 2b revision: the noise step was Milstein in I.)
- **dt**: 0.02 (use the given `dt`; Nt = max(1, round(T/dt)) = 25, dt = T/Nt)
- **num_paths**: 200000
- **seed**: 42
- **T**: 0.5
- **Milstein correction (superseded in Phase 2b, no longer applied; kept for the record)** (from problem_spec.json): `0.5 * g(X_n) * g'(X_n) * (dW**2 - dt) = 0.5 * sigma**2 * X_n*(N - X_n)*(N - 2*X_n) * (dW**2 - dt)`,
  evaluated at the state entering the noise sub-step.
- **Expected strong order**: 1.0 (Milstein noise sub-step on scalar noise; the splitting commutator error is a
  mean-zero O(dt^1.5) local term, so global strong order 1). This selects the spec's
  `expected_strong_order_milstein: 1.0`.
- **Expected weak order**: 1.0. Measured on the non-hardened twin of this problem with exactly this composition:
  mean bias -0.98% at dt = 0.02, -0.46% at 0.01, -0.22% at 0.005 — clean first order, inside the 5% mean gate.
- **Reference for scoring**: Kolmogorov solve (`verification.kolmogorov`, bounds [-25, 125], payoffs x and x**2). No closed-form moments.

### Sub-steps

- **A — exact logistic flow** of dI/dt = I (a - beta I), a = 5, beta = 0.5, over time h:

      I(h) = a I0 e^{a h} / (a + beta I0 (e^{a h} - 1))

  (equivalently, in odds form u = (N - I)/I: u(h) = 9 + (u0 - 9) e^{-5h}, I = N/(1+u)). Exact, so the stiff
  transient from I = 90 (|f'| = 85) carries no stability limit; it maps [0, N] into [0, N].
- **B — noise step** for dI = g(I) dW with the step's increment dW_n (Phase 2b: was Milstein in I,
  `I <- I + g dW + 0.5 g g' (dW^2 - dt)`). Now in y = log(I/(N-I)), where the pure-noise Ito SDE is
  additive: dy = sigma N dW + 0.5 sigma^2 N^2 tanh(y/2) dt. Stochastic Heun with the exact increment:

      y_p = y + b(y) dt + sigma N dW_n;   y <- y + 0.5 (b(y) + b(y_p)) dt + sigma N dW_n;   I = N / (1 + e^{-y})

One step: A(dt/2), B(dt, dW_n), A(dt/2). Initial I = 90.

## Implementation Notes

- **Phase 2b bias-removal revision.** The binding error was the mean's first-order bias (-1.12% at dt = 0.02, 22% of tolerance,
  halving with dt). The sub-step carrying it was B, the Milstein noise step: Milstein has weak order 1 (local weak error
  O(dt^2)), while the Strang skeleton and the exact drift flow A contribute only an O(dt^3) local commutator term, so B is the
  floor of the scheme's weak order. B was replaced by the Lamperti/logit-coordinate Heun step above (additive noise, Heun is
  weak order 2 there; strong order 1 since the noise is exact). A is unchanged. `scheme_family` was `milstein` before and is now
  `strang-splitting`, because the scheme no longer contains a Milstein correction. Side effect: B can no longer leave [0, N]
  (0 escapes at the graded seed, versus 1 path / 14 states before). Measured at 1e6 paths, seed 7, mean (se 0.0063; reference 6.6017):
  new dt 0.02/0.01/0.005 = 6.586/6.595/6.587 (flat), old = 6.519/6.564/6.572 (converging). The `milstein` strong-order text under
  "Expected strong order" now refers to the Heun noise step: still 1.0.

- **Consume the supplied increments.** Signature `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.
  With `dW` given (shape `(num_paths, Nt)`, pre-scaled by sqrt(dt)) take Nt from its shape, dt = T/Nt, use
  `dW[:, n]` in sub-step B, draw nothing yourself. Without it: `np.random.default_rng(seed)`, one
  `(num_paths, Nt)` block. No component is sampled from a law; `exact_sampling_components` is not declared.
- **Domain preservation (superseded: this argument was for the former Milstein sub-step; the logit Heun step maps into [0, N] by construction, and the count is still reported).** Viewed as a quadratic in w = dW,
  B's output I + g w + 0.5 g g' (w^2 - dt) has discriminant
  sigma^2 I^2 (N - I) [3I - N + sigma^2 dt (N - I)(N - 2I)^2], which is negative for I below ~27 at dt = 0.02,
  so the step **cannot go negative from the region near I* = 10 where the noise is large**; the mirror argument
  (I -> N - I) protects the upper boundary for I above ~73. In the middle band an escape needs a ~7-sigma
  increment. So at the contract step escapes should be zero; the solver must **count** out-of-[0, N] states
  after every B step and report the count in Results. Do **not** clip — the evaluator scans for clipping and
  the harness gates finiteness and [0, N]. If the count is ever nonzero, report it and the paths' states rather
  than silently repairing them.
- Note also that sub-step A maps any I in (0, N) back into (0, N) (and fixes 0), so a state that stays in range
  through B stays in range through the whole step.
- **Observables** (Dynkin; test functions X, X**2, exp(-X/10)): trapezoid path integral over step endpoints,
  returned as `path_integrals`.
- Return `terminal_paths` (shape (num_paths,)), `empirical_mean`, `empirical_variance` (ddof=1), `num_paths`,
  `dt`, `T`. numpy + stdlib only; no work at import.
- Expected outcome: passes both gates at the contract step with a first-order mean bias of about -1%; this is
  the original-coordinate cross-check for a logit-coordinate scheme, and its agreement with one is a
  cross-family check.

## Results

Run: `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)` (Nt = 25, dt = 0.02).

- Empirical mean: **6.625505**
- Empirical variance: **39.509713**
- Terminal range: [0.003296, 53.07]; every terminal state finite and inside [0, N]; **0 out-of-domain states after the noise sub-step** (the earlier Milstein version had 14 states from 1 path).
- Against the formulator's Kolmogorov surrogate (mean 6.60172, variance 39.7989): mean +0.36% (about 1.7 se of 0.014), variance -0.73%. The 1e6-path ladder above shows the mean flat in dt within noise, i.e. the first-order bias is removed (previous version: -1.12% at this dt).
- Hooks confirmed: explicit `dW` (dt taken as T/dW.shape[1]) and a one-entry `observables` dict both run. The return dict also carries `out_of_domain_count` and `out_of_domain_paths`.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: surrogate
estimated_rel_error: 7.266e-03
error_is_estimate: true
observed_order: 0.9993
observed_order_se: 0.0157
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0398
strong_rel_err_se: 4.124e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: strang-splitting
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 1.731e-03
invariant_worst_headroom: 0.7618
mean_rel_err: 3.603e-03
variance_rel_err: 7.266e-03
moment_bias_binding: variance
moment_bias_frac_tol: 0.0862
moment_bias_actionable: false
order_check: true
mc_se_rel: 5.030e-03
resolved: true
dynkin_z: 0.3826
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: e1651c03468333d40d879680fef76238656a09fe7abb8e9c1c4363268b4569eb
solve_time_s: 0.3490
wall_time_s: 20.8000
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              surrogate  (reference route: kolmogorov; the moment ODE was attempted first and does not close; truncation guard passed, shift 9.9e-7 in the mean and 5.2e-7 in the variance, bounds [-25, 125] widened to [-62.5, 162.5]). Tier A', trust guard clean.
- reference:               mean 6.601720, variance 39.798875
- mean_rel_err:            3.60e-03 +/- 2.0 x 2.13e-03 (empirical 6.625505, se 0.014055; tolerance 5e-2). Resolved against the reference.
- variance_rel_err:        7.27e-03 +/- 2.0 x 5.00e-03 (empirical 39.509713, se 0.198751; tolerance 1e-1). Resolved.
- mc_se_rel:               5.03e-03   resolved: true (relative CI width 0.00999 against a bar of 0.05 at 200000 paths)
- functional_rel_error:    not applicable. The spec declares no gated functional, so `functionals_ok` is unavailable and the moments are the accuracy claim.
- moment_bias:             the dt bias is measured, not assumed. Variance: 0.86% (graded 39.228 against extrapolated 39.569 on the 20000-path ladder), which is 8.6% of the 10% tolerance and real at 3.4 standard errors. Mean: 0.09% (6.629 against 6.635), 1.8% of tolerance, within noise at 1.8 standard errors. The variance binds. `moment_bias_actionable: false`: it is well inside the gate and a refine instruction is not worth issuing.
- observed_order:          strong 0.999 +/- 0.016 (median-based 1.015). The kernel's floor is 0.5, from the spec's `expected_strong_order`, and the band is one-sided, so the overshoot to 1.0 is flagged (`strong_order_above_band: true`) and not failed. It agrees with the plan's own claim of strong order 1: noise in the logit coordinate is exact and the Strang commutator is mean-zero.
- weak_order:              indeterminate, at the noise floor. All three probes (x, x**2, tanh) have a finest-level difference no larger than the sampling error, so none was used. This is the expected signature of a scheme whose weak error is already near zero at dt = 0.02.
- strong_rel_err:          0.0398 +/- 4.1e-4 at dt0 (bracket 0.0389-0.0407). The reverse-triangle bound is 0.0546. No `strong_rel_err_max` is declared, so neither is gated.
- dynkin:                  ok. z = +0.083, -0.383 and -0.148 on X, X**2 and exp(-X/10) against a family-wise bar of 2.43. One seed (`dynkin_replicated: false`): |z - bar| = 2.05 is outside the 0.7 margin, so this plan was not marginal and one seed settled it. Extrapolation orders 1.96, 1.93 and 0.89, all measured, on a four-level ladder (a three-level pass was confirmed on four).
- terminal_law:            not declared
- shape:                   skewness 1.625 +/- 0.009, excess kurtosis 3.061 +/- 0.052. Consistent with the spec's recorded ~1.67 and ~3.3 to within the kurtosis se and a modest, not-gated skewness difference.
- constraints:             finite: pass; support [0, 100]: pass (0 terminal violations; headroom 6 decades on both); estimator_stability (non-gate): pass, drift 1.73e-03 against a bar of 1e-2, headroom 0.76 decades
- reported_moments_agree:  true, relative difference 0.0 (`ddof=1` is correct)
- cross_plan_agreement:    unavailable for this pass. A recorded comparison with plan `1-logit-strang-heun` exists but is stale, because this `solver.py` changed since it was made. It showed the plans agreeing (shared seed 1.0% in the mean, 0.5% in the variance). It is not used and does not count for or against.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. A surrogate reference passed its trust guard and the moments match it; certification tier A', `gates_clean` true.

Skip vocabulary: `cross_check_ok` and `functionals_ok` are `unavailable` (no declared ordering or gated functional). The accuracy-seed study is `not_run` (`accuracy_seeds` is 0). None of these counts for or against the plan.

### Feedback for solver
- None is required for the score. Everything below is a finding the kernel did not score.
- The scheme in `solver.py` is what the plan now describes: exact logistic half-flows around a logit-coordinate Heun noise step, consuming `dW[:, n]` with `Nt = dW.shape[1]` and `dt = T/Nt`, no clip, no random draws of its own. The strong order of 0.999 +/- 0.016 confirms that the supplied increments are used. No `exact_sampling_components` declaration is needed or wanted, because nothing is sampled from a law.
- `SOLUTION.md` is partly stale against the code, and this is documentation only. "Expected outcome: ... a first-order mean bias of about -1%" and the "Expected weak order" paragraph describe the former Milstein-in-I sub-step. The measured mean bias for this scheme is 0.09% of the mean (1.8% of its tolerance), and the binding bias is now the variance, at 0.86%. The `milstein` frontmatter language and "Milstein correction" bullet are marked superseded, but "Expected strong order" still attributes order 1 to "a Milstein noise sub-step". Align them with the Heun step.
- The kernel read `design_order: 0.5` and an `order_floor` of 0.5 because `strang-splitting` is not a family it ties to a design order, so the order check ran one-sided and flagged the overshoot. This had no effect on the score. If the plan wants the sharper two-sided check, it would have to declare a family whose design order is 1.0, but only if one honestly describes the scheme. Do not relabel the scheme to chase it.
- The residual `out_of_domain_count` and `out_of_domain_paths` outputs are harmless extras. The logit step maps into [0, N] by construction, so they should read 0, and they are a useful guard if the step is ever changed.

</review>
