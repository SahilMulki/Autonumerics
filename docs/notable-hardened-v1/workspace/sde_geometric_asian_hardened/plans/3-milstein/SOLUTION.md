---
id: 3
plan_slug: milstein
scheme: milstein
scheme_family: milstein
strategy: Step S with scalar Milstein at the given dt and average ln S with the trapezoidal rule; strong order 1 but a slightly larger weak bias on the price than Euler at this step.
---

## SDE Reference

    dS = r S dt + sigma S dW,     S(0) = X_0 = 100,     t in [0, T], T = 1

- r = 0.05, sigma = 0.2, K = 100
- drift f(S) = r*S; diffusion g(S) = sigma*S; g'(S) = sigma
- Path functional: A = exp( (1/T) * int_0^T ln S(t) dt )
- Graded functionals (both from the same paths):
  - `call_price` = e^{-rT} * mean( (A - K)^+ )             gate: rel_tol 1%
  - `geo_average_variance` = var(A, ddof=1)                  gate: rel_tol 3%
- Also return `terminal_paths` (S(T), shape (num_paths,)), `empirical_mean`, `empirical_variance` (ddof=1).
- Terminal-moment check (pipeline only): E[S_T] = X_0 e^{rT}, Var[S_T] = X_0^2 e^{2rT}(e^{sigma^2 T} - 1).

## Numerical Scheme

- **Method**: Milstein (scalar)

      S_{n+1} = S_n + r S_n dt + sigma S_n dW_n + 0.5 * sigma**2 * S_n * (dW_n**2 - dt)

  (the correction uses S_n, never S_{n+1})
- **dt**: use the `dt` passed in (graded at 0.04, Nt = 25): `Nt = max(1, round(T/dt))`, `dt = T/Nt`.
- **num_paths**: 400000 (graded); called again at 100000.
- **seed**: 42, via `np.random.default_rng(seed)`; `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
- **T**: 1.0
- **Milstein correction**: `0.5 * sigma**2 * S_n * (dW**2 - dt)` (from `problem_spec.json`)
- **Expected strong order**: 1.0 (spec's `expected_strong_order_milstein`)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments for S(T) (`analytic_moments`, backed by the exactly closing `verification.moment_ode`); the two graded functionals are graded by the kernel's dt-ladder bias plus sampling error (closed-form Kemna-Vorst values are recorded under `verification.functional_reference` for the evaluator only).

## Implementation Notes

- **Discretised stepping is required by the contract.** Do not sample the lognormal law of S or of A and do not step ln S. No component draws its own randomness, so `exact_sampling_components` is not declared.
- **Averaging rule (the binding accuracy issue).** Accumulate `int ln S dt` with the trapezoidal rule over S_0..S_Nt: `lnA = (0.5*ln S_0 + sum_{k=1}^{Nt-1} ln S_k + 0.5*ln S_Nt) / Nt`. A left-Riemann sum shrinks Var[ln A] by ~6% and fails the 3% Var[A] gate on its own. Do not add Brownian-bridge randomness: the residual trapezoid error on Var[A] is ~-0.04%, and extra draws would decorrelate the CRN ladder.
- **Pre-solve bias estimate** (plan-creator, exact cumulant quadrature plus a 2M-path CRN comparison against an exact lognormal step, dt = 0.04, trapezoidal average): Milstein's Var[A] bias is about -0.44% (gate 3%) and its call-price bias vs the exact step about -0.17% (gate 1%). Higher strong order does not buy weak accuracy here: Milstein's E[ln(step factor)] is off by O(sigma^4 dt^2) terms that EM partly cancels, so this plan is expected to sit behind Euler-Maruyama on the price while still inside both gates. Expect the CRN order study to read ~1.0 on S(T); a reading near 0.5 means the correction term is wrong (sign, or applied with S_{n+1}).
- **dW hook.** When `dW` is supplied, use it exactly, take `Nt = dW.shape[1]`, and draw no randomness of your own.
- **Two path counts.** Called at 400000 and 100000 with the same seed; never cache, hardcode, or substitute the closed form.
- **Positivity.** The Milstein factor 1 + r dt + sigma dW + 0.5 sigma^2 (dW^2 - dt) has a positive minimum (discriminant negative for these parameters), so S stays positive; do not clip. `finite` and `positivity` constraints are gated.
- **Observables hook.** Accept `observables={name: phi}` and accumulate trapezoidal path integrals of each phi(S) as in the manual template.
- Return `functionals = {"call_price", "geo_average_variance"}` and `functional_se` for both (`std(payoff, ddof=1)/sqrt(M)` for the price; delta-method or batch means for the variance).

## Results

Run: `solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)`, Nt = 25, scalar Milstein on S, trapezoidal average of ln S over S_0..S_25, no clipping.

- Empirical mean of S(T): 105.124795 (exact 105.1271)
- Empirical variance of S(T): 448.626880
- `call_price` = 5.530931, `functional_se` 0.012156 (0.22% of price)
- `geo_average_variance` = 139.620550, `functional_se` 0.328820 (delta-method, 0.24%)
- Second call at 100000 paths, same dt/T/seed: call_price 5.521500 +/- 0.024330, geo_average_variance 139.114539 +/- 0.658084 (the two counts differ and agree within sampling noise)
- `dW` hook (explicit increments, Nt from `dW.shape[1]`) and `observables` hook (trapezoid path integrals, shape `(num_paths,)`) both exercised in `__main__` and work.

Implementation notes: Milstein correction `0.5*sigma^2*S_n*(dW^2 - dt)` uses the pre-step S_n; `functional_se` for the variance is `sqrt((mu4 - s^4 (n-3)/(n-1))/n)`. `dW_sub` is not in the signature because the spec declares no `sub_increments_per_step`.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 5.325e-03
error_is_estimate: false
observed_order: 0.9835
observed_order_se: 3.47e-03
order_floor: 1.0
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 3.645e-04
strong_rel_err_se: 1.043e-06
strong_rel_err_component: 0
design_order: 1.0
scheme_family: milstein
invariants_ok: true
constraints_ok: true
functionals_ok: true
invariant_max_drift: 2.202e-03
invariant_worst_headroom: 0.873
d1_outcome: clean
operator_validated: true
reference_outcome: validated
mean_rel_err: 2.202e-05
variance_rel_err: 5.325e-03
functional_name: call_price
functional_rel_tol: 1.0e-02
functional_rel_error: 2.531e-03
functional_bias_rel: 3.333e-04
functional_se_rel: 2.198e-03
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 0.0416
moment_bias_actionable: false
order_check: true
mc_se_rel: 2.581e-03
resolved: true
dynkin_z: 0.511
dynkin_bar: 2.428
ci_mult: 2.0
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 8e57e3a9155d02199b02a0dd1e1a933d11df8d53d3e4a3c69a27532d3209058f
solve_time_s: 0.386
wall_time_s: 13.51
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, reference_outcome validated against the exactly closing moment_ode; Tier A, certified true, bound_by rubric)
- mean_rel_err:            2.20e-05 +/- 2.0 x 3.35e-02 absolute (se of the mean, 105.1248 against exact 105.1271); tolerance 5%
- variance_rel_err:        5.33e-03 +/- 2.0 x 1.158 absolute (se of the variance, 448.627 against exact 451.029); tolerance 10%
- mc_se_rel:               2.58e-03   resolved: true (CI width 5.13e-03 against a bar of 0.05)
- functional_rel_error:    2.53e-03 against functional_rel_tol 1.0e-02  (bias 3.33e-04 + sampling 2.20e-03 -> limited by sampling, binding functional call_price). The other gated functional, geo_average_variance, shows ladder bias 9.3e-04 against its 3% gate. Both ladder outcomes are "clean" with observed orders 1.26 (price) and 1.10 (variance of A) against a floor of 0.5. The solver's reported values at 400000 paths are call_price 5.5309 +/- 0.0122 and Var[A] 139.62 +/- 0.329. Against the spec's recorded Kemna-Vorst values (5.5468 and 140.17, which the kernel does not machine-read) that is 0.29% and 0.39%.
- observed_order:          0.983 +/- 0.0035 strong (expected 1.0, one-sided below the declared floor; median-based reading 0.958). The 0.017 shortfall is inside the order estimate's own tolerance for a floor-based check, and the correct Milstein sign and pre-step S_n are confirmed in the source.
- weak_order:              0.998 (E[X] 0.9986, E[X^2] 0.9975; the tanh function was at the noise floor and not used). In band, against an expected 1.0.
- dynkin:                  ok. z = 0.26 / 0.33 / 0.51 on X, X^2 and tanh((X-100)/20), against a family-wise bar of 2.43. Single seed, not replicated, because |z - bar| = 1.92 is outside the 0.7 margin, so the plan was not marginal. The tanh residual could not measure its own extrapolation order (the finer difference is inside its MC noise), so the check assumed order 1 for it. X and X^2 measured 0.978.
- terminal_law:            not declared. The spec withholds it on purpose, since a discretised step has a measurable shape deviation from the lognormal.
- shape:                   skewness 0.610 +/- 0.0053, excess kurtosis 0.664 +/- 0.0228. Context only.
- constraints:             finite pass, positivity pass (both gate). martingale pass (drift 2.2e-03 against a bar of 7.7e-02), estimator_stability pass (1.34e-03 against 1e-02, the worst headroom at 0.87 decades). No gate violation and no negative paths.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments, the estimates are MC-resolved, and Dynkin and the order study both returned verdicts. Quality 0.54, with headroom of 1.27 decades on the variance moment.

Skips and abstentions: `cross_plan_agreement` is unavailable (no sibling plan had been run when this kernel pass was taken), `surrogate_ok` is unavailable and not needed (Path A has the closed form), and there is no `terminal_law` or `strong_rel_err_max` to be judged against. None of these counts against the plan. The accuracy-seed study did not run (accuracy_seeds = 0), so the graded functional error rests on one seed. At 0.25% against a 1% gate, that is a wide margin.

What the 10 does and does not establish. The graded quantities are the two path functionals, and the kernel's evidence on them is the dt-ladder bias plus the solver's own sampling error. It is not a comparison with the closed-form values. The Dynkin check builds its generator from the spec's own drift and diffusion, so a drift mis-transcribed from `problem.md` would fool it. Here the spec's `r*X` and `sigma*X` match the problem statement, so that is not a concern.

Formulator remark, not a solver defect. The spec sets `has_analytic_solution: true` for S(T) while R12 records that `problem.md` says the grade is the functionals alone. The formulator documented this, and the pipeline's moment checks are therefore corroboration of the terminal state rather than the graded quantity. The functional reference values sit in prose under `verification.functional_reference`, so no machine-read check compares them to the solver's output.

### Feedback for solver
- None. Score 10, certified, and nothing in the source contradicts `SOLUTION.md`: the Milstein correction is `0.5*sigma^2*S_n*(dW^2 - dt)` on the pre-step state, `dW` is consumed exactly with `Nt = dW.shape[1]`, S is stepped and not ln S, and nothing is clipped.
- Optional, since it does not affect the score: the reported `functional_se` for call_price (0.0122, 0.22% of the price) is the dominant term in the graded error (sampling 2.2e-03 against bias 3.3e-04). If a tighter margin were wanted, an antithetic pair on dW would cut it at no cost in scheme order. The plan sits 4x inside the 1% gate as it is.

</review>
