---
id: 2
plan_slug: euler-maruyama
scheme: euler-maruyama
scheme_family: euler-maruyama
strategy: Step S with plain Euler-Maruyama at the given dt and average ln S with the trapezoidal rule; the baseline discretised cross-check.
---

## SDE Reference

    dS = r S dt + sigma S dW,     S(0) = X_0 = 100,     t in [0, T], T = 1

- r = 0.05, sigma = 0.2, K = 100
- drift f(S) = r*S; diffusion g(S) = sigma*S
- Path functional: A = exp( (1/T) * int_0^T ln S(t) dt )
- Graded functionals (both from the same paths):
  - `call_price` = e^{-rT} * mean( (A - K)^+ )             gate: rel_tol 1%
  - `geo_average_variance` = var(A, ddof=1)                  gate: rel_tol 3%
- Also return `terminal_paths` (S(T), shape (num_paths,)), `empirical_mean`, `empirical_variance` (ddof=1).
- Terminal-moment check (pipeline only): E[S_T] = X_0 e^{rT}, Var[S_T] = X_0^2 e^{2rT}(e^{sigma^2 T} - 1).

## Numerical Scheme

- **Method**: Euler-Maruyama

      S_{n+1} = S_n + r S_n dt + sigma S_n dW_n

- **dt**: use the `dt` passed in (graded at 0.04, Nt = 25): `Nt = max(1, round(T/dt))`, `dt = T/Nt`.
- **num_paths**: 400000 (graded); called again at 100000.
- **seed**: 42, via `np.random.default_rng(seed)`; `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
- **T**: 1.0
- **Milstein correction**: not applicable.
- **Expected strong order**: 0.5
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments for S(T) (`analytic_moments`, backed by the exactly closing `verification.moment_ode`); the two graded functionals are graded by the kernel's dt-ladder bias plus sampling error (closed-form Kemna-Vorst values are recorded under `verification.functional_reference` for the evaluator only).

## Implementation Notes

- **Discretised stepping is required by the contract.** Do not sample the lognormal law of S or of A and do not step ln S. No component draws its own randomness, so `exact_sampling_components` is not declared.
- **Averaging rule (the binding accuracy issue).** Accumulate `int ln S dt` with the trapezoidal rule over S_0..S_Nt: `lnA = (0.5*ln S_0 + sum_{k=1}^{Nt-1} ln S_k + 0.5*ln S_Nt) / Nt`. A left-Riemann sum shrinks Var[ln A] by ~6% and fails the 3% Var[A] gate on its own. Do not add Brownian-bridge randomness: the residual trapezoid error on Var[A] is ~-0.04%, and extra draws would decorrelate the CRN ladder.
- **Pre-solve bias estimate** (plan-creator, exact cumulant quadrature plus a 2M-path CRN comparison against an exact lognormal step, dt = 0.04, trapezoidal average): EM's Var[A] bias is about -0.41% (gate 3%) and its call-price bias vs the exact step about -0.016% (gate 1%; small partly by cancellation between the mean and spread errors of ln A). Comfortably inside both gates; sampling noise (~0.22% relative SE on the price at 400k) dominates.
- **dW hook.** When `dW` is supplied, use it exactly, take `Nt = dW.shape[1]`, and draw no randomness of your own.
- **Two path counts.** Called at 400000 and 100000 with the same seed; never cache, hardcode, or substitute the closed form.
- **Positivity.** EM would need Z < -25 to cross zero at dt = 0.04; do not clip. `finite` and `positivity` constraints are gated.
- **Observables hook.** Accept `observables={name: phi}` and accumulate trapezoidal path integrals of each phi(S) as in the manual template.
- Return `functionals = {"call_price", "geo_average_variance"}` and `functional_se` for both (`std(payoff, ddof=1)/sqrt(M)` for the price; delta-method or batch means for the variance).

## Results

Run: `solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)` (Nt = 25, Euler-Maruyama on S, trapezoidal average of ln S, no clipping).

- Empirical mean of S(T): 105.125757 (exact 105.1271)
- Empirical variance of S(T) (ddof=1): 448.264126 (exact 451.03)
- `call_price`: 5.539498, `functional_se` 0.012098 (0.22% relative)
- `geo_average_variance`: 139.672441, `functional_se` 0.325813 (0.23% relative; SE of sample variance from the fourth central moment)

Second call at `num_paths=100000`, same dt/T/seed: call_price 5.530073, geo_average_variance 139.169767. The two counts differ and agree within the sampling noise.

Hooks confirmed: explicit `dW` (shape (1000, 25)) gives dt = 0.04 from `dW.shape[1]`; `observables={"x": ...}` returns `path_integrals["x"]` of shape (1000,).

For the evaluator's information only: the formulator's closed-form values (5.546819, 140.1705) sit 0.13% and 0.36% from these estimates, inside both gates (1%, 3%). The solver does not read or use them.

## Evaluation

Kernel evaluation, Path A (analytic moments for S(T)), `cli.py evaluate`. Full output: `evaluation.json` in this directory.

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 6.130e-03
error_is_estimate: false
observed_order: 0.4907
observed_order_se: 4.981e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0110
strong_rel_err_se: 2.834e-05
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 1.338e-03
invariant_worst_headroom: 0.8736
reference_outcome: validated
mean_rel_err: 1.287e-05
variance_rel_err: 6.130e-03
functional_name: call_price
functional_rel_tol: 0.0100
functional_rel_error: 2.192e-03
functional_bias_rel: 8.087e-06
functional_se_rel: 2.184e-03
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 0.0613
moment_bias_actionable: false
order_check: true
mc_se_rel: 2.551e-03
resolved: true
dynkin_z: 0.4542
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 00716685fd26f4ed5e8987b10e50280bd1af5a8c7be44b0dc3d8c19558764b6d
solve_time_s: 0.2840
wall_time_s: 11.4100
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments for S(T), validated against the spec's own moment ODE; reference_outcome validated; provenance_as_expected true)
- mean_rel_err:            1.29e-05 +/- 2.0 x 3.2e-04 (se 0.0335 on 105.126; tolerance 5%; family-wise multiplier 2.43)
- variance_rel_err:        6.13e-03 +/- 2.0 x 2.5e-03 (se 1.143 on 448.26; tolerance 10%; family-wise multiplier 2.43)
- mc_se_rel:               2.55e-03   resolved: true (CI width 5.07e-03 against a 0.05 bar)
- functional_rel_error:    2.19e-03 against functional_rel_tol 1.0e-02  (bias 8.1e-06 + sampling 2.18e-03 -> limited by sampling, binding functional call_price). The second graded functional, geo_average_variance, is clean on the ladder (bias 4.9e-04 against its 3% gate). Both functionals_ok.
- observed_order:          0.491 +/- 0.005 (expected 0.5, one-sided below the declared floor; median-based order 0.475; strong-error gate bound 1.40e-02 against the point estimate 1.10e-02)
- weak_order:              indeterminate -- the ladder reads 0.59 (0.42 on x, 0.76 on x^2, tanh at the noise floor), a noisy difference-of-means estimate. weak_order_out_of_band is false and it is not scored on.
- dynkin:                  ok -- worst z = 0.45 against the family-wise bar 2.43, single seed, dynkin_replicated false (|z - bar| = 1.97, outside the 0.7 margin, so the plan was not marginal and one seed settled it). Per-function z: X 0.29, X^2 0.45, tanh 0.44. For X the extrapolation order was assumed 1 because the measured 0.33 sat outside the believable band; the residual there is ~0.003 against an se of 0.033, so the verdict does not depend on it.
- terminal_law:            not declared (the spec deliberately omits it, because an EM terminal at dt = 0.04 deviates from the lognormal in shape). Reported shape only: skewness 0.585 +/- 0.005, excess kurtosis 0.603 +/- 0.021.
- constraints:             finite true, positivity true (both gated); martingale true (drift 1.29e-03 against bar 7.7e-02); estimator_stability true (drift 1.34e-03 against bar 1.0e-02, worst headroom 0.87 decades). No negative paths, so neg_fraction is 0.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric -- every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved. The Tier A certification ceiling is also 10, so nothing capped it. Quality 0.556, headroom 1.21 decades.

Skip vocabulary: `surrogate_ok: unavailable` is expected on Path A, since the reference was the closed form. `cross_plan_agreement` and `cross_check_ok` are `unavailable` because there is no sibling to compare against and the spec declares no cross-check relation. `terminal_law_ok` is `unavailable` because none is declared. None of these counts for or against the plan.

Source check: `SOLUTION.md` and `solver.py` describe the same scheme. It is plain Euler-Maruyama on S, with a trapezoidal average of ln S, no clipping, no Milstein term, and no randomness drawn when `dW` is supplied (it takes `Nt = dW.shape[1]`). Declaring `scheme_family: euler-maruyama` with no `exact_sampling_components` is correct, because every step consumes the supplied increments. The strong order of 0.49 confirms that. No `agent_cap` applied.

### Feedback for solver
- None. The score is 10 and the plan is certified.
- Context for the conductor, not a request for a change: the dt bias on the graded functionals is far below their gates (call_price 8e-06, geo_average_variance 4.9e-04). What remains on call_price is sampling error, 2.18e-03 of the 1e-02 gate. Plan 2 does not need antithetic variates or more paths.
- The only dt bias visible in the report is on Var[S(T)]. It is 0.61% against a 10% tolerance, flagged `moment_bias_actionable: false`, and the problem does not grade it.

### Note for the formulator (not a solver defect)
- `verification.functional_reference` holds the Kemna-Vorst closed forms (call_price 5.546819, Var[A] 140.1705), but no spec field lets the kernel read them. The kernel graded the two functionals on dt-ladder bias plus sampling error and never compared them with those values (R14 records this). The solver's own estimates are 5.5395 (0.13% below) and 139.67 (0.36% below), both inside the 1% and 3% gates, which is consistent with a sound result. But the functional gate here is a convergence check and not an absolute-accuracy check against the exact values. If an absolute check is wanted, the spec vocabulary needs a machine-read reference-value field.

</review>
