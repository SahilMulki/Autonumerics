---
id: 3
plan_slug: exponential-euler
scheme: stochastic-exponential-euler
scheme_family: other
strategy: Stochastic exponential Euler (exponential integrator), in which each step propagates the state and the supplied increment through the exact matrix exponential of the linear drift, Z_{n+1} = e^{A h} Z_n + v dW_n with v the step-averaged integrand (1/h) int_0^h e^{As} B ds. It is a non-splitting discretisation and cross-checks the splitting schemes.
---

## SDE Reference

State Z = (q, p) = (X, Y), column order (q, p). One Brownian motion W, entering p only.

    dq = p dt
    dp = (-omega**2 * q - gamma * p) dt + sqrt(2*gamma/beta) dW
    (q, p)(0) = (1, 0)

Parameters: omega = 7.25, gamma = 1.0, beta = 1.0, q_0 = 1.0, p_0 = 0.0, T = 1.0.

In matrix form: dZ = A Z dt + B dW, with `A = [[0, 1], [-omega**2, -gamma]]` and
`B = [0, sqrt(2*gamma/beta)]^T`.

- Drift: `[X[:, 1], -omega**2*X[:, 0] - gamma*X[:, 1]]`
- Diffusion matrix (constant, 2x1): `[[0.0], [sqrt(2*gamma/beta)]]`
- Noise structure: additive, single channel. Milstein is identical to Euler-Maruyama here.

Exact terminal moments at T = 1 (from problem_spec.json `analytic_moments.values_at_T`):

| moment | value |
|---|---|
| mean q | 0.3871244628215 |
| mean p | -3.584260097576 |
| var q | 0.01152385009605 |
| var p | 0.6538688106293 |
| cov(q, p) | 0.004649936354081 |

Gates: variance relative error < 10%, mean relative error < 5% (both means are far from zero, so
both mean checks apply).

## Numerical Scheme

- **Method**: stochastic exponential Euler with a step-averaged noise factor. The drift flow is
  the exact `E = expm(A h)`. The noise sub-step carries the variance bias. It was the left-point
  rule `E B dW` (before the refine: `Z_{n+1} = E (Z_n + B dW_n)`); it is now
  ```
  Z_{n+1} = E @ Z_n + v * dW_n,   v = (1/h) int_0^h e^{As} B ds = A^{-1} (E - I) B / h
  ```
  `v` is the projection of the exact stochastic integral onto the supplied increment, so the step
  still consumes `dW` and draws nothing of its own.
  numpy only, so use the closed form of the 2x2 underdamped exponential, with
  `omega_d = sqrt(omega**2 - gamma**2/4)`:
  ```
  E = exp(-gamma*h/2) * ( cos(omega_d*h) * I + (sin(omega_d*h)/omega_d) * (A + (gamma/2) * I) )
  ```
  This holds because `(A + gamma/2 I)^2 = -omega_d**2 I`. Precompute E once. Per step:
  `p_tmp = p + sqrt(2*gamma/beta) * dW[:, n]`, then `(q, p) = E @ (q, p_tmp)`, applied row-wise.
  Self-check the solver once against `scipy.linalg.expm` in `__main__` only, if scipy is available.
  Keep scipy out of `solve_sde`.
- **dt**: 0.04 (contract; Nt = max(1, round(T/dt)) = 25, then dt = T/Nt)
- **num_paths**: 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none (additive noise)
- **Expected strong order**: 1.0 (additive noise; spec `verification.expected_strong_order = 1.0`)
- **Expected weak order**: 2.0 on the variances (mean exact, covariance quadrature is a midpoint-type rule); the declared floor stays 1.0
- **Reference for scoring**: analytic moments (closed forms in `analytic_moments`; provenance
  expected `analytic_unvalidated`, see STATE.md ambiguity R9), with the closed moment ODE
  `verification.moment_ode` on the p marginal as the surrogate.

**Refine (bias in the graded variance).** The kernel reported `moment_bias_frac_tol = 0.2496` on
variance. The sub-step that carries it is the noise factor: `E B` freezes the integrand
`e^{A(h-s)} B` at one endpoint, so the one-step covariance `h E B B^T E^T` is a one-sided
quadrature of the exact `int e^{As} B B^T e^{A^T s} ds` (first order). The drift flow is already
exact and carries none. I propagated the exact moment recursion `S <- E S E^T + h v v^T` for three
noise factors (relative error of var q, var p at T = 1):

| noise factor v | N = 25 (dt 0.04) | N = 50 | N = 100 |
|---|---|---|---|
| `E B` (previous, left point) | +1.71%, -5.52% | +0.83%, -2.75% | +0.41%, -1.38% |
| `((I+E)/2) B` (evaluator's suggestion) | -2.15%, -2.02% | -0.54%, -0.51% | -0.14%, -0.13% |
| `A^{-1}(E-I)B/h` (adopted) | -0.75%, -0.67% | -0.19%, -0.17% | -0.047%, -0.042% |

Both second-order factors quarter per halving of dt. The suggested trapezoid average is second
order but its error constant is about 3x that of the exact step average, so the average is what
is written. At dt = 0.04 the worst variance bias falls from 5.52% to 0.75%, from about 55% of the
10% tolerance to about 7.5% of it.

**Measured before the run (previous left-point scheme).** I propagated the scheme's discrete mean and covariance recursion
exactly, with no Monte Carlo. At dt = 0.04 the biases are mean q 0.000%, mean p 0.000% (the drift
flow is exact, so the mean is unbiased), var q +1.71%, var p **-5.52%**. **Var p is the binding
moment, at about 55% of its 10% tolerance.** It falls 2x per halving of dt (-2.75% at dt = 0.02),
which is first order. The plan passes at the contract step. Its error sits in the variances, where
the splitting schemes' error sits in the mean phase. That makes agreement across the pool a
meaningful check rather than one error shared by every plan.

## Implementation Notes

- **`scheme_family` is unchanged (`other`).** The vocabulary has no exponential-integrator entry and
  the refine changes the quadrature of the noise term, not the family. What the scheme wrote before:
  the left-point noise factor `E B`. What it writes now: the step-averaged factor `A^{-1}(E-I)B/h`.
- **This is a discretised time-stepping scheme, as `problem.md` requires.** Each step consumes
  exactly one supplied increment and does **not** sample the exact Gaussian transition. The exact
  per-step covariance would be `int_0^h e^{As} B B^T e^{A^T s} ds` (rank 2). The step covariance
  here is the rank-1 `h v v^T`, so it is not the exact one and the scheme stays a time-stepping
  discretisation. The previous left-point value `h E B B^T E^T` biased var p by 5.5% (measured above). Do not
  replace the noise term with the exact covariance's Cholesky factor. That would be exact
  transition sampling, which the problem excludes. Do not declare `exact_sampling_components`.
- The exactness of the mean is a property of the linear drift and not a shortcut. The variance is
  still integrated by a first-order rule and carries the bias shown above.
- **Contract hooks (required by the kernel):**
  - `dW` given: use it exactly, take `Nt = dW.shape[1]`, `dt = T/Nt` (recompute E for that h), draw no randomness.
  - `dW` None: `rng = np.random.default_rng(seed)`, `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
  - `observables`: accumulate the trapezoid path integral `0.5*(phi(Z_prev)+phi(Z))*dt` per step on
    the (num_paths, 2) state, for the Dynkin check.
- Return `terminal_paths` of shape (num_paths, 2) in columns (q, p), plus `empirical_mean` and
  `empirical_variance` (ddof=1) as **per-component lists**, plus `num_paths`, `dt` and `T`.
- Use numpy and the standard library only. Do no work at import.
- Variance reduction: the problem grades moments, not a payoff. Do not use antithetic pairing.
- Stability: ||E|| < 1 for any h (the drift is damped), so the scheme is unconditionally stable.

## Results

Run: `solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)` (Nt = 25, dt = 0.04), after the refine.

| component | empirical mean | exact mean | mean rel err | empirical variance | exact variance | var rel err |
|---|---|---|---|---|---|---|
| q | 0.386838 | 0.387124 | 0.074% | 0.011403 | 0.011524 | 1.05% |
| p | -3.586949 | -3.584260 | 0.075% | 0.656434 | 0.653869 | 0.39% |

Empirical cov(q, p) = 0.004811 (exact 0.004650).

All gates pass. The exact-recursion bias at dt = 0.04 is now -0.75% (q) and -0.67% (p); the observed
errors are that plus Monte Carlo noise (var q's standard error at 100000 paths is about 0.45%,
so 1.05% is about 0.7 sigma off the bias). Previous run: var p 4.53%, var q 1.46%. The closed-form
`expm(A h)` matches `scipy.linalg.expm` to 4.4e-16. The `dW` hook and the `observables` hook were
exercised in `__main__`.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic_unvalidated
estimated_rel_error: 0.0105
error_is_estimate: false
observed_order: 0.9898
observed_order_se: 0.0110
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0332
strong_rel_err_se: 1.790e-04
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 9.196e-04
invariant_worst_headroom: 1.0364
reference_outcome: unavailable
mean_rel_err: 7.503e-04
variance_rel_err: 0.0105
moment_bias_binding: variance
moment_bias_frac_tol: 0.0827
moment_bias_actionable: false
order_check: true
mc_se_rel: 4.477e-03
resolved: true
dynkin_z: 32.3375
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: a331810c2c309efa1b68af7d0c9ac05453f8e1dfe22482473cb5d77fc636d121
solve_time_s: 0.1670
wall_time_s: 34.4900
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

### Numerical Accuracy
- provenance:              analytic_unvalidated  (reference route: analytic_moments, both means and both variances evaluated; `reference_outcome: unavailable`, so Tier A-)
- mean_rel_err:            q 7.39e-04 +/- 2.0 x 3.38e-04 abs, p 7.50e-04 +/- 2.0 x 2.56e-03 abs, against a 5% tolerance. Both pass and are resolved.
- variance_rel_err:        q 1.05% (se 5.07e-05 abs, 0.44% relative), p 0.39% (se 2.94e-03 abs, 0.45% relative), against a 10% tolerance, interval +/- 2.0 x se. Both pass. q is the binding moment and sits about 1/10 of the way to the tolerance.
- mc_se_rel:               4.48e-03   resolved: true. At 100000 paths the Monte Carlo is not the limit.
- functional_rel_error:    not declared. The spec has no gated functional, so the moment errors above are the accuracy claim and there is no bias/sampling split to report (`functional_limited_by` absent).
- moment_bias:             variance extrapolated dt bias 0.83% (binding, 8.3% of its tolerance, 3.9 se from zero, so real but `moment_bias_actionable: false`). Mean bias 9.2e-05 relative, 0.3 se, not real.
- observed_order:          strong 0.990 +/- 0.011 (median 0.993), expected 1.0, one-sided below the declared floor. Orders_ok true. The kernel's graded strong error is 3.3e-02 +/- 1.8e-04 (reverse-triangle bound 3.2e-02), reported only because the spec declares no `strong_rel_err_max`.
- weak_order:              indeterminate, at the noise floor. All three test functions (x, x2, tanh) were excluded as "at the noise floor, or not shrinking". Not scored.
- dynkin:                  **unresolved**, not failed. See below. Reported `dynkin_z` is 32.34 against a bar of 2.43, but that number is not a verdict here. One seed only; replication was not run because the outcome is "unresolved", which more seeds cannot change.
- terminal_law:            ks_statistic 1.64e-03 (q 1.61e-03) against ks_critical 2.83e-03, standardized, parametric bootstrap. Pass on both components.
- shape:                   q skewness -0.0018 +/- 0.0076, excess kurtosis -0.021 +/- 0.015. p skewness -0.0005 +/- 0.0077, excess kurtosis 0.004 +/- 0.016. All within about 1.5 se of Gaussian.
- constraints:             `finite` passes. Invariants `finite` and `shape` (both gated) pass, `estimator_stability` (non-gate) passes at 9.2e-04 against a 1e-02 bar, headroom 1.04 decades.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every moment, the MC resolution, the order check, the terminal law and the constraints are clean, and the 10 row was reached and then capped to 9 because `dynkin_ok` never reached a verdict. The certification caps agree at 9 (Tier A-, reference check unavailable). `certified: false`. Quality headroom is 0.98 decades, 93% of the achievable fraction, so placement is not what holds the score down.

Why `dynkin_ok` is unresolved, and what that does and does not mean. Three test functions were run on a four-level ladder (a 3-level failure was re-measured on 4):

| function | residual coarsest to finest | measured extrapolation order | z | verdict |
|---|---|---|---|---|
| `X[:, 0]` | -4.78e-03 to -7.46e-05 | 2.00 | -32.3 | unresolved (the extrapolated limit moves from -4.44e-07 to -2.95e-08 between windows, 56.1 paired se) |
| `X[:, 1]**2` | 0.895 to 0.0466 | 2.02 | 0.93 | ok |
| `np.tanh(X[:, 0])` | 6.75e-05 to 6.07e-07 | 2.22 | 10.5 | unresolved (window shift 10.8 se) |

The residuals on the two unresolved functions fall about 4x per halving of dt and are already at 1.6% and 0.9% of their coarsest value, so the leftover is the scheme's second-order bias, not a wrong generator. The z of -32 is large only because the common-random-number standard error is about 9e-10, so a residual of 3e-08 is many se wide. The kernel declines to read it because the two ladder windows give different limits, i.e. the levels are not in one asymptotic regime. My reading, not measured here: at the coarsest level omega*dt is 0.29, so higher-order terms in dt are still visible in the oscillatory observable. A wrong drift would show a residual that does not shrink at all, and a wrong equation would give z in the hundreds, neither of which is seen. This is a property of the problem and the ladder, not a solver defect.

### Feedback for solver
- Nothing in `solver.py` needs fixing. The step consumes exactly one supplied increment per step, takes `Nt = dW.shape[1]`, recomputes `E` and `v` for the new h, draws no randomness when `dW` is supplied, and the CRN ladder measured strong order 0.990 +/- 0.011 on a design order of 1.0. `reported_moments_agree` holds to 2.4e-14, so `ddof=1` and the per-component lists are right.
- The refine to the step-averaged noise factor `A^{-1}(E - I) B / h` worked. Graded variance error is 1.05% (q) and 0.39% (p), where the left-point version read 1.46% and 4.53%. The extrapolated variance bias is now 8.3% of its tolerance and the kernel marks it not actionable. More paths and a smaller dt will not move the score.
- The remaining distance from 9 to 10 is the `dynkin_ok: unresolved` row. It cannot be closed from `solver.py`, and I do not recommend changing the scheme to chase it. The unresolved verdict costs nothing beyond the 9 ceiling.
- Do not declare `exact_sampling_components`. The step consumes `dW`, the strong order reads 0.990, and `undeclared_exact_sampling` is absent. A declaration here would hide a real defect if one appeared.
- `scheme_family: other` is declared. The `orders_ok` band is one-sided because the floor of 1.0 came from the spec. Declaring a different family would not change the score.
- Upstream, shared by every plan on this problem: `surrogate_ok` and `reference_outcome` are unavailable. The formulator declared the moment ODE with `applies_to_component: 1` and disclosed in R9 that the reference check pairs only scalar `mean_expression` / `variance_expression` and cannot validate a 2-D spec per component. The only route that ran was `analytic_moments`. That is a formulator/kernel pairing gap, not a solver issue, and it keeps the plan at Tier A- and the ceiling at 9 independently of Dynkin.

</review>
