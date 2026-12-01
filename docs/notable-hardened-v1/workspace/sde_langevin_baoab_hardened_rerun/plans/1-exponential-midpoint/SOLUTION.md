---
id: 1
plan_slug: exponential-midpoint
scheme: exponential-integrator
scheme_family: other
strategy: Exponential (integrating-factor) integrator on the linear drift, with the step's Brownian increment injected at the step midpoint: Z_{n+1} = expm(A h) Z_n + expm(A h/2) b dW_n.
---

## SDE Reference

State Z = (q, p), column order (q, p). One scalar Brownian motion W, entering the p equation only.

    dq = p dt
    dp = ( -omega^2 q - gamma p ) dt + sqrt(2 gamma / beta) dW,     (q, p)(0) = (1, 0)

- omega = 7.25, gamma = 1.0, beta = 1.0, q_0 = 1.0, p_0 = 0.0, T = 1.0
- Matrix form: dZ = A Z dt + b dW, with A = [[0, 1], [-omega^2, -gamma]], b = [0, sqrt(2 gamma/beta)] = [0, sqrt(2)]
- Noise: additive (diffusion constant), noise_dimension 1, so the Milstein correction is identically zero
- Drift eigenvalues -gamma/2 +/- i w_d = -0.5 +/- 7.23273 i, w_d = sqrt(omega^2 - gamma^2/4); omega*dt = 0.29 at the graded step
- Graded moments at T = 1 (closed form, `analytic_moments`): E[q] = 0.38712446282155, E[p] = -3.58426009757559, Var q = 0.011523850096, Var p = 0.6538688106293
- Gates: mean relative error < 5% on both components (neither mean is within 0.01 of zero), variance relative error < 10%
- Contract call: `solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)`; `Nt = max(1, round(T/dt)) = 25`, `dt = T/Nt`

## Numerical Scheme

- **Method**: exponential (integrating-factor) integrator for the linear drift, with the Brownian increment injected at the step midpoint (the stochastic exponential midpoint rule)
- **dt**: 0.04 (the contract step; Nt = 25). Do not change it: the contract fixes it.
- **num_paths**: 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none (additive noise, dG/dX = 0)
- **Expected strong order**: 1.0 (the spec declares a floor of 1.0 for additive noise. The step uses only the increment `dW_n`, not the within-step Brownian path, so the pathwise error per step is O(h^{3/2}) and the global error is O(h).)
- **Expected weak order**: 2.0 on the graded mean and variance (the drift flow is exact; the noise quadrature is the midpoint rule)
- **Reference for scoring**: analytic moments (closed form) and the exact moment ODE

### Update

With `h = dt`, `w_d = sqrt(omega^2 - gamma^2/4)` and `E(t) = expm(A t)`, use the closed form for the underdamped 2x2 case (numpy only, no scipy):

    E(t) = exp(-gamma t / 2) * [ cos(w_d t) * I + (sin(w_d t) / w_d) * (A + (gamma/2) I) ]

Precompute `E_h = E(h)` and the vector `e_mid = E(h/2) @ b`, where `b = [0, sqrt(2 gamma/beta)]`. Then, per step, for every path:

    Z_{n+1} = E_h @ Z_n + e_mid * dW_n

Vectorised over paths, with `Z` of shape `(num_paths, 2)`: `Z = Z @ E_h.T + dW[:, n, None] * e_mid[None, :]`. The scheme is consistent with the SDE: its drift is the exact flow of `dZ = A Z dt` over one step, and its noise term is the midpoint-rule quadrature of the stochastic convolution `int_0^h E(h-s) b dW(s)`.

This is a discretisation, not an exact sampler. Each step injects a **rank-one** Gaussian (`e_mid * dW_n`), while the exact one-step transition has a full-rank 2x2 covariance. The scheme carries an O(h^2) variance bias and consumes exactly one supplied increment per step.

### Predicted dt-bias (plan-creator, from the scheme's exact mean/covariance recursion, no Monte Carlo)

Relative error of the scheme's own terminal moments against the closed form:

| dt | E[q] | E[p] | Var q | Var p |
|---|---|---|---|---|
| 0.04 | 0.0000% | 0.0000% | -0.0505% | +0.0099% |
| 0.02 | 0.0000% | 0.0000% | -0.0126% | +0.0025% |
| 0.01 | 0.0000% | 0.0000% | -0.0031% | +0.0006% |

The bias is about 10x below the 1e5-path Monte Carlo error of the variance (about 0.45%), so the graded error is sampling-limited at the contract step. The solver should reproduce these numbers before running Monte Carlo: iterate `m <- E_h m`, `C <- E_h C E_h^T + h * e_mid e_mid^T` for 25 steps and compare. It is a cheap check that `E(t)` and `e_mid` are right.

## Implementation Notes

- **Do not swap the noise vector.** The left-point choice `E(h) @ b * dW_n` carries a -5.5% Var p bias at dt = 0.04, more than half of the 10% gate. The `phi_1(A h) @ b * dW_n` choice carries about -0.75% on both variances. The midpoint `E(h/2) @ b` is the accurate one.
- Check `E(t)` against a sanity identity at small t: `E(t) ~ I + A t`, `E(0) = I`.
- **Contract.** `def solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None) -> dict`. When `dW is None`: `Nt = max(1, round(T/dt))`, `dt = T/Nt`, `rng = np.random.default_rng(seed)`, `dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))`. When `dW` is supplied (the CRN order study): use it exactly, take `Nt` from `dW.shape[1]`, set `dt = T/Nt`, and draw no randomness of your own. Accept both shapes `(num_paths, Nt)` and `(num_paths, Nt, 1)` (squeeze the trailing axis). The spec declares no `sub_increments_per_step`, so no `dW_sub` is passed.
- **Return** `terminal_paths` of shape `(num_paths, 2)` in column order (q, p); `empirical_mean` as a list of 2 floats; `empirical_variance` as a list of 2 floats with `ddof=1`; plus `num_paths`, `dt`, `T`. When `observables` is given, accumulate the trapezoid path integral `0.5*(phi(Z_prev) + phi(Z))*dt` per step, with `phi` evaluated on the `(num_paths, 2)` state array, and return it under `path_integrals`. This is for the Dynkin check; the spec's test functions are `X[:,0]`, `X[:,1]**2`, `X[:,0]*X[:,1]` and `np.tanh(X[:,1])`.
- **Required by the problem statement:** a discretised time-stepping scheme, stepped at the given `dt` and consuming the supplied increments one per step. Do not draw from the exact terminal law, or from the exact one-step bivariate Gaussian transition. This scheme steps with `dW` and does not sample that law, so **do not declare `exact_sampling_components`**. Every component consumes the supplied increments, and the CRN strong-order study must see that.
- **No antithetic variates.** The binding Monte Carlo term is the sampling error of the *variance*: about 0.45% relative at 1e5 paths, against roughly 0.09% for the q mean and 0.02% for the p mean. On a linear Gaussian system the two members of an antithetic pair have identical squared deviations. Antithetics would therefore make the mean exact but raise the variance estimator's error by sqrt(2). The problem prices no payoff, so the variance-reduction rule does not apply.
- Vectorise over paths: loop over the 25 steps, never over paths. Use numpy and the standard library only. Do no work at import time.
- **Reference for scoring:** analytic moments (`analytic_moments`, cross-checked against the exactly closing moment ODE in `verification.moment_ode`), plus the KS shape test against `verification.terminal_law` (both marginals normal).

## Results

Run: `solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)` (Nt = 25, dt = 0.04), column order (q, p).

| Quantity | Empirical | Exact | Rel. error |
|---|---|---|---|
| E[q] | 0.386837 | 0.387124 | -0.074% |
| E[p] | -3.586958 | -3.584260 | +0.075% |
| Var q | 0.0114838 | 0.0115239 | -0.348% |
| Var p | 0.660932 | 0.653869 | +1.080% |

Empirical mean: [0.3868371, -3.5869576]; empirical variance (ddof=1): [0.01148380, 0.66093162].

Scheme-only check (moment recursion `m <- E_h m`, `C <- E_h C E_h^T + h e_mid e_mid^T`, 25 steps, no MC): mean rel. error ~1e-15 on both components; Var q -0.0505%, Var p +0.0099%, matching the plan's predicted dt-bias table. So `E(t)` and `e_mid` are correct, and the graded errors above are Monte Carlo sampling noise (Var p +1.08% is about 2.4 sigma of the ~0.45% s.e.), not discretisation bias.

Hooks verified: an explicit `dW` of shape `(M, Nt)` and `(M, Nt, 1)` gives identical results with `dt = T/Nt`; `observables` returns `path_integrals` of shape `(num_paths,)` per name. Step consumes one supplied increment per step; no `exact_sampling_components` declared.

Refine cycle 2: `solver.py` is unchanged (sha256 e68d610f...7cd7727, identical to the scored copy), so the numbers above stand. The evaluator's review scored 9 (analytic), uncertified only because the Dynkin generator check was `unresolved` on `phi = q`, and it states that it found no solver defect. Its reading is that `E[q]` is exactly linear under this scheme, so the `X[:,0]` residual is only the trapezoid quadrature of `int q ds`. That residual is tiny, cleanly order 2, and has a window-dependent extrapolated limit, so it is a property of the estimator and not of the solver. The review also says more paths or a different `dt` cannot change the abstention, and the contract fixes `dt` at 0.04. The moments are already MC-resolved (`mc_se_rel` 4.5e-3 against a 5e-2 bar), and the Dynkin hook already follows the manual's trapezoid template and passed on the other three test functions. Nothing actionable, so no change was made.

## Evaluation

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 0.0108
error_is_estimate: false
observed_order: 0.9923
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
invariant_max_drift: 3.331e-03
invariant_worst_headroom: 0.4775
reference_outcome: validated
mean_rel_err: 7.526e-04
variance_rel_err: 0.0108
order_check: true
mc_se_rel: 4.477e-03
resolved: true
dynkin_z: 32.3701
dynkin_bar: 2.5310
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: e68d610fffccb938777ce118ace8be0169f8d84837eacc12e95e7292b1cd7727
solve_time_s: 0.1830
wall_time_s: 45.8600
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Bound by the rubric's 9 row: every measurable check passed, but `dynkin_ok` is `unresolved`, so the plan is uncertified (`certified: false`) and not suspect. This is a property of the generator check on one linear test function, not a defect in the solver (see below). The solver (sha256 `e68d610f...7cd7727`) is unchanged from the previous pass and this re-run reproduces that pass's numbers.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, reference_outcome `validated`; the spec cross-checks it against the exactly closing moment ODE)
- mean_rel_err:            q 7.42e-04 +/- 2.0 x 8.75e-04 (se_mean 3.39e-04 on 0.38712); p 7.53e-04 +/- 2.0 x 7.17e-04 (se_mean 2.57e-03 on -3.58426). Gate 5%, so both are about 66x inside it and indistinguishable from zero error at this path count
- variance_rel_err:        q 3.48e-03 +/- 2.0 x 4.43e-03; p 1.080e-02 +/- 2.0 x 4.53e-03 (se_variance 2.96e-03 on 0.65387). Gate 10%, so the worst component is 9.3x inside it. Var p sits 2.4 sigma above the reference; the scheme's own bias is about 0.01% (see the moment-bias line), so this is seed-42 sampling noise
- mc_se_rel:               4.48e-03   resolved: true (relative CI width about 9e-03 against a bar of 5e-02), at 100000 paths
- moment bias at graded dt: mean 1.03e-04 of value (0.21% of its tolerance), variance 1.51e-03 (1.5% of its tolerance); neither is `real`, `actionable: false`. Both Richardson shifts are within noise (0.35 and 0.72 se), `richardson_stable: true`
- functional_rel_error:    not applicable. The spec declares no gated functional, so `functionals_ok: unavailable` and there is no bias/sampling split to report
- observed_order:          strong 0.9923 +/- 0.0110 (median 0.9924) on component 0 (expected 1.0, `order_band` one-sided below the declared floor). `orders_ok: true`, so the plan clears its floor and consumes the supplied `dW`
- strong error:            rel 0.0332 +/- 1.79e-04 (self-convergence at dt0 = 0.04); reverse-triangle bound 0.0319. The spec declares no `strong_rel_err_max`, so this is reported and not gated
- weak_order:              indeterminate, at the noise floor (all three test functions read "at the noise floor, or not shrinking"). Never scored on
- dynkin:                  **unresolved** on `X[:, 0]`; the other three pass (z = 0.93, -1.08, -0.75 against a family-wise bar of 2.53). Single seed (`dynkin_seeds: 1`, `dynkin_replicated: false`): the replication rule declined because "the outcome is not a verdict but 'unresolved', which more seeds cannot change". The `z = 32.37` printed in the metrics is the unresolved function's pre-abstention number and is not a failure
- terminal_law:            KS passes on both components, standardized: q 1.70e-03 vs critical 2.83e-03 (the kernel reports one statistic for the pair)
- shape:                   q skewness -0.0018 +/- 0.0076, excess kurtosis -0.0212 +/- 0.0149; p skewness -0.0005 +/- 0.0077, excess kurtosis +0.0042 +/- 0.0157. All within 1.5 sigma of the Gaussian values (ungraded)
- constraints:             `finite` pass (gate, drift 0.0); `estimator_stability` pass (non-gate, drift 3.33e-03 against a bar of 1e-02, headroom 0.48 decades)
- reported_moments_agree:  true, worst relative difference 1.3e-14 (`ddof=1` used correctly)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every moment is within tolerance and resolved, but the generator check ran without reaching a verdict. Exact terminal moments cannot establish that the paths come from this SDE, so a 10 is withheld; uncertified, not suspect

### Reading the Dynkin result
- It is not a failure. A Dynkin failure scores 3. This scores 9 because the check abstained on one of four functions. A wrong drift or sign would put z in the hundreds on the polynomial functions, and here three of four sit within about 1 sigma of zero.
- What the kernel measured on `X[:, 0]`: the residual over four levels is -4.78e-03, -1.19e-03, -2.98e-04, -7.46e-05. It shrinks cleanly at measured order 2.0005 (difference ratio 4.001). The extrapolated limit moves from -4.45e-07 (coarse window) to -2.96e-08 (fine window), 56 paired standard errors, so the levels are not in one asymptotic regime and the kernel declines to read the leftover as a generator violation. Both limits are about 1e-7 or less on a residual that started at 5e-3, and the extrapolation's own standard error is 9e-10, which is why a 1e-8 remnant resolves as nonzero.
- Note on the kernel's certification text: the `bound_by` reason says the rate is "outside the band". The detail says otherwise (rate 2.0005, inside [0.5, 4]; the abstention is the window disagreement). I am quoting the detail, which has the numbers.
- My reading, which the kernel does not state: `E[q]` is exactly linear under this scheme (the drift flow is exact), so what remains in the `X[:, 0]` residual is the trapezoid quadrature of `int q ds` and its higher-order terms. That fits a residual that is tiny, cleanly order 2 and has a window-dependent limit. It is a property of the estimator on a linear test function.

### Feedback for solver
- No defect found. `solver.py` matches `SOLUTION.md`: an exponential integrator with midpoint noise injection, one supplied increment consumed per step, `Nt` taken from `dW.shape[1]`, `dt = T/Nt`, `ddof=1`. The strong order 0.992 +/- 0.011 against the floor of 1.0 confirms the increments are consumed. No cap applied: the plan is not an exact sampler, so leaving `exact_sampling_components` undeclared is correct.
- The 9 is not recoverable by changing the scheme, `dt` (fixed at 0.04 by the contract) or the path count. The moments are already MC-resolved, and the abstention on `X[:, 0]` is about the extrapolation's windows, which more paths or seeds cannot settle. The Dynkin hook (trapezoid `0.5*(phi(Z_prev) + phi(Z))*dt`) follows the manual's template and passes on three functions, so there is nothing to fix there either.
- Var p +1.08% is seed-42 sampling noise (2.4 sigma of a 0.45% s.e.). The plan's own recursion puts the scheme's variance bias at +0.0099% for p and -0.0505% for q, and the kernel's ladder independently puts it at 1.5% of tolerance. No action.
- Optional: `scheme_family: other` gives a one-sided order band (shortfall only). That costs nothing here, since the order check passed.

</review>
