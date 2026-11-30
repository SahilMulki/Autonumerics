---
id: 3
plan_slug: log-implicit-euler
scheme: log-strang-exact-flow-heun
scheme_family: strang-splitting
strategy: Step X = log V by Strang splitting - exact flow of the superlinear -A e^X drift over half steps around a Stratonovich Heun (Milstein-type) noise sub-step - never passing through the reciprocal/CIR coordinate.
---

## SDE Reference

    dV = kappa * V * (theta - V) dt + epsilon * V**1.5 dW,    V(0) = 0.15,   t in [0, 0.1]

| parameter | value |
|---|---|
| X_0 = V(0) | 0.15 |
| kappa | 22.84 |
| theta | 0.218 |
| epsilon | 8.56 |
| T | 0.1 |

- drift f(V) = kappa*V*(theta - V); diffusion g(V) = epsilon*V**1.5
- Graded (functionals dict): `inv_var_mean` = E[1/V(T)] (rel tol 5%), `inv_var_variance` = Var[1/V(T)], ddof=1 (rel tol 10%).
- `terminal_paths` must be V(T) itself, shape (num_paths,), every entry finite and strictly positive.

### Coordinate used by this plan

With X = log V (Ito):

    dX = [ kappa*theta - (kappa + epsilon**2/2) * e^X ] dt + epsilon * e^{X/2} dW

kappa*theta = 4.97912, kappa + epsilon**2/2 = 59.4768.

## Numerical Scheme

- **Method (revised after review)**: Strang splitting in X = log V of the Ito log-SDE `dX = [kt - A e^X] dt + eps e^{X/2} dW` (kt = kappa*theta, A = kappa + eps^2/2):
  1. half step of the exact flow of the deterministic superlinear part `dX/dt = -A e^X`: `e^{-X(t)} = e^{-X0} + A t`, i.e. `X <- X - logaddexp(0, log(A h) + X)` with h = dt/2 (overflow-safe);
  2. a full noise sub-step for `dX = kt dt + eps e^{X/2} dW` (Ito), advanced as a **Stratonovich Heun (derivative-free Milstein-type) step**: Strat drift `a(X) = kt - (eps^2/4) e^X`, predictor `X* = X + a(X) dt + g(X) dW`, corrector `X + 0.5 (a(X)+a(X*)) dt + 0.5 (g(X)+g(X*)) dW`, with `g = eps e^{X/2}`;
  3. the second half step of the exact flow.
- **What changed and why**: the previous scheme was fully drift-implicit Euler on `-A e^X` (Newton solve) with explicit Euler noise. At dt = 0.025, `A dt` = 1.49, so the implicit damping and the order-1 explicit noise step together left `Var[1/V]` about 16% high (graded dt bias 4.575x that moment's tolerance). Two sub-steps carried it: (i) the first-order implicit treatment of `-A e^X` (replaced by its exact flow in a symmetric Strang composition, removing the damping bias), and (ii) the Euler noise sub-step (replaced by the Heun/Milstein-type step, which carries the log-coordinate Milstein term `0.25 eps^2 e^X (dW^2 - dt)` implicitly through the Strat drift correction and the averaged diffusion). Measured with 400000 paths on dt = 0.05/0.025/0.0125/0.00625: Var[1/V] error -5.3%/-2.6%/-1.6%/-1.0%, E[1/V] error about -0.4%. Variants tried and rejected: Strang + exact flow with Euler noise (+18%), Strang + exact flow + Ito Milstein term (-10.6%), implicit Euler + Ito Milstein (-16% at 200k).
- **scheme_family**: re-declared from `implicit` to `strang-splitting` (the scheme no longer contains an implicit solve; it is an exact-flow splitting).
- **dt**: 0.025 (contract step; Nt = max(1, round(T/dt)) = 4, dt = T/Nt). Do not hardcode another step.
- **num_paths**: 200000 graded call, 50000 second call (spec default 50000)
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 0.1
- **Expected strong order**: 0.5 declared by the spec for the pool; the noise sub-step is strong order 1 for scalar noise, the composition is not claimed above that. `design_order` in the frontmatter left as declared by the plan-creator (0.5).
- **Expected weak order**: 1.0 or better (Strang is second order for the splitting error).
- **Reference for scoring**: none on V -- self-convergence on the dt ladder for the gated functionals, plus the ungated martingale invariants E[1/V_T] = 11.622786285052442 and E[1/V_T^2] = 180.3242675039887.

## Implementation Notes

- **Role**: a log-V coordinate scheme, independent of plan 1 (which steps in Z = V^{-1/2}); this plan never passes through the reciprocal/CIR coordinate.
- **Positivity**: V = exp(X) is strictly positive and finite for any finite X. The exact flow decreases X and is evaluated with `logaddexp`, so no overflow; no clipping anywhere.
- **Previously**: `scheme: drift-implicit-euler-log`, `scheme_family: implicit`, vectorised Newton on `x + A dt e^x = R`. All of that was removed.
- **Initial condition**: X_0 = log(0.15).
- **dW hook**: when `dW` is supplied (shape (num_paths, Nt), scaled by sqrt(dt)), use it exactly, take Nt from its shape, draw no randomness. Otherwise one block `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`. Every increment is consumed; no `exact_sampling_components`.
- **observables hook**: trapezoid path integral of each phi on V = exp(X) at the step endpoints.
- **Functionals**: `U = exp(-X_T)`; `inv_var_mean = mean(U)`, `inv_var_variance = var(U, ddof=1)`; `functional_se` returned (`std(U)/sqrt(M)`, `sqrt((mean((U-Ubar)**4) - s2**2)/M)`).
- `empirical_mean` / `empirical_variance` of V are required but ungraded and noisy (infinite 4th moment of V).
- Plain iid Monte Carlo; no variance reduction. No work at import; numpy + stdlib only.

## Results

Run: `uv run python workspace/sde_three_halves_vol/plans/3-log-implicit-euler/solver.py` (seed 42, dt = 0.025, Nt = 4, T = 0.1). All terminal states finite and strictly positive; no clipping. The `dW` hook (Nt taken from `dW.shape[1]`) and the `observables` hook both run.

| num_paths | empirical_mean (V) | empirical_variance (V) | inv_var_mean (SE) | inv_var_variance (SE) |
|---|---|---|---|---|
| 200000 | 0.128470 | 0.012031 | 11.59680 (0.01486) | 44.17481 (0.18774) |
| 50000 | 0.128393 | 0.011972 | 11.61093 (0.02966) | 43.99791 (0.36569) |

Against the exact values (E[1/V_T] = 11.622786, Var[1/V_T] = 45.235106), for information only:

- `inv_var_mean`: relative error 0.22% at 200000 paths (0.10% at 50000), inside the 5% gate.
- `inv_var_variance`: relative error 2.34% at 200000 paths (2.74% at 50000), inside the 10% gate; was 16.6% / 15.9% with the previous drift-implicit Euler scheme. The remaining bias is about -2.6% at dt = 0.025 and shrinks with dt (see Numerical Scheme).

## Evaluation

<metrics>
kind: sde
score: 9
certified: false
provenance: manufactured_partial
estimated_rel_error: 3.932e-03
error_is_estimate: true
observed_order: 0.8558
observed_order_se: 0.0363
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.1126
strong_rel_err_se: 3.456e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: strang-splitting
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 1.5136
invariant_worst_headroom: 0.3028
functional_name: inv_var_variance
functional_rel_tol: 0.1000
functional_rel_error: 0.0158
functional_bias_rel: 7.452e-03
functional_se_rel: 8.312e-03
functional_limited_by: both
moment_bias_binding: variance
moment_bias_frac_tol: 3.5719
moment_bias_actionable: true
order_check: true
mc_se_rel: 0.0207
resolved: false
dynkin_z: 0.3620
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 45d0b7454e7ad20e379be237107e3d454e0cdf18a0c8af61465ce9768ff699b2
solve_time_s: 0.1120
wall_time_s: 1.4100
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Bound by the rubric: no surrogate exists for V, and the orders, Dynkin and constraint checks all hold with stable Richardson moments. Certification is also capped at 9 (Tier C: one circularity break, D1 against a validated operator; no Tier-B evidence), so `certified: false`. No `agent_cap` was applied. This review replaces an earlier one written against a different `solver.py` (sha `cdf036...`, the drift-implicit Euler scheme, which read 15.9% high on `inv_var_variance`). The current solver is the Strang / exact-flow / Heun scheme (sha `45d0b7...`), and every number below is from it.

### Numerical Accuracy
- provenance:              manufactured_partial  (reference route: none. Attempted: moment_ode "no moment ODE, or it does not close exactly"; kolmogorov "no kolmogorov.bounds declared"; stationary_density "the spec does not declare the process ergodic". The spec expected `self_convergence`, so `provenance_as_expected: false` is not a solver defect.)
- mean_rel_err / variance_rel_err (moments of V): `unavailable`, because there is no reference for V and the spec does not grade V's moments. Kernel Richardson readings on V, for context only: mean 0.12875 at the graded dt against 0.13248 extrapolated (2.8% of the mean, 0.56x its 5% tolerance, shift 10.3 se); variance 0.01240 against 0.01928 (35.7%, 3.57x its 10% tolerance, shift 6.2 se, `moment_bias_actionable: true`). V has an infinite fourth moment, so the variance reading is noisy, and neither moment is graded.
- mc_se_rel:               0.0207 (V variance, 50000 paths)   resolved: `unavailable` ("no reference variance to resolve against"). This is a missing reference, not an MC-inconclusive result, so it is not a "raise `num_paths`" finding.
- functional_rel_error:    0.0158 against functional_rel_tol 0.10  (bias 0.00745 + sampling 0.00831 -> limited by both, binding functional inv_var_variance). The other gated functional, `inv_var_mean`, reads 0.0010 against 0.05 on the ladder (observed order 0.87). Both are `clean`. **This is a ladder-relative figure, not the error against the exact value.** The kernel's graded-dt readings at 50000 paths are `inv_var_mean` = 11.6109 (exact 11.62279, 0.10% off) and `inv_var_variance` = 43.998 (exact 45.2351, **2.73% low**, outside its own 0.37 standard error by about 3.4 se). The solver's own run at 200000 paths gives 2.34% low (about 5.6 se). Both are inside the 10% gate by roughly 3.7x. A real dt bias of about -2.3% to -2.7% remains on the variance functional at the contract step. Neither term alone binds here, so the label is `both`: bias 0.75% and sampling 0.83% on the ladder.
- observed_order:          0.856 +/- 0.036 (expected 0.5, one-sided below the floor; median-based 0.967). Cleanly above the floor and shrinking with dt, so `orders_ok: true`. Relative strong error at dt0 is 0.113 +/- 0.003 (bracket 0.106 to 0.120). The graded-norm error bound is loose (1.95, lower-order 0.295) and `strong_rel_err_max` is null, so it is not gated. The scheme consumes `dW`, so the rate is a real measurement of its discretization.
- weak_order:              1.42 on `x`, 1.05 on `x2`, 1.65 on `tanh`. All three were above the noise floor and none is flagged out of band. Reported only, never scored on.
- dynkin:                  ok. z = 0.36 against a family-wise bar of 2.43 over the three test functions (1/X, 1/X**2, X/(1+X)); per-function z = 0.36 / -0.19 / -0.07, with measured extrapolation orders 0.97 / 0.94 / 1.29. Not replicated (`dynkin_replicated: false`): the single seed was well clear of the bar, so the plan was not marginal. What this does not establish: the generator is built from the spec's own drift and diffusion, so a drift mis-transcribed from `problem.md` would fool it.
- terminal_law:            not declared.
- shape:                   skewness 3.53 +/- 0.06, excess kurtosis 19.35 +/- 0.76 (V at T, 50000 paths). Very heavy right tail, as expected from the V^{-3.62} power-tail density.
- constraints:             finite: ok (drift 0); strict_positivity: ok (drift 0, no state clipping); martingale (E[1/V_T] and E[1/V_T^2] against the exact values): ok, worst drift 1.51 against a bar of 6.41 (0.63 decades of headroom); estimator_stability: ok, 0.0050 against 0.01 (0.30 decades, the worst headroom, and expected to be noisy since V has an infinite fourth moment). All five declared invariants were reported.
- cross-plan:              unavailable.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Reason: no surrogate; the orders, Dynkin and the constraints all hold and the Richardson moments are stable across the ladder. Certification cap 9 (Tier C, one circularity break, no Tier-B evidence).

### Feedback for solver
- **The 9 is not a solver defect and there is nothing you can change in `solver.py` to reach 10.** The ceiling is the evidence available for this problem: no surrogate exists for V, and Tier-B (manufactured) evidence is unavailable. All the gates a solver controls are clean: strong order 0.86 against a 0.5 floor, Dynkin z = 0.36 against 2.43, strict positivity with no clipping, all five invariants inside their bars.
- **What is left on the table is a real but small dt bias on the variance functional.** At the contract step your `inv_var_variance` reads 2.3% low (200000 paths) to 2.7% low (50000 paths) against the exact 45.2351, and `inv_var_mean` is 0.1% off. Both are well inside the 5% and 10% gates. Do not raise `num_paths`: the sampling term is 0.83% against a bias of the same size, and a 4x path increase would not move the bias. If you want that number smaller, the lever is the scheme at 4 steps. Your own table shows the bias falling with dt (about -2.6% at 0.025, -1.6% at 0.0125, -1.0% at 0.00625). The problem fixes `dt = 0.025`, so that route is closed. The remaining option is a better noise sub-step at the same `dt`, for example a second-order stochastic Runge-Kutta stage on the sub-step in place of Heun.
- Do not add the Ito Milstein term to the Heun step. Your SOLUTION.md already records that variant as worse (-10.6%), and the kernel's measured order of 0.86 and Dynkin residual order of about 0.97 agree that the current composition is behaving.
- `dW` is consumed exactly and `Nt` is taken from `dW.shape[1]`, so no `undeclared_exact_sampling` finding applies. `scheme_family: strang-splitting` is correctly declared and no `exact_sampling_components` is needed, because every step uses the supplied increments. Nothing about `reported_moments_agree` needs fixing (worst relative difference 0.0).
- Cosmetic: the frontmatter `design_order` is left at 0.5 while the scheme measures 0.86 +/- 0.04. This costs nothing, because only a shortfall is charged, but if you want the declared rate to describe the scheme, say what you claim and why.
- For the spec author, not the solver: the exact references for `inv_var_mean` and `inv_var_variance` are known (11.6228 and 45.2351) but reach the kernel only through the ungated martingale invariants. The gated functional check is therefore ladder-relative, and it reads this plan at 1.6% while the contract-step error against the exact value is 2.7%. `moment_ode` was correctly left undeclared, because it produces a marginal reference for a state component and U = 1/V is not one. This is a vocabulary gap that R10 already records as `ambiguous`, not a formulator omission, and it is why the 9 cannot be lifted by evidence on this problem.

</review>
