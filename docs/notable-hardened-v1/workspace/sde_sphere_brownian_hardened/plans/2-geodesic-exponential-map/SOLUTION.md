---
id: 2
plan_slug: geodesic-exponential-map
scheme: geodesic-random-walk
scheme_family: other
strategy: Project each supplied Brownian increment onto the tangent plane at X and move along the great circle in that direction by the exponential map of S^2 (a Rodrigues rotation), a weak-order-1 intrinsic scheme that stays on |X| = 1 exactly with no Ito drift to get wrong.
---

## SDE Reference

Stratonovich, posed on the unit sphere S^2 in R^3:

    dX = sigma * (I - X X^T) o dW,     X(0) = (0, 0, 1),     t in [0, 1]

- `sigma = 0.7`
- `W = (W1, W2, W3)`: three **independent** Brownian motions (noise_dimension = 3)
- State order: `(X1, X2, X3)`; `terminal_paths` columns in that order.
- The Stratonovich problem has **zero drift**. Equivalent Ito form (exact in R^3):
  `dX = -sigma**2 * (2 - |X|^2) * X dt + sigma * (I - X X^T) dW`, which on |X| = 1 is
  `dX = -sigma**2 X dt + sigma (I - X X^T) dW` (Brownian motion on S^2, generator (sigma^2/2) Laplace-Beltrami).
- Diffusion matrix: `G(X)[i, k] = sigma * (delta_ik - X_i X_k)`. Noise is non-commutative.

Exact terminal moments at T = 1 (from `analytic_moments.values_at_T`):

| component | mean | variance |
|---|---|---|
| X1 | 0.0 | 0.2566915049377587 |
| X2 | 0.0 | 0.2566915049377587 |
| X3 | 0.6126263941844161 | 0.11130589127308299 |

Gates: variance relative error < 3% on every component; mean relative error < 1% on X3 (X1, X2
have exact mean 0, so their mean check is skipped). Every terminal state must satisfy
`| |X| - 1 | <= 1e-6`.

## Numerical Scheme

- **Method**: geodesic random walk / exponential-map step on S^2
- **dt**: 0.04 (contract value; `Nt = max(1, round(T/dt)) = 25`, `dt = T/Nt`)
- **num_paths**: 200000
- **seed**: 42 (`np.random.default_rng(seed)`)
- **T**: 1.0
- **Milstein correction**: not applicable (multi-D non-commutative noise, no Levy areas supplied)
- **Expected strong order**: 0.5
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`analytic_moments.values_at_T`, provenance
  `analytic_unvalidated`); X3 also matched by `verification.moment_ode`.

### The step

With `dW_n` of shape `(num_paths, 3)`:

    v   = sigma * (dW_n - X * (X . dW_n))          # tangent vector, = G(X) dW_n
    a   = |v|                                       # per path
    X'  = cos(a) * X + sin(a) * v / a               # exponential map of S^2 at X

Guard `a -> 0` with `sinc`: write `sin(a)/a` as `np.sinc(a/np.pi)` so no division by zero occurs.
This is a rotation of X about the axis `X x dW_n` by angle `a`; it is the Lie-group (Rodrigues)
step for the equivalent form `dX = (sigma X x dW) x X`. The tangent increment has covariance
`sigma^2 dt (I - X X^T)`, so `E|v|^2 = 2 sigma^2 dt` and `E[X'] = X (1 - sigma^2 dt) + O(dt^2)`: the
geometric curvature of the exponential map reproduces the Ito drift `-sigma^2 X` automatically.
Do **not** add an Ito drift term on top — that would double-count it.

Optionally renormalise `X <- X / |X|` after each step to remove floating-point drift; it is a no-op
mathematically. The scheme consumes exactly the supplied `dW` and draws nothing else, so do **not**
declare `exact_sampling_components`.

### Measured at plan time (throwaway probe, not the solver)

dt = 0.04, 25 steps, relative bias vs the exact values:

| paths, seed | mean X3 | var X3 | var X1 | var X2 | max \| \|X\|-1 \| |
|---|---|---|---|---|---|
| 2,000,000, seed 1 | -0.15% | +0.22% | +0.21% | +0.12% | 2e-14 |
| 200,000, seed 42 | -0.36% | +1.06% | +0.20% | +0.39% | 1e-14 |

Inside every gate with margin; the residual mean bias (~-0.15%) is the scheme's O(dt) weak error.

## Implementation Notes

- **Contract**: `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None) -> dict` with
  `terminal_paths` shape `(num_paths, 3)`, `empirical_mean` (list of 3 floats), `empirical_variance`
  (list of 3 floats, `ddof=1`). Called once as `solve_sde(num_paths=200000, dt=0.04, T=1, seed=42)`.
  No work at import time; numpy + stdlib only.
- **Kernel hooks**: when `dW` is given it has shape `(num_paths, Nt, 3)` (already scaled by sqrt(dt));
  take `Nt = dW.shape[1]`, `dt = T / Nt`, and draw nothing. Otherwise draw
  `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt, 3))` in one block (path-major). Support
  `observables` with a trapezoid path integral of each `phi(X)` (Dynkin test functions `X[:,2]`,
  `X[:,0]**2`, `tanh(X[:,0]+X[:,2])`).
- **Stratonovich trap**: plain Euler-Maruyama on `sigma P(X) dW` with no projection integrates the
  Ito equation with zero drift, leaves the sphere, and keeps E[X3] near 1. The exponential map avoids
  both failures by construction.
- **Projection trap (for reference)**: Stratonovich Heun followed by renormalisation measured mean X3
  **+2.0%** and var X3 **-5.6%** at dt = 0.04 (2M paths) — outside both gates. Do not substitute it.
- **Sphere gate**: `| |X| - 1 | <= 1e-6` on every terminal path; satisfied to ~1e-14.
- Report `empirical_mean` / `empirical_variance` as plain Python float lists.

## Results

Run: `solve_sde(num_paths=200000, dt=0.04, T=1.0, seed=42)` (Nt = 25, geodesic exponential-map step, unit-sphere renormalisation as a no-op safeguard).

| component | empirical mean | exact mean | empirical variance | exact variance | var rel err |
|---|---|---|---|---|---|
| X1 | -0.000184 | 0 | 0.255800 | 0.256692 | -0.35% |
| X2 | +0.000623 | 0 | 0.258011 | 0.256692 | +0.51% |
| X3 | 0.612243 | 0.612626 | 0.111349 | 0.111306 | +0.04% |

- X3 mean relative error: 0.06% (gate 1%); variance relative errors all < 0.6% (gate 3%).
- max | |X| - 1 | = 2.2e-16 (gate 1e-6).
- `dW` hook (shape `(M, Nt, 3)`, Nt and dt taken from it) and `observables` hook (trapezoid path integrals, shape `(num_paths,)`) both exercised in `__main__` without error.
- No `dW_sub` argument: the spec declares no `sub_increments_per_step`. No `functionals` declared in the spec.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 5.142e-03
error_is_estimate: false
observed_order: 0.4874
observed_order_se: 7.695e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.2450
strong_rel_err_se: 1.061e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
reference_outcome: validated
mean_rel_err: 6.255e-04
variance_rel_err: 5.142e-03
order_check: true
mc_se_rel: 4.063e-03
resolved: true
dynkin_z: 2.3228
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: f0307b27b5b163957b11a5d09c0a3d547562b7fcdd2f31e089bb484fb54948e5
solve_time_s: 0.7670
wall_time_s: 289.4300
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, `reference_outcome: validated`). The spec now extends the moment ODE to all three components with per-component `_from` keys, so the closed form for X1, X2 and X3 is checked against the spec's own generator. The previous pass read `unavailable` and priced the plan as `analytic_unvalidated`. `provenance_as_expected: false` only because the spec still predicts `analytic_unvalidated`; the run reached the stronger tag. That is an upgrade and not a defect.
- mean_rel_err:            X3 6.26e-04 +/- 2.0 x se(7.46e-04) = +/- 1.49e-03 against gate 1e-2. X1 and X2 have exact mean 0 and are checked absolutely: |mean| = 1.84e-04 and 6.23e-04 against se 1.13e-03 and 1.14e-03, tolerance 1e-2. All inside the family-wise multiplier 2.67 x se.
- variance_rel_err:        worst 5.14e-03 (X2) against gate 3e-2. Per component X1 3.47e-03, X2 5.14e-03, X3 3.89e-04. Absolute standard errors are 5.87e-04, 5.89e-04 and 4.52e-04, about 2.3e-03 relative on X1/X2 (+/- 2.0 x se = 4.6e-03). The worst component is 5.8x inside its gate.
- mc_se_rel:               4.06e-03   resolved: true (relative CI widths 4.57e-03 / 4.59e-03 / 8.13e-03 against a bar of 1.5e-02, at 200000 paths)
- functional_rel_error:    not applicable. The spec declares no functional (`functionals_ok: unavailable`), so the moments are the accuracy claim.
- observed_order:          0.4874 +/- 7.7e-03 (expected 0.5, one-sided below the declared floor), median estimator 0.4866. `orders_ok: true`. This is a clean Euler-Maruyama-class strong order, so the solver consumes the supplied `dW`. The per-component readings are 0.487 / 0.499 / 0.517. It sits 0.0126 under the floor, inside the one-sided band and within about 1.6 se, which is not a shortfall.
- strong_rel_err:          0.2450 +/- 1.06e-03 at dt = 0.04 (reverse-triangle upper bound 0.277 at the fitted order). The spec declares no `strong_rel_err_max`, so this is reported and never scored on.
- weak_order:              indeterminate for X1 and X2 (all three observables at the noise floor or not shrinking). X3 reads 1.01 on x and 0.92 on tanh, consistent with the declared weak order 1.0.
- dynkin:                  ok. The first seed read z = 2.32 against a bar of 2.43, which is marginal (`dynkin_replicated: true`), so the check was re-run on 3 seeds. Per-seed worst z were 2.32, 0.78 and 1.11, and the median is 1.11, well inside the bar. The pooled estimate (2.43) did not agree with the median (`pooled_agrees: false`), but the rule decides on the median. The 2.32 comes from `X[:, 0]**2`, whose finer residual difference is inside its own MC noise, so the extrapolation assumed order 1.
- terminal_law:            not declared
- shape:                   skewness X3 = -1.224 +/- 5.8e-03, excess kurtosis X3 = +1.302 +/- 2.4e-02. X1/X2 are symmetric (skewness -0.0015 and -0.0041, se 3.1e-03) and platykurtic (excess kurtosis -0.948 and -0.957, se 3.3e-03). Context only, not gated.
- constraints:             finite: ok (drift 0, headroom 6.0 decades); on_unit_sphere: ok (drift 0, headroom 6.0 decades, bar 1e-8). No gate violation.
- invariants:              ok, worst headroom 6.0 decades.
- reported_moments:        agree with the kernel's recomputation on the same paths to 3.6e-14, so `ddof=1` is correct.
- richardson_stable:       false. It refers to the X1 and X2 mean extrapolation: the X1 value_star (-9.2e-05) moved 0.25 to 0.30 se from the graded value, so that instability is noise on a zero mean and not a bias. X3's own Richardson is stable. The variance dt-bias is 0.025 of its tolerance and `moment_bias_actionable: false`.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Tier A: the closed form was validated against the spec's own operator, IC and BC (`operator_validation_route: spec_generator`, D1 clean). The rubric reads 10 (every checked moment is within tolerance of the exact moments and the estimates are MC-resolved) and the certification ceiling is also 10. `certified: true`.

### Feedback for solver
- None. `solver.py` is unchanged (sha256 f0307b27...). The 9 to 10 move comes entirely from the spec: with the moment ODE extended to all three components, the reference check can run, so the evidence tier is A and not A-. Nothing in the solver was holding the score down.
- For the record, what the kernel measured against this solver: moments 5.8x to 48x inside their gates with MC-resolved intervals, a strong order of 0.487 +/- 0.008 on an intrinsic scheme that consumes the supplied `dW`, a generator identity that holds (median z 1.11 over 3 seeds, bar 2.43), and the sphere constraint satisfied to the 6-decade headroom ceiling.
- Do not add an Ito drift on top of the exponential-map step, and do not swap it for Heun plus renormalisation. `SOLUTION.md` records that Heun plus renormalisation misses both gates (mean +2.0%, variance -5.6% at dt = 0.04).

</review>
