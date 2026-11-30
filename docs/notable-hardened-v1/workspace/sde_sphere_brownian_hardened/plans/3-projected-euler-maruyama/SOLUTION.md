---
id: 3
plan_slug: projected-euler-maruyama
scheme: euler-maruyama
scheme_family: euler-maruyama
strategy: Euler-Maruyama on the Ito-converted form dX = -sigma^2 (2 - |X|^2) X dt + sigma (I - X X^T) dW followed by radial projection X <- X/|X| every step, the plain discretised baseline and cross-check.
---

## SDE Reference

Stratonovich, posed on the unit sphere S^2 in R^3:

    dX = sigma * (I - X X^T) o dW,     X(0) = (0, 0, 1),     t in [0, 1]

- `sigma = 0.7`
- `W = (W1, W2, W3)`: three **independent** Brownian motions (noise_dimension = 3)
- State order: `(X1, X2, X3)`; `terminal_paths` columns in that order.
- Ito-converted drift (exact in R^3), component i:
  `-sigma**2 * (2.0 - np.sum(X**2, axis=1)) * X[:, i]`  (equals `-sigma**2 X_i` on the sphere).
- Diffusion matrix: `G(X)[i, k] = sigma * (delta_ik - X[:, i] * X[:, k])`, three independent channels.
  Noise is non-commutative (`[G_j, G_k] = sigma**2 (X_j e_k - X_k e_j)`), so no strong-order-1 Milstein.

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

- **Method**: Euler-Maruyama (Ito form) + radial projection onto S^2 each step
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

    r2   = sum(X**2, axis=1, keepdims=True)
    Xt   = X - sigma**2 * (2 - r2) * X * dt + sigma * (dW_n - X * (X . dW_n))
    X    = Xt / |Xt|

Note for the solver: the radial projection itself contributes the leading part of the inward
drift (`|X + v|^2 = 1 + |v|^2` for tangent v, so normalising shrinks X by ~`1 - sigma^2 dt`), and
the explicit radial Ito drift then mostly cancels in the normalisation. The scheme is still a
consistent weak-order-1 scheme for this problem; just do not expect the drift term to be what moves
the mean.

### Measured at plan time (throwaway probe, not the solver)

dt = 0.04, 25 steps, relative bias vs the exact values:

| paths, seed | mean X3 | var X3 | var X1 | var X2 | max \| \|X\|-1 \| |
|---|---|---|---|---|---|
| 2,000,000, seed 1 | +0.40% | -1.41% | -0.24% | -0.33% | 3e-16 |
| 200,000, seed 42 | +0.20% | -0.58% | -0.27% | -0.07% | 3e-16 |

Passes, but with the least margin of the candidate schemes on var X3 (~-1.4% bias against a 3% gate).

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
- **Stratonovich trap**: the drift is the Ito-converted one; Euler-Maruyama on the bare
  Stratonovich coefficient with no projection keeps E[X3] near 1 and leaves the sphere.
- **Projection is mandatory**: without it, EM drifts off |X| = 1 by O(dt) per step and fails the
  1e-6 sphere gate.
- **Do not swap in Stratonovich Heun + projection**: measured mean X3 +2.0%, var X3 -5.6% at
  dt = 0.04, outside both gates.
- Report `empirical_mean` / `empirical_variance` as plain Python float lists.

## Results

Run: `solve_sde(num_paths=200000, dt=0.04, T=1.0, seed=42)` (Nt = 25, one path-major block of
`dW` with shape `(200000, 25, 3)`).

| component | empirical mean | exact mean | empirical variance | exact variance | var rel err |
|---|---|---|---|---|---|
| X1 | -0.000153 | 0 | 0.254634 | 0.256692 | -0.80% |
| X2 | +0.000601 | 0 | 0.256858 | 0.256692 | +0.06% |
| X3 | 0.615605 | 0.612626 | 0.109541 | 0.111306 | -1.59% |

- X3 mean relative error: +0.49% (gate 1%); variance errors all inside the 3% gate.
- Sphere constraint: max `| |X| - 1 |` = 3.3e-16 (gate 1e-6).
- `dW` hook (explicit increments, Nt taken from `dW.shape[1]`) and `observables` hook (trapezoid
  path integrals, shape `(num_paths,)`) both confirmed working.
- Var X3 carries the least margin (about -1.6% against 3%), consistent with the plan-time probe;
  it is the O(dt) bias of the scheme at dt = 0.04, not noise.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 0.0159
error_is_estimate: false
observed_order: 0.4914
observed_order_se: 7.682e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.2448
strong_rel_err_se: 1.057e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
reference_outcome: validated
mean_rel_err: 4.862e-03
variance_rel_err: 0.0159
moment_bias_binding: variance
moment_bias_frac_tol: 0.1682
moment_bias_actionable: true
order_check: true
mc_se_rel: 4.075e-03
resolved: true
dynkin_z: 2.4123
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: b6e40e1093b3406b5ff0a28480e8571b13294493d10654192786aefe2f7edd4f
solve_time_s: 0.6630
wall_time_s: 259.3500
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, `reference_outcome: validated`; Tier A, `certified: true`, `bound_by: rubric`)
- mean_rel_err:            X3 0.486% against tol 1%, se 7.40e-4 absolute (CI at 2.0x is 0.24% relative); X1, X2 have exact mean 0, absolute errors 1.5e-4 and 6.0e-4 against se 1.13e-3, inside the 0.01 near-zero band at the family-wise multiplier 2.67 over 6 tests
- variance_rel_err:        X1 0.80%, X2 0.06%, X3 1.59% against tol 3%; se 5.85e-4 / 5.88e-4 / 4.46e-4 absolute (X3 about 0.40% relative, so 2.0x is +/-0.80%)
- mc_se_rel:               0.00407   resolved: true (CI width 0.456% / 0.458% / 0.802% against the 1.5% bar at ci_mult 2.0, 200000 paths)
- functional_rel_error:    not applicable, the spec declares no gated functional
- observed_order:          0.4914 +/- 0.0077 (expected 0.5, one-sided below the declared floor; median-based 0.4968; per component 0.491 / 0.503 / 0.518)
- weak_order:              indeterminate, at the noise floor on components 0 and 1 (all test functions rejected as not shrinking); component 2 read 0.77 from two of three functions, reported and never scored on
- dynkin:                  passes. The first seed landed at z = 2.412 against bar 2.428, 0.016 inside it, so it was replicated on 3 seeds and the median z = 1.741 decides (seed z 2.41 / 1.74 / 1.25, worst function X[:,0]**2). Pooled z 3.12 disagrees with the median and the rule decides on the median. The plan was marginal on the first seed
- terminal_law:            not declared
- shape:                   X3 skewness -1.228 +/- 0.006, excess kurtosis 1.321 +/- 0.025; X1 skewness -0.002 +/- 0.003, excess kurtosis -0.945 +/- 0.003 (consistent with the uniform-on-sphere marginal, whose excess kurtosis is -1.2 at stationarity)
- constraints:             finite: true; on_unit_sphere: true (drift 0.0 against bar 1e-8, 6 decades of headroom); invariants_ok: true
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved. Certification: Tier A, the closed form was validated against the spec's own operator, IC and BC (cap 10)

### Why this moved from 9 to 10
The revised spec extends `verification.moment_ode` to all three components with per-component `_from` keys (`mean_X_from`, `variance_X_from`, and so on). The kernel can now check the declared closed form for X1, X2 and X3 against the exactly closing moment ODE, so `reference_outcome` moved from `unavailable` to `validated` and the provenance from `analytic_unvalidated` to `analytic`. The previous pass was capped at 9 by the certification ceiling alone: the rubric already gave 10. `solver_sha256` is unchanged (b6e40e10...), and the moments, order, Dynkin and constraint numbers are identical to the earlier pass. This is a change in the evidence behind the reference and not in the solver.

`provenance_as_expected: false` is only that the spec still declares `expected_provenance: analytic_unvalidated` while the run reached `analytic`. It is a stale expectation in the spec, it is not a solver defect, and it was not scored on.

### Feedback for solver
- None

</review>
