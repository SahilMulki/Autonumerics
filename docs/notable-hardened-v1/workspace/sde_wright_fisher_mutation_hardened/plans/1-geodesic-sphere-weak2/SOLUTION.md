---
id: 1
plan_slug: geodesic-sphere-weak2
scheme: geodesic-random-walk-sphere (time-rescaled exponential-map step in y = sqrt(x) coordinates, weak order 2)
scheme_family: other
boundary_treatment: reflection
strategy: Step the 3-allele state as Brownian motion on the unit sphere in y_k = sqrt(x_k) coordinates with an exact great-circle (exponential-map) rotation driven by the supplied 3-channel increments, with the rotation angle rescaled by (1 - dt/48) so the one-step operator matches the exact semigroup to O(dt^3) and the graded moments carry O(dt^2) bias; map back by x = y^2, which lands in the closed simplex with no clipping.
---

## SDE Reference

Two-dimensional Ito system for the allele frequencies (x1, x2) of the first two of three alleles,
third frequency x3 = 1 - x1 - x2, on the simplex x1 >= 0, x2 >= 0, x1 + x2 <= 1:

```
dx_i = (theta_i - theta * x_i) / 2 dt + sum_j sigma_ij(x) dW_j,      i = 1, 2
sigma sigma^T = a,     a_ij(x) = x_i (delta_ij - x_j)
  a_11 = x1 (1 - x1),  a_22 = x2 (1 - x2),  a_12 = a_21 = -x1 x2
```

| parameter | value |
|---|---|
| theta_1 = theta_2 = theta_3 | 0.5 |
| theta = theta_1 + theta_2 + theta_3 | 1.5 |
| (x1(0), x2(0)) = (X_0, Y_0) | (0.05, 0.15), so x3(0) = 0.80 |
| T | 1.0 |
| noise_dimension (kernel `dW` channels) | 3 |

The spec's declared 3-channel factorisation (used by the generator and Dynkin checks, which depend
only on `a`) is `sigma_ik = (delta_ik - x_i) sqrt(x_k)`, k = 1..3, x3 = 1 - x1 - x2.

**Exact reference values at T = 1** (closed form from the exactly closing moment hierarchy):

| quantity | value |
|---|---|
| E[x1] | 0.199496143390046 |
| E[x2] | 0.246732798664147 |
| Var[x1] | 0.0492068384015501 |
| Var[x2] | 0.0632228803034971 |
| Cov(x1, x2) (`allele_covariance`) | -0.0134310411410518 |

### The coordinates this plan steps in

With theta_1 = theta_2 = theta_3 = 1/2, the substitution `y_k = sqrt(x_k)`, k = 1..3, turns the
full 3-allele system into Brownian motion on the unit sphere |y| = 1:

```
dy = -(1/4) y dt + (1/2) (I - y y^T) dW,        W a 3-dimensional Brownian motion
x_k = y_k^2
```

Ito check (do it once in a comment in the solver): with `x_i = y_i^2`, the drift is
`2 y_i (-y_i/4) + (1/4) sum_k (delta_ik - y_i y_k)^2 = -x_i/2 + (1 - x_i)/4 = (theta_i - theta x_i)/2`,
and the diffusion row is `y_i dW_i - x_i (y . dW)`, whose covariance is
`delta_ij x_i - x_i x_j = a_ij`. The x-image of the channel-k coefficient is `(delta_ik - x_i) y_k`,
which equals the spec's `(delta_ik - x_i) sqrt(x_k)` wherever y_k >= 0 and differs from it only by
a per-channel sign where y_k < 0. That is an orthogonal change of channels, so sigma sigma^T = a
either way.

The faces x_k = 0 are the great circles y_k = 0, which the sphere process crosses freely. The
singular part of the Ito drift of sqrt(x_k), (2 theta_k - 1) / (8 sqrt(x_k)), is identically zero
at theta_k = 1/2. Nothing in these coordinates is singular, and the coefficients are polynomial.

## Numerical Scheme

- **Method**: a geodesic (Lie-group exponential-map) Euler step on the sphere, with a weak-order-2
  time rescale of the rotation angle. Per step, given unit `y` of shape `(M, 3)` and `dW` of shape `(M, 3)`:

  ```
  yw   = sum_k y_k dW_k                      # (M, 1)
  v    = 0.5 * (dW - yw * y)                 # tangent increment, ~ N(0, (dt/4) (I - y y^T))
  rho  = |v|                                 # (M, 1)
  c    = 1 - dt/48                           # weak-order-2 angle rescale (c = 1: plain geodesic Euler)
  phi  = c * rho
  y    = cos(phi) * y + c * sinc(phi/pi) * v # = cos(phi) y + sin(phi) v/rho, safe at rho = 0
  y    = y / |y|                             # removes roundoff drift only; |y| = 1 analytically
  ```

  `np.sinc(z) = sin(pi z)/(pi z)`, so `c * np.sinc(phi/np.pi) * v = sin(phi) * v / rho` exactly and
  needs no `rho == 0` branch.
- **dt**: 0.025 (the contract step; `Nt = max(1, round(T/dt))`, then `dt = T/Nt`, so Nt = 40)
- **num_paths**: 50000 (kernel evaluation count; the harness's scored call uses 200000, then repeats with 50000)
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none. `milstein_eligible: false` (Levy-area reason). The rotation fields are
  non-commuting and the contract supplies no `dW_sub`.
- **Expected strong order**: 0.5. The Levy areas of the non-commuting channel pairs are not used.
  In these coordinates the coefficients are smooth, so expect a clean 0.5 on the CRN ladder.
- **Expected weak order**: 2.0 by construction, for every smooth test function. Note that the spec's
  `expected_weak_order` is 1.0 and the kernel's weak-order band is a non-fatal diagnostic. On a bias
  this small the CRN weak-order estimate is dominated by Monte Carlo noise and may read as out of
  band. That is expected and is not a defect.
- **Reference for scoring**: analytic moments. `analytic_moments.has_analytic_solution == true`, closed
  forms for both means, both variances and the covariance. The spec expects provenance
  `analytic_unvalidated`, because the spec-time reference check cannot pair the per-component 2-D
  keys. The formulas were validated out of band. `allele_covariance` is gated at 10% relative
  (`functionals.allele_covariance`, gate true).

### Why the angle rescale gives weak order 2

The step is rotation-equivariant: the tangent increment is an isotropic Gaussian in the tangent
plane and the step follows the great circle in its direction. So the one-step transition operator
commutes with rotations, and it acts on each space of degree-l spherical harmonics by a scalar,
`lambda_l = E[P_l(cos phi)]` (Funk-Hecke). The exact semigroup multiplies the same space by
`exp(-l(l+1) dt / 8)`. With `rho` Rayleigh of scale `s`, `s^2 = dt/4`, the plain geodesic step
(`c = 1`) gives

```
lambda_l = exp(-l(l+1) dt/8) - (l(l+1)/12) s^4 + O(dt^3)
```

The O(dt^2) defect is proportional to `l(l+1)`, the Laplacian's own eigenvalue. So it is a pure
time rescaling and is removed for every `l` at once by shrinking the effective step to
`dt (1 - dt/24)`, which means scaling the angle by `sqrt(1 - dt/24) = 1 - dt/48 + O(dt^2)`. The graded
quantities sit in low harmonic degrees: the means of x are degree 2, and the second moments of x are
degrees 0, 2 and 4 in y. Their scheme values are therefore exact functions of `lambda_2^Nt` and
`lambda_4^Nt`.

Computed exactly (infinite paths, from the harmonic eigenvalues), relative bias at the contract `dt = 0.025`:

| | E[x1] | Var[x1] | E[x2] | Var[x2] | Cov |
|---|---|---|---|---|---|
| plain geodesic, `c = 1` | +5.3e-04 | +7.8e-04 | +2.8e-04 | +4.6e-04 | -1.2e-03 |
| rescaled, `c = 1 - dt/48` | -3.8e-08 | -9.3e-08 | -2.0e-08 | -2.0e-08 | +6.5e-08 |

Both rows are far below the Monte Carlo error. At 200000 paths, `2 SE / |value|` is about 0.5% and
0.45% on the means, 0.8% and 0.67% on the variances, and 1.6% on the covariance (double these at
50000). This plan is therefore **sampling-limited**, not bias-limited, at the contract step. If the
rescale is ever in doubt, `c = 1` is a correct, still-passing fallback, because its bias is 1/80 of
the covariance tolerance. A sign slip (`c = 1 + dt/48`) roughly doubles the `c = 1` bias, which is
still harmless. Check `c` by halving `dt`: with the rescale the moment differences between `dt` and
`dt/2` should sit at the Monte Carlo noise of the shared paths.

## Implementation Notes

- **This is a time-stepping scheme driven by the supplied increments**, as `problem.md` requires
  ("A discretised time-stepping scheme is required"). It advances Nt = round(T/dt) steps at the
  given `dt`. Each step is a deterministic function of the current state and that step's Brownian
  increment. It never draws from the spherical heat kernel, from any Wright-Fisher transition law, or
  from any per-step moment-matched law. Do **not** declare `exact_sampling_components`: every
  component consumes `dW`, and a near-zero measured strong order on this plan would be a real defect.
- **Initial state**: `y0 = (sqrt(0.05), sqrt(0.15), sqrt(0.80))`, which has |y0| = 1. Step all
  three components of `y`.
- **Return x, not y**: `x_k = y_k^2 / sum_j y_j^2` (the division is a no-op to roundoff).
  `terminal_paths = x[:, :2]`, shape `(num_paths, 2)`, column order (x1, x2).
- **Floating-point simplex guard.** The harness and the kernel's gated constraint test
  `X[:, 0] + X[:, 1] <= 1.0` in floating point. Analytically `x1 + x2 = 1 - y3^2 <= 1`, but when
  `y3^2` is below ~1e-16 the rounded `x1 + x2` can exceed 1 by an ulp. At return, divide any row
  with `x1 + x2 > 1` by its own sum. Say in SOLUTION.md's Results that this is a roundoff guard,
  that it never moves a value by more than ~1e-16, and report how many rows it touched (expected 0).
  Do not write it as `x = np.minimum(x, ...)` or `x = np.clip(x, ...)`: the kernel's state-clip scan
  warns on that shape, and a roundoff guard does not need it. Non-negativity holds automatically,
  because squares are >= 0.
- **Boundary treatment, declared `reflection`.** The exact process is instantaneously reflected at
  each attainable face, since the local BESQ dimension is 2 theta_k = 1, which is a reflected
  Brownian motion squared. In y-coordinates the face is a great circle crossed freely, and
  `x_k = y_k^2` is precisely the reflected image of that crossing. The reflection is therefore exact
  in law by construction, and no state is projected, clipped or mirrored at any step. This is why the
  face does not cost this scheme the O(sqrt(dt)) bias that an x-coordinate Euler step with a clip or
  mirror carries. Measured on such a scheme: +9% on E[x1] at dt = 0.025, which fails the 5% gate.
- **Kernel hooks** (`problem_spec.json` implementation_notes):
  - Signature: `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.
  - When `dW` is given it has shape `(num_paths, Nt, 3)`, already scaled by sqrt(dt). Use it
    exactly: take `Nt = dW.shape[1]`, `dt = T / Nt`, and step `n` uses `dW[:, n, :]` (all three
    channels). Draw no randomness of your own.
  - When `dW is None` (the harness calls), use `rng = np.random.default_rng(seed)` and draw
    `rng.standard_normal((num_paths, 3)) * sqrt(dt)` **per step**. Do not pre-allocate the
    `(num_paths, Nt, 3)` block.
  - `observables = {name: phi}`, where `phi` takes the `(num_paths, 2)` **x-state** array. Map y to x
    before and after each step and accumulate the trapezoid `0.5 * (phi(x_prev) + phi(x_new)) * dt`.
    Return the accumulations as `out["path_integrals"]`. The spec's Dynkin test functions are
    `X[:, 1]**2`, `X[:, 0]*X[:, 1]` and `np.exp(-8.0*X[:, 0])`.
- **Return dict**: `terminal_paths` `(num_paths, 2)`; `empirical_mean` as a list of 2 floats;
  `empirical_variance` as a list of 2 floats with `ddof=1`;
  `functionals = {"allele_covariance": float(np.cov(x1, x2, ddof=1)[0, 1])}`;
  `functional_se = {"allele_covariance": std(z, ddof=1)/sqrt(num_paths)}` with
  `z = (x1 - mean(x1)) * (x2 - mean(x2))`; plus `num_paths`, `dt` and `T`.
- **Two path counts**: the harness calls at 200000 and then 50000 with the same seed. A genuine
  per-call simulation satisfies "differ but agree within noise" automatically. Never cache.
- **Contract**: numpy and the standard library only. No work at import time. Seed only through
  `np.random.default_rng(seed)`. Use the `dt` you are given.
- **Variance reduction: none, deliberately.** There is no payoff. Every graded quantity is already
  MC-resolved at 50000 paths (`2 SE / |value| <= 3.1%` against tolerances of 5% and 10%). An
  antithetic pairing cannot be formed from kernel-supplied increments without discarding half of
  them. And the binding quantity, the covariance, is an even functional of the deviations, where
  antithetic pairing in W buys little.
- **Cost**: 3-vector operations on `(num_paths, 3)` arrays for 40 steps. Well under a second at 200000 paths.

## Results

Run: `uv run python workspace/sde_wright_fisher_mutation_hardened/plans/1-geodesic-sphere-weak2/solver.py`
(dt = 0.025, Nt = 40, T = 1, seed 42, per-step 3-channel draws; scheme as specified, c = 1 - dt/48).

| quantity | exact | 200000 paths | rel err | 50000 paths | rel err |
|---|---|---|---|---|---|
| E[x1] | 0.199496143 | 0.199585168 | 4.5e-04 | 0.200684904 | 6.0e-03 |
| E[x2] | 0.246732799 | 0.246764262 | 1.3e-04 | 0.247370398 | 2.6e-03 |
| Var[x1] | 0.049206838 | 0.049408797 | 4.1e-03 | 0.049655620 | 9.1e-03 |
| Var[x2] | 0.063222880 | 0.063235262 | 2.0e-04 | 0.063515587 | 4.6e-03 |
| Cov(x1, x2) (`allele_covariance`) | -0.013431041 | -0.013403230 (SE 1.05e-04) | 2.1e-03 | -0.013676460 (SE 2.11e-04) | 1.8e-02 |

All graded quantities are inside their tolerances (5% mean, 10% variance, 10% covariance) at both path
counts. The two calls differ and agree within sampling noise.

- Constraints: all terminal values finite; min x = 4.4e-13 (non-negative); max(x1 + x2) = 0.9999999995 at 200000
  paths (<= 1).
- Floating-point simplex guard (x1 + x2 > 1 renormalisation): touched **0 rows** at both path counts (it is a
  roundoff guard that would move a value by at most ~1e-16). No clip, projection or mirror is applied to the state.
- `dW` hook: with `dW` of shape (1000, 40, 3) the solver returns dt = 0.025 (Nt from `dW.shape[1]`, no own draws).
- `observables` hook: path_integrals["x2sq"] has shape (1000,). Dynkin spot check, phi = x1*x2 with
  L phi = (x1 + x2)/4 - 2.5 x1 x2, at 200000 paths: lhs 0.035847, rhs 0.035830, residual 1.8e-05.
- `functional_se["allele_covariance"]` = std(z, ddof=1)/sqrt(num_paths), z = (x1 - mean x1)(x2 - mean x2).
- No `dW_sub` argument: the spec declares no `sub_increments_per_step`.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic_unvalidated
estimated_rel_error: 9.120e-03
error_is_estimate: false
observed_order: 0.4951
observed_order_se: 0.0128
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.1501
strong_rel_err_se: 1.166e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
invariants_not_reported: ['dirichlet_stationary_law']
reference_outcome: unavailable
mean_rel_err: 5.959e-03
variance_rel_err: 9.120e-03
functional_name: allele_covariance
functional_rel_tol: 0.1000
functional_rel_error: 0.0155
functional_bias_rel: 2.173e-05
functional_se_rel: 0.0154
functional_limited_by: sampling
order_check: true
mc_se_rel: 7.990e-03
resolved: true
dynkin_z: 0.2078
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 7c23a505a1bd81686807d1916cc0d48f2a27355332c1399b347bdcc55a302dd2
solve_time_s: 0.2550
wall_time_s: 28.5700
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

### Numerical Accuracy
- provenance:              analytic_unvalidated  (reference route: analytic_moments; the spec-time reference check was `unavailable`, which is no evidence rather than weak evidence)
- mean_rel_err:            5.96e-03 (worst component, x1) +/- 2.0 x 9.97e-04 abs SE (family-wise multiplier 2.53); x2: 2.58e-03 +/- 2.0 x 1.13e-03 abs SE. Tolerance 5%. Pass.
- variance_rel_err:        9.12e-03 (worst, x1) +/- 2.0 x 3.97e-04 abs SE; x2: 4.63e-03 +/- 2.0 x 4.20e-04 abs SE. Tolerance 10%. Pass.
- mc_se_rel:               7.99e-03 at 50000 paths   resolved: true (CI width rel 1.61e-02 and 1.33e-02 against a 5e-02 bar)
- functional_rel_error:    1.55e-02 against functional_rel_tol 1.0e-01  (bias 2.17e-05 + sampling 1.54e-02 -> limited by sampling, binding functional allele_covariance). The covariance is -0.013676 +/- 2.0 x 2.11e-04 against the exact -0.013431.
- observed_order:          0.495 +/- 0.013 (expected 0.5, one-sided below the declared floor). Per component: x1 0.508 +/- 0.013, x2 0.495 +/- 0.013. A graded strong error relative bound of 0.155 is reported, with no `strong_rel_err_max` declared, so it is not gated.
- weak_order:              indeterminate, at the noise floor (all three test functions: differences inside 1 SE of the shared-path noise, as the plan predicted). Not scored on.
- dynkin:                  ok, z = 0.208 (worst |z| over the three test functions 0.21, 0.05, 0.14) against the family-wise bar 2.43. One seed; not replicated because the plan was not marginal (|z - bar| = 2.22, outside the 0.7 margin). Extrapolation order was assumed 1 on all three because the finer residual difference sat inside its own MC noise.
- terminal_law:            not declared
- shape:                   skewness x1 1.365 +/- 0.010, excess kurtosis x1 1.192 +/- 0.037; x2 skewness 1.070 +/- 0.009, excess kurtosis 0.190 +/- 0.025
- constraints:             finite true, positivity true (drift 0), simplex true (drift 0), gate_failed none; `dirichlet_stationary_law` not_reported (non-gate, not charged)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                certification -- Tier A-: the reference check could not run, which is no evidence rather than weak evidence. The rubric itself returned 10 ("every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved"); `certified: false` for the same reason.

### What the kernel did and did not establish
- The score is capped at 9 by the reference tier and not by anything the solver did. Every solver-side gate came back clean: moments, MC resolution, constraints, invariants, CRN order ladder, the gated covariance functional and Dynkin. `provenance_as_expected` is true: the spec predicted `analytic_unvalidated` and the run reached it.
- Reference route: `analytic_moments` was used for both means and both variances. The reference's validation outcome was `unavailable`. The plan's own SOLUTION.md already says why: the spec-time check cannot pair the per-component 2-D keys. That is a limit on the spec/formulator side (a validated closed form would put this plan in the 9-10 band at full tier). It is not a solver defect and nothing in `solver.py` can move it.
- The CRN order ladder consumed `dW` correctly: strong order 0.495 +/- 0.013 against the claimed 0.5, so the "every component consumes `dW`, do not declare `exact_sampling_components`" decision in the plan is right. The non-declaration is consistent with the measurement; there is no `undeclared_exact_sampling` finding.
- The dt bias of the graded functional is 2.2e-05 relative, against a tolerance of 1.0e-01 (about 4600x inside). The moment-space Richardson shifts (means 0.15% and variance 0.36% of value at the graded step) are inside 1.4 and 1.8 SE, so they are not real bias. The weak-order-2 angle rescale is not distinguishable from the plain geodesic step at this path count, as the plan itself predicted.
- The strong-error statistic (0.150 relative, self-convergence at dt0, inflation 3.4) carries no gate in this spec (`strong_rel_err_max` null), so it is reported and not scored on.
- Caution on the Dynkin evidence: the generator is built from the spec's own declared 3-channel factorisation, so it does not catch a drift mis-transcribed from `problem.md`. That the plan steps in y = sqrt(x) coordinates and agrees with the spec-derived generator is what makes this reading informative here.

### Feedback for solver
- Nothing to change in `solver.py`. All solver-side checks passed and the 9 is the evidence tier's ceiling for an unvalidated reference, not a deficiency. The only open lever is upstream: a validated closed-form reference (formulator) would lift the cap.
- Sampling is the only error term still visible, and only on the covariance: `functional_se_rel` 1.54e-02 at the kernel's 50000 paths against a 10% gate, so there is no need for more paths or variance reduction. The two-sided comparison of the plan's own Results table (200000 paths: Var[x1] rel err 4.1e-03, covariance 2.1e-03) is consistent with the kernel's numbers.
- Housekeeping, optional: the plan's "Evaluation" section still reads "(Filled by evaluator)"; this block pair is the only part the evaluator writes.

</review>
