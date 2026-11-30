---
id: 2
plan_slug: projected-em-sphere
scheme: euler-maruyama-projected (Euler-Maruyama in y = sqrt(x) coordinates, renormalised onto the unit sphere each step)
scheme_family: euler-maruyama
boundary_treatment: reflection
strategy: Take an Euler-Maruyama step of the sphere form dy = -(1/4) y dt + (1/2)(I - y y^T) dW of the 3-allele system in y_k = sqrt(x_k) coordinates with the supplied 3-channel increments, retract it onto |y| = 1 by normalisation, and map back by x = y^2, which lands in the closed simplex with no clipping.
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

Ito check (put it in a comment in the solver): with `x_i = y_i^2`, the drift is
`2 y_i (-y_i/4) + (1/4) sum_k (delta_ik - y_i y_k)^2 = -x_i/2 + (1 - x_i)/4 = (theta_i - theta x_i)/2`,
and the diffusion row is `y_i dW_i - x_i (y . dW)`, whose covariance is
`delta_ij x_i - x_i x_j = a_ij`. The x-image of the channel-k coefficient is `(delta_ik - x_i) y_k`,
the spec's `(delta_ik - x_i) sqrt(x_k)` up to a per-channel sign where y_k < 0. That is an orthogonal
change of channels, so sigma sigma^T = a either way.

The faces x_k = 0 are the great circles y_k = 0, which the sphere process crosses freely. The
singular part of the Ito drift of sqrt(x_k), (2 theta_k - 1) / (8 sqrt(x_k)), is identically zero
at theta_k = 1/2, and the y-coefficients are polynomial.

## Numerical Scheme

- **Method**: Euler-Maruyama in y, followed by the normalisation retraction onto the sphere. Per
  step, given unit `y` of shape `(M, 3)` and `dW` of shape `(M, 3)`:

  ```
  yw    = sum_k y_k dW_k                              # (M, 1)
  ytil  = (1 - dt/4) * y + 0.5 * (dW - yw * y)        # EM: Ito drift + (1/2) P(y) dW
  y     = ytil / |ytil|                               # retraction onto |y| = 1
  ```

  Two details decide the bias, and both are easy to get wrong:
  1. **Use the projected increment `P(y) dW = dW - (y . dW) y`**, not the raw `dW`. The SDE's
     diffusion is `(1/2)(I - y y^T)`. A raw `dW` adds a random radial component, which changes the
     step's angle law after normalisation.
  2. **Keep the Ito drift `-(1/4) y dt`** even though it is radial. After normalisation the step
     turns `y` through the angle `atan(rho / (1 - dt/4))`, `rho = |v|`. Dropping the drift turns it
     through `atan(rho)` instead, which carries about 5x the moment bias. The O(dt^2) per-step defect
     on harmonic degree l is `+1.25 l(l+1) s^4` against `+0.25 l(l+1) s^4`, with `s^2 = dt/4`.
- **dt**: 0.025 (the contract step; `Nt = max(1, round(T/dt))`, then `dt = T/Nt`, so Nt = 40)
- **num_paths**: 50000 (kernel evaluation count; the harness's scored call uses 200000, then repeats with 50000)
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none. `milstein_eligible: false` (Levy-area reason).
- **Expected strong order**: 0.5 (Euler-Maruyama, non-commutative noise, smooth coefficients in y)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments. `analytic_moments.has_analytic_solution == true`, closed
  forms for both means, both variances and the covariance. The spec expects provenance
  `analytic_unvalidated`, because the spec-time reference check cannot pair the per-component 2-D
  keys. The formulas were validated out of band. `allele_covariance` is gated at 10% relative
  (`functionals.allele_covariance`, gate true).

### Expected accuracy at the contract step

The step is rotation-equivariant, so its one-step operator acts on degree-l spherical harmonics by
the scalar `E[P_l(cos phi)]` (Funk-Hecke), and the graded moments are exact functions of the
degree-2 and degree-4 eigenvalues. Computed exactly (infinite paths), relative bias:

| dt | E[x1] | Var[x1] | E[x2] | Var[x2] | Cov |
|---|---|---|---|---|---|
| 0.025 | -1.42e-03 | -2.18e-03 | -7.5e-04 | -1.22e-03 | +3.25e-03 |
| 0.0125 | -7.5e-04 | -1.13e-03 | -3.9e-04 | -6.5e-04 | +1.72e-03 |

The bias is first order in `dt` and, on the covariance, 3% of its tolerance. The Monte Carlo
error dominates: at 200000 paths `2 SE / |value|` is about 0.5% and 0.45% on the means, 0.8% and
0.67% on the variances, and 1.6% on the covariance (double these at 50000). If a run lands further
from the references than these bars allow, the cause is an implementation error, most likely one of
the two details above, and not `dt`.

## Implementation Notes

- **This is a time-stepping scheme driven by the supplied increments**, as `problem.md` requires.
  It advances Nt = round(T/dt) steps at the given `dt`, each a deterministic function of the state
  and that step's increment. It never draws from the spherical heat kernel or any exact or
  moment-matched transition law. Do **not** declare `exact_sampling_components`: every component
  consumes `dW`.
- **Initial state**: `y0 = (sqrt(0.05), sqrt(0.15), sqrt(0.80))`, which has |y0| = 1. Step all
  three components of `y`.
- **The normalisation is a retraction of the y-state onto the sphere, not a clip of x.** It is part
  of the scheme (projected Euler-Maruyama) and acts at every step. It is a division, so the kernel's
  state-clip scan does not flag it, and there is nothing to hide: `x = y^2` is inside the simplex
  for every `y` on the sphere.
- **Return x, not y**: `x_k = y_k^2 / sum_j y_j^2`. `terminal_paths = x[:, :2]`, shape
  `(num_paths, 2)`, column order (x1, x2).
- **Floating-point simplex guard.** The gated constraint `X[:, 0] + X[:, 1] <= 1.0` is tested in
  floating point. Analytically `x1 + x2 = 1 - y3^2 <= 1`, but when `y3^2` is below ~1e-16 the rounded
  sum can exceed 1 by an ulp. At return, divide any row with `x1 + x2 > 1` by its own sum. Say in
  Results that this is a roundoff guard and report how many rows it touched (expected 0). Do not
  write it as `np.minimum`/`np.clip` of the state onto itself, which the state-clip scan warns on.
  Non-negativity is automatic.
- **Boundary treatment, declared `reflection`.** The exact process is instantaneously reflected at
  each attainable face, since the local BESQ dimension is 2 theta_k = 1, a reflected Brownian motion
  squared. In y-coordinates the face is a great circle crossed freely, and `x_k = y_k^2` is the
  reflected image of that crossing. The reflection happens through the coordinate map, so no x-state
  is ever mirrored or clipped, and the scheme does not carry the O(sqrt(dt)) face bias that an
  x-coordinate Euler step with a clip or mirror does. Measured on such a step: +9% on E[x1] at
  dt = 0.025, which fails the 5% gate.
- **Kernel hooks** (`problem_spec.json` implementation_notes):
  - Signature: `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.
  - When `dW` is given it has shape `(num_paths, Nt, 3)`, already scaled by sqrt(dt). Use it
    exactly: take `Nt = dW.shape[1]`, `dt = T / Nt`, and step `n` uses `dW[:, n, :]` (all three
    channels). Draw no randomness of your own.
  - When `dW is None` (the harness calls), use `rng = np.random.default_rng(seed)` and draw
    `rng.standard_normal((num_paths, 3)) * sqrt(dt)` **per step**. Do not pre-allocate the
    `(num_paths, Nt, 3)` block.
  - `observables = {name: phi}`, where `phi` takes the `(num_paths, 2)` **x-state** array. Map y to x
    before and after each step, accumulate `0.5 * (phi(x_prev) + phi(x_new)) * dt`, and return the
    accumulations as `out["path_integrals"]`. The spec's Dynkin test functions are `X[:, 1]**2`,
    `X[:, 0]*X[:, 1]` and `np.exp(-8.0*X[:, 0])`.
- **Return dict**: `terminal_paths` `(num_paths, 2)`; `empirical_mean` as a list of 2 floats;
  `empirical_variance` as a list of 2 floats with `ddof=1`;
  `functionals = {"allele_covariance": float(np.cov(x1, x2, ddof=1)[0, 1])}`;
  `functional_se = {"allele_covariance": std(z, ddof=1)/sqrt(num_paths)}` with
  `z = (x1 - mean(x1)) * (x2 - mean(x2))`; plus `num_paths`, `dt` and `T`.
- **Two path counts**: the harness calls at 200000 and then 50000 with the same seed. A genuine
  per-call simulation satisfies "differ but agree within noise" automatically. Never cache.
- **Contract**: numpy and the standard library only. No work at import time. Seed only through
  `np.random.default_rng(seed)`. Use the `dt` you are given.
- **Variance reduction: none, deliberately.** There is no payoff. Every graded quantity is
  MC-resolved at 50000 paths (`2 SE / |value| <= 3.1%` against 5% and 10% tolerances). Kernel-supplied
  increments cannot be antithetically paired without discarding half of them.
- **Cost**: 3-vector operations on `(num_paths, 3)` arrays for 40 steps. Well under a second at 200000 paths.

## Results

Run: `uv run python .../2-projected-em-sphere/solver.py`, dt = 0.025 (Nt = 40), seed 42, per-step draws.

| quantity | exact | M = 200000 | rel err | M = 50000 | rel err |
|---|---|---|---|---|---|
| E[x1] | 0.199496 | 0.199300 | -0.10% | 0.200395 | +0.45% |
| E[x2] | 0.246733 | 0.246571 | -0.07% | 0.247181 | +0.18% |
| Var[x1] | 0.0492068 | 0.0493031 | +0.20% | 0.0495512 | +0.70% |
| Var[x2] | 0.0632229 | 0.0631543 | -0.11% | 0.0634281 | +0.32% |
| Cov(x1, x2) | -0.0134310 | -0.0133595 (se 1.05e-4) | -0.53% | -0.0136339 (se 2.1e-4) | +1.5% |

Printed empirical_mean (M = 200000): [0.1993002, 0.2465709]; empirical_variance: [0.0493031, 0.0631543].
Printed empirical_mean (M = 50000): [0.2003948, 0.2471812]; empirical_variance: [0.0495512, 0.0634281].

All graded quantities are inside their tolerances (5% means, 10% variances, 10% covariance).
Simplex roundoff guard (divide rows with x1 + x2 > 1 by their sum) touched 0 rows in both calls.
Both hooks confirmed: explicit `dW` of shape (M, Nt, 3) is consumed exactly (dt = T / dW.shape[1]),
and `observables` returns `path_integrals` of shape (num_paths,). No `exact_sampling_components`;
every component consumes `dW`. No variance reduction, so `functional_se` is the plain
std(z, ddof=1)/sqrt(M) of the covariance summand.

## Evaluation

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic_unvalidated
estimated_rel_error: 6.997e-03
error_is_estimate: false
observed_order: 0.4952
observed_order_se: 0.0127
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.1502
strong_rel_err_se: 1.168e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
invariants_not_reported: ['dirichlet_stationary_law']
reference_outcome: unavailable
mean_rel_err: 4.505e-03
variance_rel_err: 6.997e-03
functional_name: allele_covariance
functional_rel_tol: 0.1000
functional_rel_error: 0.0156
functional_bias_rel: 1.480e-04
functional_se_rel: 0.0155
functional_limited_by: sampling
order_check: true
mc_se_rel: 7.998e-03
resolved: true
dynkin_z: 0.2027
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 95130101dcec854ca0f1d9b71f2ca2695b076890de5bae0baf47f8725b652bc0
solve_time_s: 0.1910
wall_time_s: 24.3900
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

The plan is correct on every check the kernel ran. The 9 is bound by the certification ceiling (Tier A-: the spec-time reference check was `unavailable`), not by anything in `solver.py`.

### Numerical Accuracy
- provenance:              analytic_unvalidated  (reference route: analytic_moments; `reference_outcome: unavailable`, as the spec predicted, so `provenance_as_expected: true`)
- mean_rel_err:            x1 0.451% +/- 2 x 0.499% (se 9.96e-04 on 0.1995); x2 0.182% +/- 2 x 0.456% (se 1.13e-03 on 0.2467); tolerance 5%. The worst moment error is judged against a family-wise multiplier of 2.53 over the 4 tests.
- variance_rel_err:        x1 0.700% +/- 2 x 0.805% (se 3.96e-04 on 0.04921); x2 0.325% +/- 2 x 0.664% (se 4.20e-04 on 0.06322); tolerance 10%
- mc_se_rel:               7.998e-03 (CI half-width 1.6% on x1 and 1.3% on x2, against a 5% bar). resolved: true. The comparison could decide, so this is not an MC-inconclusive result.
- functional_rel_error:    1.56% against functional_rel_tol 10%  (bias 1.48e-04 + sampling 1.55e-02 -> limited by sampling, binding functional allele_covariance). The ladder's own dt bias is 0.015% of the value. The solver's reported Cov is -0.013634 +/- 2.1e-04 (1 se), against the exact -0.0134310.
- observed_order:          0.4952 +/- 0.0127 (1 se) (expected 0.5, one-sided below the declared floor). Component 0 reads 0.508, component 1 reads 0.495. The 0.005 shortfall from 0.5 is 0.4 se, so it is not distinguishable from 0.5. The ladder is monotone (s1 < s0) and the solver consumes `dW`.
- weak_order:              indeterminate (at the noise floor). `x`, `x2` and `tanh` were each rejected as "at the noise floor, or not shrinking" at 20000 ladder paths. Never scored on.
- dynkin:                  ok. z = +0.047 / -0.203 / +0.133 on `X[:,1]**2`, `X[:,0]*X[:,1]`, `exp(-8 X[:,0])` against a family-wise bar of 2.43. Not replicated (`dynkin_replicated: false`, 1 seed): |z - bar| = 2.23 is outside the 0.7 margin, so this plan was not marginal and one seed settled it. The extrapolation used the assumed p = 1 on all three functions (`assumed_1`), because the finer residual difference sat inside its own MC noise. With z this small the verdict does not depend on that assumption.
- terminal_law:            not declared (no closed-form terminal law in the spec)
- shape:                   skewness x1 1.366 +/- 0.010, x2 1.071 +/- 0.009; excess kurtosis x1 1.198 +/- 0.038, x2 0.193 +/- 0.025. These match the spec's exact hierarchy values (1.368 / 1.070 and 1.209 / 0.197).
- constraints:             finite pass, positivity pass, simplex pass (all with 6.0 decades of headroom, `neg_fraction` 0, no gate violation). `dirichlet_stationary_law` is `not_reported` by design, with no `expr` and no `tol`. The solver's guard touched 0 rows.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                certification -- Tier A-: the reference check could not run, which is no evidence rather than weak evidence

### Reading the skips
- `surrogate_ok: unavailable`. The spec declares an exactly closing `moment_ode`, so a surrogate does exist. The check was unavailable only because the kernel pairs `mean_from` / `variance_from` with the scalar keys `mean_expression` / `variance_expression`, not the per-component keys `mean_X` / `variance_X` / `mean_Y` / `variance_Y` that this 2-D spec uses. The formulator documented this in `analytic_moments.validation_note` and validated the formulas out of band. This is a kernel limitation recorded by the spec, not an undeclared surrogate and not a solver defect.
- `cross_plan_agreement: unavailable` and `cross_check_ok: unavailable`. No sibling plan had been evaluated, and the spec declares no ordering between functionals. Neither counts for or against the plan.
- `terminal_law_ok` and `cross_moment_ok`: `unavailable`, since the spec declares neither a terminal law nor a cross-moment check. The covariance is graded as the `allele_covariance` functional and came back `clean`.
- `strong_rel_err_gated: false`. The spec declares no `strong_rel_err_max`, so the 15.0% self-convergence strong error (bracket 14.4-15.7%, bound 15.5%) is reported and never scored on.
- `provenance_as_expected: true`. The reference route behaved as the spec predicted.

### Feedback for solver
- Nothing to change for the score. Everything the kernel measured passed, and the 9 is a ceiling set by the spec and kernel pairing gap above. A solver edit cannot move it.
- The two details the plan flagged as the likely failure points are both right in `solver.py`. The step uses the projected increment `dw - yw*y` (line 58), and it keeps the radial Ito drift `(1 - dt/4) y`. The measured graded-step bias confirms this: the Richardson shift on the variance is 0.16% of the value (0.80 se) and 0.033% on the x2 mean (0.32 se), both inside noise.
- The plan's Results table is consistent with the kernel's 50000-path run. The kernel's x1 mean is +0.45% and its variance +0.70%, which match the plan's M = 50000 column to the digit.
- The state is never clipped. The simplex guard is a roundoff division, and the clip scan raised no warning.
- No `exact_sampling_components` declaration is needed, and none should be added: the step consumes all three `dW` channels, and the ladder reads 0.495 +/- 0.013, so the order study is measuring a real scheme.
- If the pool wants a stronger statement on the covariance, it is sampling-limited at 1.55% of a 10% gate. More paths would shrink it, but the gate is already cleared by a factor of 6, so no action is needed.

</review>
