---
id: 2
plan_slug: sphere-rotation-splitting
scheme: rotation-splitting-on-sphere
scheme_family: other
boundary_treatment: reflection
strategy: In square-root coordinates y_k = sqrt(x_k) the theta_k = 1/2 process is Brownian motion on S^2, whose generator is (1/2) sum over the three coordinate planes of (L_ij/2)^2; advance it by composing the three exact plane rotations with angles 0.5*dW_k in palindromic (alternating) order, so every step is an exact isometry of the sphere and the state stays in the simplex by construction.
---

## SDE Reference

Three-allele Wright-Fisher diffusion with parent-independent mutation. State (x1, x2) = (X, Y),
x3 = 1 - x1 - x2, on the simplex x1 >= 0, x2 >= 0, x1 + x2 <= 1.

    dx_i = (theta_i - theta*x_i)/2 dt + sum_j sigma_ij(x) dW_j,   i = 1, 2
    a_ij(x) = (sigma sigma^T)_ij = x_i (delta_ij - x_j)

Spec factorisation (3 channels, `noise_dimension = 3`): G_ik = sqrt(x_k) (delta_ik - x_i), k = 1..3.
`problem.md` leaves the factorisation and the channel count to the solver (requirement R7). This
plan uses a different but equally valid three-channel driving, described below.

| parameter | value |
|---|---|
| theta_1 = theta_2 = theta_3 | 0.5 |
| theta | 1.5 |
| X_0, Y_0 | 0.05, 0.15 (so x3(0) = 0.80) |
| T | 1.0 |

Exact references at T = 1 (`analytic_moments.values_at_T`):

| quantity | value |
|---|---|
| mean x1 | 0.19949614339004582 |
| var x1 | 0.04920683840155012 |
| mean x2 | 0.2467327986641473 |
| var x2 | 0.0632228803034971 |
| allele_covariance = Cov(x1, x2) | -0.013431041141051772 |

## Numerical Scheme

- **Method**: operator splitting into three exact rotation flows on S^2 (a Lie-group, Ninomiya-Victoir-type composition with deterministic palindromic ordering).
- **dt**: 0.025 (`Nt = max(1, round(T/dt))`, `dt = T/Nt`)
- **num_paths**: 50000 for development; the harness also calls 200000.
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 1.0
- **Milstein correction**: not applicable (`milstein_eligible: false`, Levy areas).
- **Expected strong order**: 0.5 (the three rotation fields do not commute)
- **Expected weak order**: 1.0 declared. The palindromic composition is nominally second order
  weakly, but that claim is not graded, so 1.0 is declared conservatively.
- **Reference for scoring**: analytic moments (`analytic_moments`, cross-checked by `verification.moment_ode`)

### The transform

With y_k = sqrt(x_k), k = 1..3 (|y| = 1), Ito's formula applied to the spec's SDE gives

    dy_k = [ (2 theta_k - 1)/(8 y_k) - (2 theta - 1) y_k / 8 ] dt + (1/2)(dW_k - y_k sum_j y_j dW_j).

With theta_k = 1/2 the singular term vanishes, so dy = (1/2)(I - y y^T) dW - y/4 dt. This is
Brownian motion on S^2 with generator (1/8) Laplacian_S. Faces x_k = 0 become the great circles
y_k = 0, and crossing one is exactly the reflection x_k -> face -> back that theta_k/2 = 1/4 implies.

### The splitting

On S^2 in R^3, Laplacian_S = L_12^2 + L_13^2 + L_23^2 with L_ij = y_i d/dy_j - y_j d/dy_i. Hence

    (1/8) Laplacian_S = (1/2) sum_{planes} (L_ij / 2)^2,

a sum of three squared vector fields. Each field's flow is an exact rotation of the (i, j) plane.
Driving field k by the Brownian channel k gives, per step n, with dW_n of shape (num_paths, 3):

    planes = [(0, 1), (0, 2), (1, 2)]           # channel k drives plane k
    order  = [0, 1, 2] if n is even else [2, 1, 0]
    for k in order:
        (i, j) = planes[k];  phi = 0.5 * dW_n[:, k]
        y_i, y_j = cos(phi) y_i - sin(phi) y_j,  sin(phi) y_i + cos(phi) y_j

The angle variance is dt/4, which gives generator contribution (1/2)(dt/4) L_ij^2 per field and
matches (1/8) Laplacian_S. There is **no drift sub-step**: the Ito drift -y/4 is the curvature of
the rotation flows. Use the alternating order, not a random coin per step. A coin is randomness of
the solver's own, which the CRN ladder forbids when `dW` is supplied.

Output: x_k = y_k^2 / |y|^2. Return `terminal_paths = x[:, :2]`.

## Implementation Notes

- **Initial condition**: y_0 = (sqrt(0.05), sqrt(0.15), sqrt(0.80)). Carry all three components.
- **Increments**: when `dW` is supplied it has shape `(num_paths, Nt, 3)`. Take `Nt` from it, set
  `dt = T/Nt`, and use it exactly with no other randomness. Otherwise draw
  `np.sqrt(dt) * rng.standard_normal((num_paths, Nt, 3))`.
- **Exact isometry**: each rotation preserves |y| to rounding. Renormalise once per step only to
  stop drift accumulating at the 1e-16 level.
- **Simplex constraint (gated)**: x = y^2/|y|^2 is non-negative exactly. If `x1 + x2` exceeds 1 by
  an ulp, set `x2 = min(x2, 1 - x1)` and report it in Results as a roundoff guard. The boundary
  treatment is the transform, not this guard.
- **Validity condition**: vanishing of (2 theta_k - 1)/(8 y_k) needs theta_k = 1/2 exactly. Assert it.
- **Functionals**: `functionals["allele_covariance"] = np.cov(x1, x2, ddof=1)[0, 1]`, plus
  `functional_se["allele_covariance"] = std((x1-m1)*(x2-m2), ddof=1)/sqrt(num_paths)`.
- **Two path counts**: 200000 and 50000 at the same seed give different estimates naturally.
  Nothing may be cached or hardcoded.
- **Dynkin hook**: support `observables` with trapezoid path integrals of phi(x) on the 2-column
  state. The spec's functions are x1^2, x1*x2 and exp(x1 + 2 x2).
- **Scoping measurement (plan-creator, 400k paths, not a gate)**: at dt = 0.025 all five graded
  moments were within 0.2% of the reference, and within about 1% even at dt = 0.1. A CRN strong
  ladder read orders of about 0.49, as declared.
- `scheme_family: other`: an exact-flow rotation splitting is not one of the listed families.
- **Admissibility**: this is a discretised time-stepping scheme at the given dt, driven only by the
  supplied increments, as the brief requires. No exact terminal or transition law is sampled, so
  `exact_sampling_components` is not declared.

## Results

Run: `uv run python solver.py` (dt = 0.025, T = 1, seed 42, `Nt = 40`). Terminal state is `terminal_paths` of
shape `(num_paths, 2)`; the 3-component sphere state is carried internally and `x = y^2/|y|^2`.

| quantity | reference | 200000 paths | 50000 paths |
|---|---|---|---|
| mean x1 | 0.199496 | 0.199381 (0.06%) | 0.198435 (0.53%) |
| mean x2 | 0.246733 | 0.247164 (0.17%) | 0.246660 (0.03%) |
| var x1 | 0.049207 | 0.049380 (0.35%) | 0.048992 (0.44%) |
| var x2 | 0.063223 | 0.063308 (0.13%) | 0.063369 (0.23%) |
| allele_covariance | -0.013431 | -0.013426 +/- 0.000105 (0.04%) | -0.013685 +/- 0.000210 (1.9%) |

- The two path counts differ and agree within sampling noise (covariance estimates differ by 1.2 combined s.e.).
- Simplex constraint: holds for every terminal state at both path counts. The roundoff guard
  (`x2 = min(x2, 1 - x1)`) fired **0 times** (max excess 0.0); the boundary treatment is the transform alone.
- `dW` hook: with a supplied `(1000, 100, 3)` array the solver takes `Nt = 100`, `dt = 0.01` and draws no randomness.
- `observables` hook: trapezoid path integrals returned for `x1^2`, `x1*x2`, `exp(x1 + 2 x2)`. Quick Dynkin check on
  `x1*x2` at 20000 paths, dt = 0.025: `E[phi(X_T)] = 0.03514` vs `phi_0 + E[int L phi] = 0.03604` (residual -9e-4,
  consistent with the O(dt) trapezoid bias; the kernel's ladder extrapolates it).
- `functionals["allele_covariance"]` with `functional_se` = std((x1-m1)(x2-m2), ddof=1)/sqrt(num_paths).

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 5.317e-03
error_is_estimate: false
observed_order: 0.4769
observed_order_se: 0.0115
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.2300
strong_rel_err_se: 1.659e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 5.506e-03
invariant_worst_headroom: 0.2592
reference_outcome: validated
mean_rel_err: 5.317e-03
variance_rel_err: 4.369e-03
functional_name: allele_covariance
functional_rel_tol: 0.1000
functional_rel_error: 0.0153
functional_bias_rel: 1.298e-05
functional_se_rel: 0.0153
functional_limited_by: sampling
order_check: true
mc_se_rel: 8.064e-03
resolved: true
dynkin_z: 0.8255
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: cc9109dbd5c80e287cb6bb602e0aa8c25d25bb75de81c991ee9b005d90065d16
solve_time_s: 0.2020
wall_time_s: 13.2300
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's own operator; surrogate_ok unavailable because it was not needed, `moment_ode` is not the route used)
- mean_rel_err:            5.3e-03 (component 0, worst) +/- 2.53 x 9.9e-04 absolute se (family-wise multiplier over 4 tests); component 1 is 3.0e-04. Tolerance 5e-02
- variance_rel_err:        4.4e-03 (component 0) +/- 2.53 x 3.95e-04 absolute se; component 1 is 2.3e-03. Tolerance 1e-01
- mc_se_rel:               8.06e-03   resolved: true (CI width / reference is 1.6e-02 and 1.3e-02 on the two components against a 5e-02 bar)
- functional_rel_error:    1.53e-02 against functional_rel_tol 1.0e-01  (bias 1.3e-05 + sampling 1.53e-02 -> limited by sampling, binding functional allele_covariance). Covariance 50000-path value -0.013685 against reference -0.013431. The sampling term is about 6.5x inside the gate and the dt bias is negligible, with ladder orders reading 3.6 on a difference at the noise floor
- observed_order:          0.477 +/- 0.0115 (expected 0.5, one-sided below the declared floor). Component 0 reads 0.478 and component 1 reads 0.477, median 0.486. It is about 2 s.e. under 0.5 and inside the 0.4 band, so `orders_ok` is true. The scheme consumes the supplied dW, and it is a real strong-order-1/2 scheme and not a near-zero reading
- strong_rel_err:          0.230 +/- 0.0017 on component 0 (graded-norm reverse-triangle bound 0.237). The spec declares no `strong_rel_err_max`, so this is reported and ungated
- weak_order:              indeterminate, at the noise floor for all three test functions on both components
- dynkin:                  ok, z = 0.83, 0.50 and 0.12 on the three declared test functions against a family-wise bar of 2.43. Seeds: 1, not replicated because |z - bar| = 1.60 is outside the 0.7 margin, so the plan was not marginal. The extrapolation order was assumed 1 because the finer residual difference is inside its own MC noise
- terminal_law:            not declared by the spec
- shape:                   skewness 1.379 +/- 0.010 and excess kurtosis 1.251 +/- 0.038 (component 0); skewness 1.076 +/- 0.009 and excess kurtosis 0.212 +/- 0.025 (component 1)
- constraints:             finite true (drift 0), simplex true (drift 0, headroom 6 decades), estimator_stability true (drift 5.5e-03 against bar 1e-02, headroom 0.26 decades, non-gate). `gate_violation` false, `neg_fraction` 0
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved. Tier A certification cap is also 10

### Reading the checks
- `reported_moments_agree` is true with a relative difference of 0, so the `ddof=1` handling is correct.
- `richardson_stable` is true. Graded-step bias is 0.038% of the mean and 0.112% of the variance (fractions of tolerance 0.8% and 1.1%), neither flagged real. Component 0's variance Richardson shift is 2.07 s.e., slightly outside noise but at 0.46% of the value and well under the 10% tolerance, so it is not actionable.
- No `exact_sampling_components` declaration is needed. The step consumes `dW` exactly, which the strong order of 0.477 confirms. `undeclared_exact_sampling` is absent and the declaration the plan chose (none) is correct. The rule is non-consumption, and this plan consumes.
- The solver and SOLUTION.md agree: three palindromic plane rotations, no clip, no drift sub-step, roundoff guard never fired. No `agent_cap` applied and none was warranted.
- Skipped checks: `cross_plan_agreement` and `cross_check_ok` are unavailable (no sibling consensus requested, no declared functional ordering). `terminal_law_ok` and `cross_moment_ok` are unavailable because the spec declares neither. None of these counts against the plan.
- Scope note on the Dynkin check: the generator is built from the spec's own drift and diffusion, so it establishes that the paths satisfy that generator and not that the spec transcribes `problem.md` correctly. The analytic reference was validated separately.

### Feedback for solver
- None. The score is 10 and certified, so no change is needed.
- Optional only: the functional's sampling term (1.5% at 50000 paths) is the one non-negligible error. An antithetic pairing (y -> reflected rotation angles of opposite sign) would trim it, but it is nowhere near binding against the 10% gate.
- Optional only: the observed strong order sits at 0.477 +/- 0.012 against the 0.5 floor. That is within the band and expected for non-commuting rotation fields, so no declaration or code change is called for.

</review>
