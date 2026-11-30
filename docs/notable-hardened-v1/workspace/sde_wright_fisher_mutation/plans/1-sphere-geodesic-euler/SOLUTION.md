---
id: 1
plan_slug: sphere-geodesic-euler
scheme: geodesic-euler-on-sphere
scheme_family: other
boundary_treatment: reflection
strategy: Map the simplex to the unit sphere by y_k = sqrt(x_k), where theta_k = 1/2 makes the process exactly Brownian motion on S^2 (generator Laplacian/8), and step it with a geodesic (exponential-map) Euler step driven by the three supplied increments, so the state never leaves the simplex and needs no clipping.
---

## SDE Reference

Three-allele Wright-Fisher diffusion with parent-independent mutation. State (x1, x2) = (X, Y),
x3 = 1 - x1 - x2, on the simplex x1 >= 0, x2 >= 0, x1 + x2 <= 1.

    dx_i = (theta_i - theta*x_i)/2 dt + sum_j sigma_ij(x) dW_j,   i = 1, 2
    a_ij(x) = (sigma sigma^T)_ij = x_i (delta_ij - x_j)

Spec factorisation (3 channels, `noise_dimension = 3`): G_ik = sqrt(x_k) (delta_ik - x_i), k = 1..3,
which also gives dx3 = -(dx1 + dx2) automatically (the columns of the full 3x3 G sum to zero).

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

- **Method**: geodesic Euler (exponential-map random walk) for the square-root coordinates on S^2.
- **dt**: 0.025 (the contract step; `Nt = max(1, round(T/dt))`, `dt = T/Nt`)
- **num_paths**: 50000 for development; the harness also calls 200000. Both must work.
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 1.0
- **Milstein correction**: not applicable (multi-D, non-commutative, Levy areas; `milstein_eligible: false`).
- **Expected strong order**: 0.5
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`analytic_moments`, cross-checked by the exactly closing `verification.moment_ode`)

### The transform (why this works)

Put y_k = sqrt(x_k) for k = 1, 2, 3, so |y| = 1. By Ito, with G_kj = y_j (delta_kj - y_k^2):

    dy_k = (1/(2 y_k)) dx_k - (1/(8 y_k^3)) a_kk dt
         = [ (2 theta_k - 1)/(8 y_k)  -  (2 theta - 1) y_k / 8 ] dt  +  (1/2) (dW_k - y_k sum_j y_j dW_j)

With **theta_k = 1/2 the singular term (2 theta_k - 1)/(8 y_k) vanishes identically**, and with
theta = 3/2 the remaining drift is -y/4. In vector form

    dy = (1/2) (I - y y^T) dW  -  (1/4) y dt,

which is exactly Brownian motion on the unit sphere S^2 with generator (1/8) Laplacian_S (ambient
Ito form of BM on S^{n-1} with generator (c^2/2) Laplacian_S is c P_y dW - c^2 (n-1)/2 y dt; here
c = 1/2, n = 3). The stationary law, uniform on the sphere, pushes forward under x = y^2 to
Dirichlet(1/2, 1/2, 1/2), as `problem.md` states. That is a consistency check on the transform, not
something to sample.

The boundary faces x_k = 0 are the great circles y_k = 0. A path crossing y_k = 0 corresponds to
x_k = y_k^2 touching the face and being **reflected** back into the simplex. That is the correct
behaviour for theta_k / 2 = 1/4 (an attainable, instantaneously reflecting face). The scheme
therefore keeps every terminal state in the simplex **by construction**, without a clip, a
projection or a rejection.

### The step (consumes the supplied 3-channel increment exactly)

Per step n, with dW_n of shape (num_paths, 3):

    v       = 0.5 * (dW_n - (dW_n . y) y)          # tangent projection, per path
    a       = |v|
    y_new   = cos(a) * y + sin(a) * v / a          # geodesic step; use v itself when a == 0
    y_new  /= |y_new|                               # roundoff renormalisation only

The Ito drift -y/4 is **not** added separately. The geodesic supplies it, since
E[cos|v| - 1] = -E|v|^2/2 = -dt/4. Adding it explicitly would double it.

Output: x_k = y_k^2 / |y|^2. Return `terminal_paths = x[:, :2]`.

## Implementation Notes

- **Initial condition**: y_0 = (sqrt(0.05), sqrt(0.15), sqrt(0.80)). Carry all three y components;
  x3 is not optional, because it is the third sphere coordinate.
- **Increments**: when the evaluator passes `dW`, it has shape `(num_paths, Nt, 3)` (three channels,
  `noise_dimension = 3`). Take `Nt` from its shape, set `dt = T/Nt`, and draw no randomness of your
  own. Otherwise draw `np.sqrt(dt) * rng.standard_normal((num_paths, Nt, 3))`, or per step in blocks
  to keep memory bounded at 200000 paths (60 MB for the full array at Nt = 40, which is acceptable).
- **Channel identity**: ambient channel j corresponds to the spec's channel j as long as y_j > 0.
  After a sign flip of y_j (a face visit) it drives the path with -dW_j, which has the same law. The
  CRN ladder compares this plan with itself across dt levels, so pathwise identity with the spec's G
  is not needed.
- **Simplex constraint (gated)**: x = y^2 / |y|^2 is >= 0 exactly. x1 + x2 = 1 - x3 <= 1 holds up to
  one ulp of rounding. If `x1 + x2 > 1` occurs at the ulp level, set `x2 = min(x2, 1 - x1)` and say
  so in Results. This is a roundoff guard, not a boundary treatment: the boundary treatment is the
  transform. Assert the constraint before returning.
- **Validity condition**: the vanishing of the singular drift needs theta_k = 1/2 **exactly**. Write
  the general drift (2 theta_k - 1)/(8 y_k) - (2 theta - 1) y_k/8 in a comment, and assert that the
  first term is zero for this parameter set.
- **Functionals**: `functionals["allele_covariance"] = np.cov(x1, x2, ddof=1)[0, 1]`, and report
  `functional_se["allele_covariance"] = std((x1 - m1)*(x2 - m2), ddof=1) / sqrt(num_paths)`. Sampling
  SE at 200000 paths is about 0.5% relative, well inside the 10% gate.
- **Two path counts**: the 200000 and 50000 runs share `seed` but draw differently shaped arrays,
  so they give different estimates, as required. Do not cache or hardcode anything.
- **Dynkin hook**: support `observables` and accumulate trapezoid path integrals of phi(x) on the
  2-column x state at each step. The spec's test functions are x1^2, x1*x2 and exp(x1 + 2 x2).
- **Scoping measurement (plan-creator, 400k paths, not a gate)**: at dt = 0.025 every graded moment
  was within MC noise of the reference (|rel err| <= 0.4%), and the bias stayed at the noise floor even
  at dt = 0.1. A CRN strong-error ladder against a fine reference read apparent orders of 0.6–0.8.
  Contamination from the reference level inflates those values. The declared order is 0.5 because
  the tangent fields do not commute.
- `scheme_family: other` because a manifold (geodesic) Euler step is not one of the listed families.
  The spec's `expected_strong_order: 0.5` is still the honest claim.
- **Admissibility**: this is a discretised time-stepping scheme at the given dt, as the brief
  requires. No exact terminal or transition law is sampled (the spherical heat kernel is not used),
  and the step consumes only the supplied Brownian increments. So `exact_sampling_components` is
  not declared.

## Results

Run: `uv run python .../1-sphere-geodesic-euler/solver.py` (dt = 0.025, T = 1, seed = 42, Nt = 40).
Geodesic Euler step on S^2 consuming the supplied (num_paths, Nt, 3) increments; the `dW` and
`observables` hooks both ran. No simplex roundoff guard was triggered (0 hits at either path count),
so the `x2 = min(x2, 1 - x1)` fallback never fired. The simplex constraint is asserted before return.

| quantity | exact | 200000 paths | 50000 paths |
|---|---|---|---|
| mean x1 | 0.199496 | 0.199536 | 0.199190 |
| mean x2 | 0.246733 | 0.247069 | 0.247999 |
| var x1 | 0.049207 | 0.049440 | 0.049194 |
| var x2 | 0.063223 | 0.063275 | 0.063212 |
| allele_covariance | -0.013431 | -0.013485 (SE 1.05e-4) | -0.013362 (SE 2.11e-4) |

Empirical mean (200000 paths): [0.19953572, 0.24706865]
Empirical variance (200000 paths, ddof=1): [0.04944016, 0.06327500]

Worst relative errors at 200000 paths: mean 0.14%, variance 0.47%, covariance 0.40% (all well inside
the 5% / 10% / 10% gates). The two path counts differ and agree within sampling noise.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 5.132e-03
error_is_estimate: false
observed_order: 0.4957
observed_order_se: 0.0128
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.1500
strong_rel_err_se: 1.166e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 3.958e-03
invariant_worst_headroom: 0.4025
reference_outcome: validated
mean_rel_err: 5.132e-03
variance_rel_err: 2.681e-04
functional_name: allele_covariance
functional_rel_tol: 0.1000
functional_rel_error: 0.0159
functional_bias_rel: 8.003e-05
functional_se_rel: 0.0158
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 0.0427
moment_bias_actionable: false
order_check: true
mc_se_rel: 8.012e-03
resolved: true
dynkin_z: 0.2078
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 0d5f6f21538571e0bd1536961f1bd123f2754ffe41a4c587a0ccc52c86dccc90
solve_time_s: 0.2890
wall_time_s: 26.6600
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, reference_outcome validated; the spec's moment_ode agrees to 3e-14 per the spec)
- mean_rel_err:            5.13e-03 (worst component, Y) +/- 2.0 x 1.12e-03 absolute SE (X: 1.54e-03, SE 9.9e-04); bar 5e-02
- variance_rel_err:        2.68e-04 (X) and 1.69e-04 (Y) +/- 2.0 x 3.9e-04 / 4.2e-04 absolute SE; bar 1e-01
- mc_se_rel:               8.0e-03   resolved: true (CI width 1.6e-02 / 1.3e-02 relative, bar 5e-02, both components)
- functional_rel_error:    1.59e-02 against functional_rel_tol 1.0e-01  (bias 8.0e-05 + sampling 1.58e-02 -> limited by sampling, binding functional allele_covariance). Graded-run value -0.013362 at 50000 paths against reference -0.013431. The bias is far below the gate, so the remaining term is the path count alone, and it is already 6x inside the tolerance.
- observed_order:          0.4957 +/- 0.0128 strong (expected 0.5, one-sided below the declared floor); per-component 0.5085 (X) and 0.4957 (Y); median-based 0.4913. The ladder is on the declared design order, so the step consumes the supplied dW.
- weak_order:              indeterminate -- at the noise floor (all three test functions, `used: false`)
- dynkin:                  ok, z = 0.208 (worst per-function |z|) against family-wise bar 2.43; one seed, not marginal (|z - bar| = 2.22, outside the 0.7 margin), so no replication was needed. The extrapolation order was assumed 1 for two functions (finer residual difference inside its own MC noise) and measured as 0.745 for exp(x1 + 2 x2).
- terminal_law:            not declared (the spec has `terminal_law: null`)
- shape:                   skewness 1.368 +/- 0.010 (X), 1.064 +/- 0.009 (Y); excess kurtosis 1.210 +/- 0.038 (X), 0.192 +/- 0.025 (Y). Reported for context; not scored.
- constraints:             finite: true; simplex: true (drift 0.0, headroom 6.0 decades); estimator_stability (non-gate invariant): true, drift 3.96e-03 against bar 1e-02 (headroom 0.40 decades)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric -- every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved

Skip vocabulary on this run: `surrogate_ok: unavailable` and `cross_plan_agreement: unavailable` (Path A, the closed form is the reference and there is no sibling plan to agree with), `cross_check_ok`, `terminal_law_ok` and `cross_moment_ok` unavailable (none declared). None of them counts against the plan.

Things worth knowing about the numbers:
- The strong-error gate was not declared (`strong_rel_err_max: null`, `strong_rel_err_gated: false`). The statistic reads 0.150 at the graded dt (reverse-triangle bound 0.155) and is carried for information only. That is the expected size for a strong-order-0.5 scheme at dt = 0.025 on a process this rough, and it is not a finding against the plan.
- The graded dt carries a real but small variance bias: 4.27e-03 relative, which is 4.3% of the 10% tolerance (`moment_bias_actionable: false`). The mean bias is 1.8e-03, inside noise. A smaller dt would buy nothing the gate rewards.
- Seed-level scatter: `accuracy_seeds` was 0, so the graded error is a single-seed number. The plan's own two path counts (50000 and 200000) differ and agree within sampling noise, as the spec requires.
- No `agent_cap` applied. `solver.py` implements what `SOLUTION.md` describes: a geodesic Euler step that consumes the supplied (num_paths, Nt, 3) increments, with no exact terminal or transition law sampled, no lookup and no clip. The 0 roundoff-guard hits are reported by the solver itself. `exact_sampling_components` is correctly left undeclared: the step consumes `dW`, and the strong order of 0.496 confirms it.

### Feedback for solver
None
</review>
