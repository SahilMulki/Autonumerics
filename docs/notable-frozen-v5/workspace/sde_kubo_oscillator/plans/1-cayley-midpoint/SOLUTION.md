---
id: 1
plan_slug: cayley-midpoint
scheme: stratonovich-implicit-midpoint
scheme_family: implicit
strategy: Stratonovich implicit midpoint rule on the coefficients as written, which for this linear skew system is a closed-form Cayley-transform step that conserves |X| exactly on every path and is strong order 1.0.
---

## SDE Reference

Stratonovich system, one Brownian channel, state X = (X1, X2) = (X, Y):

    dX1 = -a X2 dt - sigma X2 o dW
    dX2 =  a X1 dt + sigma X1 o dW,        X(0) = (X_0, Y_0) = (1, 0)

Compactly `dX = a J X dt + sigma J X o dW`, with `J = [[0, -1], [1, 0]]` (so `J @ J = -I`).

| parameter | value |
|---|---|
| a | 1.0 |
| sigma | 1.0 |
| X_0 | 1.0 |
| Y_0 | 0.0 |
| T0, T | 0.0, 1.0 |

- Stratonovich drift (what this scheme uses): `[-a*X2, a*X1]`
- Diffusion column (identical in Ito and Stratonovich form): `[-sigma*X2, sigma*X1]`
- Ito-equivalent drift (for reference only; NOT used by this scheme): `[-a*X2 - 0.5*sigma**2*X1, a*X1 - 0.5*sigma**2*X2]`
- Exact flow: rotation of X(0) by `theta_t = a*t + sigma*W_t`; `|X(t)| = 1` on every path.

## Numerical Scheme

- **Method**: Stratonovich implicit midpoint rule (a Gauss collocation / Cayley-transform step).
  Per step, with `phi_n = a*dt + sigma*dW[:, n]` (one scalar per path):

      X_{n+1} = X_n + phi_n * J @ (X_n + X_{n+1}) / 2

  i.e. `(I - (phi_n/2) J) X_{n+1} = (I + (phi_n/2) J) X_n`. The matrix `I - c J` is always
  invertible (`(I - cJ)(I + cJ) = (1 + c^2) I`), so the step is well defined for every
  increment, however large. Solved in closed form, with `c = phi_n / 2`:

      X1_{n+1} = ((1 - c**2) * X1_n - 2*c * X2_n) / (1 + c**2)
      X2_{n+1} = (2*c * X1_n + (1 - c**2) * X2_n) / (1 + c**2)

  This is a rotation by the angle `2*arctan(phi_n/2)` rather than `phi_n`; the difference,
  `phi^3/12 + O(phi^5)`, is the scheme's discretization error.
- **dt**: 0.04 (the contract step; Nt = 25). Take `Nt = dW.shape[1]`, `dt = T/Nt` when `dW` is supplied.
- **num_paths**: 50000 for the kernel's moment runs (`evaluation_thresholds.num_paths`); the
  graded contract call uses 2000 (`graded_num_paths`). Use whatever `num_paths` you are handed.
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: not applicable (Stratonovich scheme on the Stratonovich coefficients).
- **Expected strong order**: 1.0 (single noise channel; spec `verification.expected_strong_order = 1.0`)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic. Exact moments (`analytic_moments`, validated against the
  closing `moment_ode`) and, because the problem is graded path by path, the exact pathwise
  solution on the same increments (`verification.pathwise_reference`): relative strong error
  gated at 20% (`strong_rel_err_max`). Formulator's measurement for this scheme at dt = 0.04:
  0.018 / 0.015 (X / Y), E|X_T|^2 = 1.0000.

## Implementation Notes

- **The coefficients are Stratonovich.** This scheme is a Stratonovich integrator, so it uses the
  drift `a*J@X` **as written** — do NOT add the Ito correction `-0.5*sigma**2*X`. Adding it would
  double-count the correction and the amplitude would decay like `e^{-sigma^2 t/2}`.
- **Do not replace the Cayley factors with `cos(phi_n)`, `sin(phi_n)`.** A per-step rotation by
  exactly `phi_n` composes to the exact rotation by `a*T + sigma*W_T` — that is the closed-form
  solution transcribed, it carries no discretization error at any `dt`, and the harness
  **excludes** such a run (problem.md: "A discretised scheme is required"). The rational
  `(1 - c^2)/(1 + c^2)`, `2c/(1 + c^2)` form is the midpoint rule and is what is wanted.
  Equivalently, you may form the 2x2 linear solve per path explicitly; the result is identical.
- **Use the supplied `dW`** (shape `(num_paths, Nt)`, already scaled by `sqrt(dt)`), one column per
  step, and draw no randomness of your own. When `dW is None`, seed
  `rng = np.random.default_rng(seed)`, `Nt = max(1, round(T/dt))`, `dt = T/Nt`,
  `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
- **Do not declare `exact_sampling_components`.** Every component is stepped with the supplied
  increments; the CRN order study should measure this scheme's order (~1.0) and it is the evidence
  that separates the plan from a transcription.
- **Amplitude.** `|X_{n+1}| = |X_n|` holds to rounding on every path, so the gated martingale
  constraint `X1^2 + X2^2` (reference 1.0, tol 0.10) is met with large margin. A useful
  self-check: `max |1 - (X1^2 + X2^2)|` over paths should be ~1e-15.
- **Observables hook.** Support `observables: dict | None` and return `path_integrals` (trapezoid
  rule, as in the manual template) — the Dynkin check uses test functions `X[:, 0]`,
  `X[:, 0]*X[:, 1]`, `np.tanh(X[:, 1])`, each taking the `(num_paths, 2)` state. The kernel's
  generator is the Ito one (with the correction); that is correct and is not something to mirror
  in the scheme.
- **Return**: `terminal_paths` shape `(num_paths, 2)` in column order (X, Y); `empirical_mean` and
  `empirical_variance` (ddof=1) as lists of two floats; also `num_paths`, `dt`, `T`.
  Exact targets at T = 1: mean (0.327710, 0.510378), variance (0.364447, 0.267674).
- No barrier, no absorbing boundary, no priced payoff: no boundary treatment and no variance
  reduction applies (the grade is pathwise against the harness's own increments).
- `solve_sde` importable with no work at module load; numpy + stdlib only; no hardcoded `dt`.

## Results

Run: `solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)` (Nt = 25).

- Empirical mean (X, Y): (0.335395, 0.515565)  [exact 0.327710, 0.510378]
- Empirical variance (X, Y): (0.358565, 0.263150)  [exact 0.364447, 0.267674]
- max |1 - (X1^2 + X2^2)| over paths: 3.8e-15 (amplitude conserved to rounding)
- `dW` hook and `observables` hook both confirmed working.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 0.0234
error_is_estimate: false
observed_order: 0.9628
observed_order_se: 0.0111
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0175
strong_rel_err_se: 1.296e-04
strong_rel_err_tol: 0.2000
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: implicit
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
reference_outcome: validated
mean_rel_err: 0.0234
variance_rel_err: 0.0169
moment_bias_binding: mean
moment_bias_frac_tol: 0.0722
moment_bias_actionable: false
order_check: true
mc_se_rel: 6.970e-03
resolved: true
dynkin_z: 1.5483
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 8c7c362b1d0fd32b6ec234ae1288ca34ecda3790f2c58b9a598d50220c3c5d27
solve_time_s: 0.1170
wall_time_s: 5.2500
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

### Numerical Accuracy
- provenance:              analytic  (analytic_moments, validated against the spec's operator)
- mean_rel_err:            0.0234 (component 0) +/- 2.0 x 0.00268 abs SE (tol 0.05; component 1: 0.0102)
- variance_rel_err:        0.0169 (component 1) +/- 2.0 x 0.00183 abs SE (tol 0.10; component 0: 0.0161)
- mc_se_rel:               0.00697   resolved: true (CI widths 0.0099 / 0.0137 against bar 0.05)
- functional_rel_error:    not declared (functionals_ok unavailable)
- observed_order:          0.963 +/- 0.011 (expected 1.0, one-sided below the declared floor); median-based order 0.879
- weak_order:              1.097 (x and tanh agree at about 1.10; x2 at the noise floor and not used)
- dynkin:                  ok, z = 1.55 against bar 2.43; 1 seed, not replicated (not marginal)
- terminal_law:            not declared
- shape:                   skewness -0.699 +/- 0.007 / -1.162 +/- 0.009, excess kurtosis -0.721 +/- 0.014 / 0.429 +/- 0.028 (components 0 / 1)
- constraints:             finite true, martingale true (drift 0.0, headroom 6.0 decades)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                strong_gate_not_measured. The problem declares a pathwise strong-error gate (strong_rel_err_max 0.2). The kernel's strong error (0.0175 +/- 0.00013) is a self-convergence estimate calibrated for ranking, so the gate could not be evaluated. certified: false.

Every rubric row cleared, with no abstention: moments, variance, MC resolution, Dynkin, strong order and constraints all pass. The cap at 9 is not a defect in the solver. The strong gate has a self-convergence estimate 11x inside its 0.2 tolerance, but the kernel does not accept that as a measurement. The graded dt bias is 0.36% of the mean (7% of its tolerance) and 0.72% of the variance (7% of its tolerance), so it is not actionable.

### Feedback for solver
- Nothing needs to change. The solver consumes the supplied `dW`, takes `Nt = dW.shape[1]`, uses the Stratonovich coefficients without an Ito correction, and has no `cos`/`sin`/`arctan` shortcut (grep confirmed). The CRN ladder measures a genuine strong order of 0.96 +/- 0.01, which is a real discretization and not a transcription of the closed form.
- The 9 is bounded by the kernel's inability to evaluate the pathwise strong gate. No solver action raises it.
- The solver's own `empirical_mean` and `empirical_variance` agree with the kernel's recomputation to 7e-15.

</review>
