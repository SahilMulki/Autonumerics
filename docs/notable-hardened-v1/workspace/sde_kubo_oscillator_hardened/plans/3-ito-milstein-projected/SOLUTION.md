---
id: 3
plan_slug: ito-milstein-projected
scheme: milstein
scheme_family: milstein
strategy: Ito Milstein on the Ito-converted system (drift carries the -0.5*sigma^2*Z correction; single channel so no Levy area), followed by projection onto |Z| = 1; strong order 1, an Ito-route cross-check on the calculus conversion, and expected to MISS the 1% pathwise gate at dt = 0.04.
---

## SDE Reference

Stratonovich system as stated, one Brownian channel, state (X, Y) = (X1, X2):

    dX = -a*Y dt - sigma*Y o dW
    dY =  a*X dt + sigma*X o dW,        (X, Y)(0) = (1, 0)

Ito form, which this plan integrates (problem_spec.json `ito_conversion`: correction
0.5*sigma^2*A@A@Z = -0.5*sigma^2*Z, A = [[0, -1], [1, 0]]):

    dX = (-a*Y - 0.5*sigma**2*X) dt - sigma*Y dW
    dY = ( a*X - 0.5*sigma**2*Y) dt + sigma*X dW

Diffusion g(Z) = sigma*A*Z = sigma*(-Y, X); Jacobian dg/dZ = sigma*A; (dg/dZ) g = sigma^2*A@A@Z =
-sigma^2*Z.

Parameters: a = 1.0, sigma = 1.0, X_0 = 1.0, Y_0 = 0.0, T = 1.0.

Exact moments at T = 1 (from problem_spec.json `analytic_moments.values_at_T`):
mean_X = 0.32771, mean_Y = 0.510378, variance_X = 0.364447, variance_Y = 0.267674.

## Numerical Scheme

- **Method**: Ito Milstein (single noise channel, commutative, no Levy area) plus norm projection
- **dt**: 0.04 (contract value; `Nt = dW.shape[1] = 25`, `dt = T / Nt`)
- **num_paths**: 50000 for the evaluator's moment checks; graded contract call is
  `solve_sde(num_paths=2000, dt=0.04, T=1, seed=42)` with `dW` supplied
- **seed**: 42
- **T**: 1.0
- **Milstein correction** (from problem_spec.json): `0.5*(dg/dX)g*(dW**2 - dt) = -0.5*sigma**2*X_n*(dW**2 - dt)` per component
- **Expected strong order**: 1.0 (spec's `expected_strong_order_milstein`; `scheme_family: milstein` selects it)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`analytic_moments`, validated against
  `verification.moment_ode`); the harness additionally grades path by path against the exact
  solution on the supplied increments

### The step

Per step n, with w = dW[:, n] (already scaled by sqrt(dt)) and (x, y) = Z_n:

    xt = x + (-a*y - 0.5*sigma**2*x)*dt - sigma*y*w - 0.5*sigma**2*x*(w**2 - dt)
    yt = y + ( a*x - 0.5*sigma**2*y)*dt + sigma*x*w - 0.5*sigma**2*y*(w**2 - dt)
    Z_{n+1} = (xt, yt) / |(xt, yt)|          # projection onto |Z| = |Z_0| = 1

All right-hand-side terms use Z_n, never the partially updated state.

### Role in the pool, and the expected outcome

This plan is the **calculus cross-check**: it reaches the Stratonovich solution through the Ito
conversion and the Milstein correction, a route that shares no code path with a direct Stratonovich
Runge-Kutta step, so agreement on the moments rules out a Stratonovich/Ito mix-up common to the
others. It is a cross-check, not the candidate to ship.

Measured in a scratch probe (max-over-components relative strong error, 50000 paths):

| dt | 0.04 | 0.02 | 0.01 |
|---|---|---|---|
| Milstein + projection | 3.4e-02 | 1.7e-02 | 8.6e-03 |
| Milstein, no projection | 6.5e-02 | 3.2e-02 | 1.6e-02 |

Observed strong order ~0.98, as designed, but at the contract step it is about 3.4x **outside** the
1% pathwise gate. Expect the order check to pass and the graded strong error to fail; the dt is
fixed by the contract, so refining dt is not an available remedy.

## Implementation Notes

- **Ito drift must include the -0.5*sigma^2*Z correction.** The problem states Stratonovich
  coefficients; an Ito scheme without the correction integrates a different SDE (|Z| grows, the
  mean decays at the wrong rate) and Dynkin will fail it.
- **Milstein correction sign**: it is -0.5*sigma^2*Z*(w^2 - dt) (since A@A = -I). A sign error drops
  the measured strong order to ~0.5.
- **Amplitude conservation (gated, |(|Z_T| - 1)| <= 1e-8 on every path).** Milstein alone violates
  it badly (|Z| drift ~0.2 on the probe). The projection after every step is required; normalise to
  |Z_0| computed from the initial condition. Projection keeps the order at ~1 (measured 0.96-0.98).
- **Use the supplied dW exactly**: `Nt = dW.shape[1]`, `dt = T / Nt`. No own randomness when dW is
  given. Fallback when dW is None: `Nt = max(1, round(T/dt))`, `dt = T/Nt`,
  `rng = np.random.default_rng(seed)`, `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
- **Return** `terminal_paths` of shape (num_paths, 2) in column order (X, Y); `empirical_mean` and
  `empirical_variance` (ddof=1) as lists of two floats.
- **observables hook** (Dynkin check, §20): accept `observables: dict | None`, accumulate the
  trapezoid path integral of each phi(Z) on the projected states and return them under
  `path_integrals`. Spec test functions: `X[:, 0]`, `X[:, 0]*X[:, 1]`, `np.tanh(X[:, 1])`.
- numpy and the standard library only; no work at module load.
- Every increment is consumed; nothing goes in `exact_sampling_components`.
- No barrier or absorbing boundary is declared; nothing is priced, so variance reduction does not
  apply.

## Results

Run: `uv run python .../3-ito-milstein-projected/solver.py` (Ito Milstein + norm projection,
dt = 0.04, Nt = 25, seed 42, 50000 paths with self-drawn dW).

| Quantity | Empirical | Exact (T = 1) |
|---|---|---|
| mean_X | 0.332062 | 0.32771 |
| mean_Y | 0.498236 | 0.510378 |
| variance_X | 0.364752 | 0.364447 |
| variance_Y | 0.276756 | 0.267674 |

Moment errors: variance_X 0.08%, variance_Y 3.4% (inside the 10% gate); means within MC noise of the 5% gate
(mean_X 1.3%, mean_Y 2.4%; se about 0.003 at 50000 paths).

Amplitude: max over paths of | |Z_T| - 1 | = 3.3e-16 (gate 1e-8).

Hooks confirmed: explicit `dW` of shape (2000, 25) gives dt = 0.04 and uses those increments; a one-entry
`observables` dict returns `path_integrals['x']` of shape (num_paths,).

Diagnostic only (the exact rotation angle a*T + sigma*W_T on the supplied dW, not in solver.py): relative
strong error at the graded call (2000 paths, dt = 0.04) is 3.04e-2 (X) and 3.33e-2 (Y), about 3x outside the
1% pathwise gate, as the plan predicted. dt is fixed by the contract, so this plan is the calculus
cross-check, not the candidate to ship.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 0.0339
error_is_estimate: false
observed_order: 0.9389
observed_order_se: 0.0115
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0302
strong_rel_err_se: 2.180e-04
strong_rel_err_tol: 0.0100
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
reference_outcome: validated
mean_rel_err: 0.0238
variance_rel_err: 0.0339
moment_bias_binding: mean
moment_bias_frac_tol: 0.6046
moment_bias_actionable: true
order_check: true
mc_se_rel: 6.759e-03
resolved: true
dynkin_z: 1.4547
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: cfef72d72f36e81f2293cbb4b542828da81048961b859c3aba23866ffcae91e8
solve_time_s: 0.1460
wall_time_s: 6.2200
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Uncertified. Bound by `strong_gate_not_measured`: the spec declares a pathwise strong-error gate (`strong_rel_err_max` 0.01) and the kernel's upper bound on it (0.0397) sits above that line, so the gate is recorded as undecided rather than failed. Read the first feedback item before treating the 9 as a near-pass.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's operator; `surrogate_ok` unavailable, not needed on Path A)
- mean_rel_err:            0.0238 (component 1) +/- 2.0 x 0.0024 (se 0.00235 absolute, mean 0.4982 vs 0.5104); component 0 is 0.0133 +/- 2.0 x 0.0027. Gate 0.05, family-wise multiplier 2.53.
- variance_rel_err:        0.0339 (component 1) +/- 2.0 x 0.0019 (se 0.00187 absolute, variance 0.2768 vs 0.2677); component 0 is 0.00084 +/- 2.0 x 0.0018. Gate 0.10.
- mc_se_rel:               6.76e-03   resolved: true (CI width 1.0% and 1.4% against a 5% bar, at 50000 paths)
- functional_rel_error:    not applicable, the spec declares no gated functional (`functionals_ok` unavailable)
- observed_order:          0.939 +/- 0.0115 strong (component 1; component 0 reads 0.941), expected 1.0, one-sided band below the declared floor. This is 5 se under the floor but inside the 0.4 band, so `orders_ok` is true; the ladder at dt = 0.04 is slightly pre-asymptotic, with the median order at 0.85-0.90.
- weak_order:              0.918 (component 1; x 0.92, x2 0.78, tanh 0.92) and 1.21 on component 0; none out of band
- dynkin:                  ok, z = 1.45 against bar 2.43, 1 seed. Not replicated, because |z - bar| = 0.97 is outside the 0.7 margin, so this plan was not marginal and one seed settled it. Residual extrapolation orders 0.54 / 0.86 / 0.96, all measured.
- terminal_law:            not declared in the spec (wrapped-normal on the circle, none of the implemented laws)
- shape:                   component 0: skewness -0.696 +/- 0.0074, excess kurtosis -0.741 +/- 0.014. Component 1: skewness -1.120 +/- 0.0087, excess kurtosis 0.284 +/- 0.026. (The kernel's summary line pairs component 0's kurtosis with component 1's standard error; the per-component values here are from `moments`.)
- constraints:             finite ok; support ok; amplitude_conservation ok at drift 0.0 against the 1e-8 gate (worst headroom 6.0 decades). The solver reports 3.3e-16.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                strong_gate_not_measured, see above

Strong-error detail, which the headline row does not show. `strong_rel_err` is 0.0302 +/- 0.00022 against the 0.01 gate, bracket [0.0297, 0.0308] from the self-convergence estimate at dt0 = 0.04. The kernel's reverse-triangle upper bound is 0.0397. The lower end of that bracket is about 3x above the gate. The plan's own diagnostic against the exact rotation on the graded 2000 x 25 increments agrees: 3.04e-2 (X) and 3.33e-2 (Y). The kernel leaves the gate "undecided" only because its statistic is one-sided and the bound is above the line. Everything else points to a true failure of the pathwise gate, by about 3x, as the plan's own SOLUTION.md predicted.

Moment bias, report-only. At dt = 0.04 the dt bias in the mean is 3.02% (0.60 of the 5% tolerance, `shift_in_se` 105) and in the variance 4.41% (0.44 of the 10% tolerance). The moments pass, but a large share of each tolerance is discretization bias rather than sampling noise. More paths will not move that.

### Feedback for solver
- **The pathwise gate is the problem, not the moments.** Strong error is 3.0% against a 1.0% gate, with the lower bracket at 2.97%. The plan already says it is the calculus cross-check and expected to miss, and the measurement agrees. If this plan is meant to stay in the pool as a cross-check there is nothing to fix. If it is meant to be a candidate, `dt` is fixed by the contract (0.04, `Nt = 25`), so only a different scheme can close a 3x gap.
- **The projection does not touch the error that matters.** `Z = Z * r0/|Z|` removes the radial drift, which is why amplitude passes at 3.3e-16 and why the plan's own probe shows it halving the Milstein error (6.5e-2 to 3.4e-2). What is left is an angular (phase) error. The exact pathwise solution is a rotation by `a*T + sigma*W_T`, so the Itô-Milstein step is mis-rotating by an amount that a radial rescale cannot see. A scheme that rotates by a function of the step angle (a Cayley or midpoint update on the Stratonovich form) puts the error in the angle's third-order terms instead, and conserves `|Z|` by construction rather than by a post-hoc rescale. That belongs to the sibling plans; here it only explains why projecting a Milstein step cannot reach the gate.
- **Milstein itself is correct as written.** The Itô drift carries `-0.5*sigma**2*Z`, the correction is `-0.5*sigma**2*Z*(w**2 - dt)` with the right sign, every right-hand side uses `Z_prev`, and `dW` is consumed with `Nt = dW.shape[1]`. The strong order reads 0.94 against a claimed 1.0, so there is no ignores-`dW` or sign defect. `reported_moments_agree` holds to 8.6e-15, so `ddof=1` is right.
- **`observables` hook is correct**, and Dynkin passes with z = 1.45 against a 2.43 bar, on a seed that was not marginal. This establishes that the paths satisfy the generator built from the spec's own drift and diffusion. It would not catch a drift mis-transcribed from `problem.md`, since the generator is built from the same spec.
- **Declaration is correct.** `exact_sampling_components` is empty and rightly so, since every increment is consumed. No change needed.
- No action on `resolved` or on paths: the estimates are MC-resolved at 50000 paths, so nothing here is an inconclusive result.

</review>
