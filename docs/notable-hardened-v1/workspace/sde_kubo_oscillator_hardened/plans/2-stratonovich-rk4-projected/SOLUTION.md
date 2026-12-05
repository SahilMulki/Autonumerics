---
id: 2
plan_slug: stratonovich-rk4-projected
scheme: stratonovich-rk4-with-norm-projection
scheme_family: other
strategy: Explicit classical four-stage Runge-Kutta step on the Stratonovich vector field with frozen increment theta_n = a*dt + sigma*dW_n (valid because drift and diffusion fields commute), followed by projection onto the circle |Z| = 1; strong order 2, explicit, amplitude conserved by projection.
---

## SDE Reference

Stratonovich system, one Brownian channel, state (X, Y) = (X1, X2):

    dX = -a*Y dt - sigma*Y o dW
    dY =  a*X dt + sigma*X o dW,        (X, Y)(0) = (1, 0)

Compactly: dZ = A Z (a dt + sigma o dW), with Z = (X, Y)^T and A = [[0, -1], [1, 0]].

Equivalent Ito form (for reference only; this plan works on the Stratonovich form):
dX = (-a*Y - 0.5*sigma**2*X) dt - sigma*Y dW,  dY = (a*X - 0.5*sigma**2*Y) dt + sigma*X dW.

Parameters: a = 1.0, sigma = 1.0, X_0 = 1.0, Y_0 = 0.0, T = 1.0.

Exact moments at T = 1 (from problem_spec.json `analytic_moments.values_at_T`):
mean_X = 0.32771, mean_Y = 0.510378, variance_X = 0.364447, variance_Y = 0.267674.

## Numerical Scheme

- **Method**: explicit stochastic Runge-Kutta of classical RK4 type on the Stratonovich form, with a
  norm projection after every step
- **dt**: 0.04 (contract value; `Nt = dW.shape[1] = 25`, `dt = T / Nt`)
- **num_paths**: 50000 for the evaluator's moment checks; graded contract call is
  `solve_sde(num_paths=2000, dt=0.04, T=1, seed=42)` with `dW` supplied
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: not applicable (Stratonovich Runge-Kutta; one noise channel, no Levy area)
- **Expected strong order**: 2.0 (design rate). `other` maps to the spec's 0.5 floor and the gate
  is one-sided, so a measured ~2.0 clears it and is only flagged `strong_order_above_band`
- **Expected weak order**: 2.0 design (spec's declared `expected_weak_order` is 1.0)
- **Reference for scoring**: analytic moments (`analytic_moments`, validated against
  `verification.moment_ode`); the harness additionally grades path by path against the exact
  solution on the supplied increments

### The step

Per step n, with w = dW[:, n] (already scaled by sqrt(dt)):

    theta = a*dt + sigma*w                      # shape (num_paths,)
    F(Z)  = theta[:, None] * (-Z[:,1], Z[:,0])   # theta * A Z

    K1 = F(Z_n)
    K2 = F(Z_n + K1/2)
    K3 = F(Z_n + K2/2)
    K4 = F(Z_n + K3)
    Ztilde = Z_n + (K1 + 2*K2 + 2*K3 + K4) / 6
    Z_{n+1} = Ztilde / |Ztilde|                  # row-wise Euclidean norm, times |Z_0| = 1

Why a frozen increment is legitimate here: the drift field a*A Z and the diffusion field sigma*A Z
are both multiples of the same linear field, so they commute, and the Stratonovich step over one
interval is exactly the time-1 flow of dZ/ds = theta * A Z. Classical RK4 on that ODE reproduces
exp(theta*A) to O(theta^5). (This shortcut is specific to commuting fields; it is not a general
Stratonovich RK4.)

**Do not use np.cos / np.sin of theta**: that is the exact flow, carries no discretization error,
and the harness excludes such a run.

### Expected accuracy

Measured in a scratch probe at 50000 paths, max-over-components relative strong error:

| dt | 0.04 | 0.02 | 0.01 |
|---|---|---|---|
| this scheme | 4.5e-04 | 1.2e-04 | 3.0e-05 |

Observed orders 1.93 and 1.97; about 22x inside the 1% gate at the contract step. An order-1
scheme (implicit midpoint, Ito Milstein) misses the gate at dt = 0.04 on the same probe, so the
fourth-order truncation of exp(theta*A) is what buys the margin.

## Implementation Notes

- **Stratonovich coefficients.** Integrate the Stratonovich field directly; do NOT add the Ito
  correction -0.5*sigma^2*Z. Adding it would make the mean decay as exp(-sigma^2 t).
- **Amplitude conservation (gated, |(|Z_T| - 1)| <= 1e-8 on every path).** Explicit RK4 does not
  conserve |Z| on its own: its per-step norm error is O(theta^6) and accumulates to well above 1e-8
  over the dt/4 ladder level. The projection is therefore required, not cosmetic. Normalise to
  |Z_0| (= 1), computed once from the initial condition, rather than hard-coding 1.0. The projection
  does not lower the order (the radial error it removes is higher order than the angular error).
- **Use the supplied dW exactly**: `Nt = dW.shape[1]`, `dt = T / Nt`. No own randomness when dW is
  given. Fallback when dW is None: `Nt = max(1, round(T/dt))`, `dt = T/Nt`,
  `rng = np.random.default_rng(seed)`, `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
- **Return** `terminal_paths` of shape (num_paths, 2) in column order (X, Y); `empirical_mean` and
  `empirical_variance` (ddof=1) as lists of two floats.
- **observables hook** (Dynkin check, §20): accept `observables: dict | None`, accumulate the
  trapezoid path integral of each phi(Z) on the projected states and return them under
  `path_integrals`. Spec test functions: `X[:, 0]`, `X[:, 0]*X[:, 1]`, `np.tanh(X[:, 1])`, on the
  (num_paths, 2) state array.
- numpy and the standard library only; no work at module load.
- **Order study**: every increment is consumed, so the CRN ladder measures the order directly and
  nothing goes in `exact_sampling_components`. Expect ~2.0. A reading near 1.0 means a stage uses
  the wrong argument (e.g. K2 = F(Z_n + K1) collapses toward Heun); near 0.5 means the Ito
  correction was added or theta omits a*dt.
- No barrier or absorbing boundary is declared; nothing is priced, so variance reduction does not
  apply to a path-by-path grade.

## Results

Run of `solver.py` (`solve_sde(50000, 0.04, 1.0, seed=42)`, own draw of dW, Nt = 25):

| | X | Y | exact X | exact Y |
|---|---|---|---|---|
| empirical_mean | 0.327409 | 0.513688 | 0.32771 | 0.510378 |
| empirical_variance (ddof=1) | 0.363899 | 0.265041 | 0.364447 | 0.267674 |

- Amplitude: max over paths of ||Z_T| - 1| = 3.3e-16 (gate 1e-8).
- Graded contract call (2000 paths, dt = 0.04, supplied dW of shape (2000, 25)), checked against
  the exact pathwise solution in scratch only (not used by the solver): relative strong error
  5.0e-4 (X), 4.1e-4 (Y), against the 1% gate.
- Hooks: `dW` supplied is used exactly (dt = T / dW.shape[1]); `observables` returns
  `path_integrals` of shape (num_paths,).

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 9.835e-03
error_is_estimate: false
observed_order: 1.8288
observed_order_se: 0.0154
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 3.480e-04
strong_rel_err_se: 3.613e-06
strong_rel_err_tol: 0.0100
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
mean_rel_err: 6.486e-03
variance_rel_err: 9.835e-03
moment_bias_binding: mean
moment_bias_frac_tol: 1.596e-03
moment_bias_actionable: false
order_check: true
mc_se_rel: 6.950e-03
resolved: true
dynkin_z: 1.5158
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 34f77ab742f0a60960ee3c377981b62e5cc4dc8fd127a7632df3f74df344a7ec
solve_time_s: 0.1540
wall_time_s: 6.2700
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, reference_outcome validated; `surrogate_ok` is "unavailable" because Path A uses the closed form and never needs a surrogate, as expected)
- mean_rel_err:            worst component (Y) 6.49e-03 against tol 5e-02; per-component 9.18e-04 (X, se 2.70e-03 absolute) and 6.49e-03 (Y, se 2.30e-03 absolute, so +/- 2 x se = +/- 4.6e-03 absolute, about 9.0e-03 relative). Inside tolerance with the interval included.
- variance_rel_err:        worst component (Y) 9.84e-03 against tol 1e-01; per-component 1.50e-03 (X, se 1.81e-03 absolute) and 9.84e-03 (Y, se 1.84e-03 absolute, so +/- 2 x se = +/- 3.7e-03 absolute, about 1.4e-02 relative). Roughly 10x inside tolerance, and the miss from the exact value is about 1.4 s.e., which is sampling noise.
- mc_se_rel:               6.95e-03   resolved: true (CI half-width 1.0e-02 and 1.4e-02 relative on the two components, against a 5e-02 bar)
- functional_rel_error:    not applicable. The spec declares no gated functional, so `functionals_ok` is unavailable and the moments are the accuracy claim.
- observed_order:          1.829 +/- 0.015 on component Y (1.846 on X; medians 1.64 and 1.67), expected strong order 0.5 floor; order_band one-sided below the declared floor. Strong order is above the band and is flagged (`strong_order_above_band`), not failed.
- strong error (path-by-path gate): `strong_rel_err` 3.48e-04 +/- 3.6e-06 (component X), reverse-triangle bound 4.98e-04 at the fitted order, against `strong_rel_err_max` 1.0e-02. About 20x inside the 1% bar at the contract step dt = 0.04. The plan's own scratch figure (4.5e-04) and the kernel's figure agree to within the bracket.
- weak_order:              2.14 on Y and 1.91 on X, against expected 1.0; flagged `weak_order_out_of_band`, never scored on. The x2 test function was at the noise floor and discarded. It is a diagnostic only.
- dynkin:                  ok. z = -1.52, 0.56, 1.42 on the three test functions against the family-wise bar 2.43 (K = 3). Not replicated: |z - bar| = 0.91 was outside the 0.7 margin, so a single seed settled it and the verdict is not seed-sensitive. Rate measured at 2.12 on `tanh(Y)`; on `X` and `X*Y` the finer difference was inside its own noise and the check fell back to p = 1 (`assumed_1`), recorded. The residuals themselves are tiny and flat (-4.0e-03, 1.8e-03, 4.4e-03), so the fallback is not hiding anything.
- terminal_law:            not declared (spec `terminal_law` is null: the law is a wrapped normal on the circle, not one of the implemented laws).
- shape:                   skewness -0.682 +/- 0.007 (X), -1.159 +/- 0.009 (Y); excess kurtosis -0.757 +/- 0.014 (X), +0.415 +/- 0.027 (Y). Reported for the reader; nothing in the spec gates them.
- constraints:             finite pass; support pass; amplitude_conservation pass (gated, max ||Z_T| - 1| = 0.0 at the kernel's print precision, which the plan measured at 3.3e-16, against the 1e-8 bar; headroom 6.0 decades, which is the cap). invariants_ok true.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments, the estimates are MC-resolved, `dynkin_ok` is True, `orders_ok` is True and every constraint holds. Tier A, quality 0.72, headroom 0.86 decades.

Other checks, all clean: `reported_moments_agree` true (worst relative difference 6.7e-15, so `ddof=1` is correct), `richardson_stable` true, `provenance_as_expected` true, no `gate_violation`, no ledger warnings.

What I confirmed in the source before transcribing: `solver.py` is the scheme `SOLUTION.md` describes. It is a classical four-stage RK4 on the frozen-increment field theta*A*Z, followed by a row-wise renormalisation to the radius computed once from the initial condition. It does not call `np.cos` or `np.sin` of theta, so it is not the exact flow and carries real discretization error (the ladder measures a strong order near 1.8-1.9, not a roundoff-floor abstention). It consumes `dW` exactly with `Nt = dW.shape[1]` and `dt = T / Nt`, draws no noise of its own when `dW` is supplied, and uses the Stratonovich coefficients with no Ito correction. The projection is a normalisation of the state, not an `np.maximum` clip of a constrained quantity, and the spec makes it the mechanism for the gated amplitude constraint, so it is not the `state_clip` pattern. No cap is warranted.

Caveats that do not change the score:
- Dynkin builds its generator from the spec's own drift and diffusion, so it would not catch a drift mis-transcribed from `problem.md`. The spec's closed form was checked against its own moment ODE and cross-checked, and the ledger maps R1, R2 and R7 to the generator, so that gap is closed upstream here.
- The frozen-increment RK4 is valid only because the drift and diffusion fields are multiples of one linear field and commute. The plan says so itself. It is a property of this problem, not a general Stratonovich RK4, and should not be reused on a non-commuting system.
- Declared `scheme_family: other` maps to the spec's 0.5 floor, so the kernel's `design_order` reads 0.5 rather than the 2.0 stated in prose. This only affects how the observed order is labelled; the order band is one-sided, so the overshoot costs nothing.

### Feedback for solver
- None
</review>
