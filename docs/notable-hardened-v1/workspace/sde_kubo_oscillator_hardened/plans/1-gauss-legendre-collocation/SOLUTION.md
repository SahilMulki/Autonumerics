---
id: 1
plan_slug: gauss-legendre-collocation
scheme: gauss-legendre-2-stage-stratonovich-collocation
scheme_family: implicit
strategy: Two-stage Gauss-Legendre (implicit, order-4 collocation) Stratonovich Runge-Kutta step driven by the per-step increment theta_n = a*dt + sigma*dW_n; it preserves |X| to rounding because the method keeps quadratic invariants, and its strong order is 2.
---

## SDE Reference

Stratonovich system, one Brownian channel, state (X, Y) = (X1, X2):

    dX = -a*Y dt - sigma*Y o dW
    dY =  a*X dt + sigma*X o dW,        (X, Y)(0) = (1, 0)

Compactly: dZ = A Z (a dt + sigma o dW), with Z = (X, Y)^T and A = [[0, -1], [1, 0]] (A^2 = -I, A skew).

Equivalent Ito form (for reference only; this plan works on the Stratonovich form):
dX = (-a*Y - 0.5*sigma**2*X) dt - sigma*Y dW,  dY = (a*X - 0.5*sigma**2*Y) dt + sigma*X dW.

Parameters: a = 1.0, sigma = 1.0, X_0 = 1.0, Y_0 = 0.0, T = 1.0.

Exact moments at T = 1 (from problem_spec.json `analytic_moments.values_at_T`):
mean_X = 0.32771, mean_Y = 0.510378, variance_X = 0.364447, variance_Y = 0.267674.

## Numerical Scheme

- **Method**: two-stage Gauss-Legendre collocation (implicit Runge-Kutta, Butcher nodes c = 1/2 -+ sqrt(3)/6) applied to the Stratonovich equation with a frozen per-step increment.
- **dt**: 0.04 (contract value; `Nt = dW.shape[1] = 25`, `dt = T / Nt`)
- **num_paths**: 50000 for the evaluator's moment checks (`evaluation_thresholds.num_paths`); the graded contract call is `solve_sde(num_paths=2000, dt=0.04, T=1, seed=42)` with `dW` supplied
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: not applicable (this is a Stratonovich Runge-Kutta scheme; with one noise channel there is no Levy area)
- **Expected strong order**: 2.0 (design rate; see below). The spec declares floors of 0.5 (EM) and 1.0 (Milstein); `implicit` maps to the 0.5 floor, and the kernel's strong gate is one-sided, so a measured ~2.0 clears it and is only flagged `strong_order_above_band`
- **Expected weak order**: 2.0 design (spec's declared `expected_weak_order` is 1.0)
- **Reference for scoring**: analytic moments (`analytic_moments`, validated against `verification.moment_ode`); the harness additionally grades path by path against the exact solution on the supplied increments

### The step

Per step n, with w = dW[:, n] (already scaled by sqrt(dt)):

    theta = a*dt + sigma*w                    # shape (num_paths,)

Because the drift and diffusion vector fields are both multiples of the same linear field A Z, they
commute, so the Stratonovich step over [t_n, t_{n+1}] is exactly the flow of the ODE
dZ/ds = theta * A Z for s in [0, 1]. Apply the 2-stage Gauss-Legendre method with unit step to that
ODE. Stages K1, K2 solve

    K1 = theta*A (Z_n + a11*K1 + a12*K2)
    K2 = theta*A (Z_n + a21*K1 + a22*K2)
    Z_{n+1} = Z_n + 0.5*(K1 + K2)

with a11 = a22 = 1/4, a12 = 1/4 - sqrt(3)/6, a21 = 1/4 + sqrt(3)/6. The system is linear, so solve
it directly (a 4x4 per path, or in closed form). For this linear system the update collapses to the
diagonal (2,2) Pade approximant of exp(theta*A):

    Z_{n+1} = (I - theta*A/2 + theta^2*A^2/12)^{-1} (I + theta*A/2 + theta^2*A^2/12) Z_n

and since A^2 = -I, with p = 1 - theta^2/12 and q = theta/2 this is a rotation with

    c = (p^2 - q^2) / (p^2 + q^2),   s = 2*p*q / (p^2 + q^2)
    X_{n+1} = c*X_n - s*Y_n,   Y_{n+1} = s*X_n + c*Y_n

Either form is acceptable; the rational form is cheaper and vectorises. **Do not use np.cos / np.sin
of theta**: that is the exact flow, it carries no discretization error, and the harness excludes
such a run (it re-solves at dt, dt/2, dt/4 and detects terminal states identical to rounding).

### Why order 2, and why it is needed here

Per-step angle error is theta - 2*atan-type Pade phase = O(theta^5); with theta ~ sigma*sqrt(dt) the
fluctuating part sums to O(dt^2) in RMS and the mean part (E theta^5 ~ dt^3 per step) to O(dt^2).
Measured in a scratch probe at 2000 and 50000 paths, max-over-components relative strong error:

| dt | 0.04 | 0.02 | 0.01 |
|---|---|---|---|
| this scheme | 8.1e-05 | 2.0e-05 | 4.9e-06 |

That is about 120x inside the 1% gate at the contract step. For comparison the same probe put the
order-1 Cayley / implicit-midpoint rotation at 1.8e-02 at dt = 0.04 -- it misses the gate -- so the
order-2 rate is what this problem requires, not a luxury.

## Implementation Notes

- **Stratonovich coefficients.** This scheme integrates the Stratonovich form directly; do NOT add
  the Ito correction -0.5*sigma^2*Z to the drift. Adding it would double-count and the mean would
  decay as exp(-sigma^2 t) instead of exp(-sigma^2 t / 2).
- **Amplitude conservation (gated, |(|Z_T| - 1)| <= 1e-8 on every path).** Gauss-Legendre
  collocation preserves quadratic invariants exactly, and the update matrix is orthogonal, so |Z|
  drifts only by rounding (measured ~2e-15 at 100 steps). No projection is needed; do not add one,
  as it would hide a broken stage solve.
- **Use the supplied dW exactly**: `Nt = dW.shape[1]`, `dt = T / Nt`. Draw no randomness when dW is
  given. Fallback when dW is None: `Nt = max(1, round(T/dt))`, `dt = T/Nt`,
  `rng = np.random.default_rng(seed)`, `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
- **Return** `terminal_paths` of shape (num_paths, 2) in column order (X, Y); `empirical_mean` and
  `empirical_variance` (ddof=1) as lists of two floats.
- **observables hook** (Dynkin check, §20): accept `observables: dict | None`, accumulate the
  trapezoid path integral of each phi(Z) over the steps and return them under `path_integrals`.
  The spec's test functions are `X[:, 0]`, `X[:, 0]*X[:, 1]`, `np.tanh(X[:, 1])`, evaluated on the
  (num_paths, 2) state array.
- numpy and the standard library only; no work at module load.
- **Order study**: this plan consumes every supplied increment, so the CRN ladder measures it
  directly; there is nothing to declare in `exact_sampling_components`. Expect ~2.0 with clean
  factor-of-four difference ratios. A reading near 1.0 means the stage coefficients are wrong (the
  scheme has degraded to midpoint); a reading near 0.5 means the Ito correction was added or the
  increment is used as theta = sigma*dW without the a*dt term.
- No barrier or absorbing boundary is declared; no payoff functional is graded, so no variance
  reduction applies (the problem is graded path by path, which a variance-reduction wrapper cannot
  change).

## Results

Run: `solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)` (Nt = 25, own noise, Pade(2,2) / Gauss-Legendre-2 rotation step).

| quantity | empirical | exact | rel. err |
|---|---|---|---|
| mean X | 0.327286 | 0.32771 | 1.3e-03 |
| mean Y | 0.513654 | 0.510378 | 6.4e-03 |
| variance X | 0.363983 | 0.364447 | 1.3e-03 |
| variance Y | 0.265072 | 0.267674 | 9.7e-03 |

- Amplitude conservation: max over paths of | |Z_T| - 1 | = 1.9e-15 (gate 1e-8).
- Strong error against the exact rotation on shared increments (2000 paths, CRN ladder, max-component
  relative error, X / Y): Nt=25 8.6e-05 / 6.7e-05; Nt=50 2.1e-05 / 1.8e-05; Nt=100 5.2e-06 / 4.5e-06.
  Factor ~4 per halving (observed strong order ~2.0), about 115x inside the 1% gate at dt = 0.04.
- `dW` hook (graded call shape (2000, 25)) and `observables` hook (path_integrals["x"].shape = (1000,)) both confirmed.
- The exact flow (cos/sin of theta) is not used anywhere in `solver.py`; the closed form appears only in the
  `__main__` self-check.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 9.720e-03
error_is_estimate: false
observed_order: 1.9023
observed_order_se: 0.0161
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 6.325e-05
strong_rel_err_se: 6.978e-07
strong_rel_err_tol: 0.0100
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: implicit
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
reference_outcome: validated
mean_rel_err: 6.419e-03
variance_rel_err: 9.720e-03
moment_bias_binding: mean
moment_bias_frac_tol: 2.924e-04
moment_bias_actionable: false
order_check: true
mc_se_rel: 6.950e-03
resolved: true
dynkin_z: 1.5083
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 7cbe7f86880eab5c4091c732d574efa045d6984f9bb7a5ef9ba4147d13393bbe
solve_time_s: 0.1290
wall_time_s: 5.6900
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, reference_outcome `validated` against the spec's own moment ODE; certified, bound by the rubric, Tier A)
- mean_rel_err:            worst component (Y) 6.42e-03 against tol 5.0e-02; X is 1.29e-03. Standard errors 2.70e-03 (X) and 2.30e-03 (Y) absolute, compared at ci_mult 2.0 with a family-wise multiplier of 2.53 over the 4 tests. Both inside tolerance with the interval included.
- variance_rel_err:        worst component (Y) 9.72e-03 against tol 1.0e-01; X is 1.27e-03. Standard errors 1.81e-03 (X) and 1.84e-03 (Y) absolute, so about 2 x 6.9e-03 relative on the worst component. About 10x inside the tolerance.
- mc_se_rel:               6.95e-03   resolved: true. The widest interval (ci_width_rel 1.38e-02 on Y) is below its 5.0e-02 bar, so every comparison above can decide.
- functional_rel_error:    not applicable. The spec declares no gated functional (`functionals_ok: unavailable`), so the moments and the pathwise strong error are the accuracy claim.
- strong error (graded):   6.32e-05 +/- 7.0e-07 on component X at dt = 0.04, against `strong_rel_err_max` 1.0e-02. The one-sided bound that gates it is 9.37e-05 (order used 2.00). That is roughly 107x inside the gate on the bound and 158x on the point estimate. This is what `problem.md` grades path by path, and it is cleared by two decades.
- observed_order:          1.902 +/- 0.016 (worst component Y; X reads 1.922 +/- 0.016). Expected 0.5 from the spec's declared floor, one-sided band, so the overshoot is flagged as `strong_order_above_band` and costs nothing. The plan's own design rate is 2.0, which the measurement confirms. The metrics line `design_order: 0.5` is the family default for `implicit`, not the plan's stated 2.0.
- weak_order:              2.22 (Y) and 1.99 (X), out of the declared band of 1.0. Reported, never scored on: an order above the theoretical one is not a bonus. The `x2` observable sat at the noise floor and was dropped by the kernel's own filter.
- dynkin:                  ok. Worst z = 1.51 against the family-wise bar 2.43 (per function: X -1.51, XY +0.54, tanh(Y) +1.42). Single seed, `dynkin_replicated: false`, and the plan was not marginal: |z - bar| = 0.92 is outside the 0.7 margin, so one seed settled it. The extrapolation order was measured at 2.18 / 2.17 for two functions; for X it was `assumed_1` because the finer residual difference sat inside its own noise, which is why that z is the loosest of the three. What this does not establish: the generator is built from the spec's own Ito drift and diffusion, so a drift mis-transcribed from `problem.md` would fool it. Here the spec's Stratonovich-to-Ito correction was cross-checked against the moment ODE, and the solver works on the Stratonovich form directly with no Ito correction added, so that gap is closed.
- terminal_law:            not declared (the wrapped-normal law is not an implemented law). The kernel records skewness -0.68 +/- 0.007 (X), -1.16 +/- 0.009 (Y) and excess kurtosis -0.76 +/- 0.014 (X), +0.42 +/- 0.027 (Y). These are context only.
- shape:                   skewness X -0.682 +/- 0.007, Y -1.159 +/- 0.009; excess kurtosis X -0.758 +/- 0.014, Y +0.415 +/- 0.027
- constraints:             finite pass (drift 0); support pass (drift 0, non-gate); amplitude_conservation pass, gated, bar 1e-8, drift 0.0 at the kernel's resolution, headroom 6.0 decades. The solver's own check reads max ||Z_T| - 1| = 1.9e-15. No gate violation.
- reported moments:        the solver's own `empirical_mean` / `empirical_variance` agree with the kernel's recomputation to 6.1e-15 relative, so `ddof=1` is correct.
- richardson / bias:       stable. The graded step's dt bias is 1.5e-05 of the mean and 2.6e-05 of the variance, i.e. 2.9e-04 and 2.6e-04 of the tolerances, so the bias is not actionable.
- cross-plan agreement:    unavailable (no sibling plan in the pool). Not scored on.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments and the estimates are MC-resolved. Nothing capped it, and no `agent_cap` was applied.

Source read against the claim: `solver.py` implements the Pade(2,2) rotation exactly as `SOLUTION.md` describes. The step consumes `dW[:, n]` for every step with `Nt = dW.shape[1]`, draws no randomness when `dW` is supplied, and uses `theta = a*dt + sigma*dW_n` on the Stratonovich form with no Ito correction. `np.cos` / `np.sin` appear only in the `__main__` self-check, never in the step, so the run carries real discretization error (the ladder measures order 1.9, not a roundoff-floor abstention) and the harness's exclusion rule does not apply. No state clip and no smuggled closed form, so there is no basis for a downward cap.

### Feedback for solver
None. The score is 10 and certified.

Two notes that are observations, not defects. The strong error sits about 100x inside its 1% gate, so the plan has ample headroom at the contract step; the plan's own probe says an order-1 rotation misses that gate there, so the order-2 choice is doing real work. The `dynkin_ok` z for the first test function used an assumed first-order extrapolation because its finer residual difference was within noise; that reflects the estimator, not the solver.

</review>
