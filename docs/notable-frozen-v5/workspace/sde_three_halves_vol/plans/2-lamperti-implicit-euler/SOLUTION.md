---
id: 2
plan_slug: lamperti-implicit-euler
scheme: drift-implicit trapezoidal (Crank-Nicolson) on the Lamperti coordinate Z = V^(-1/2)
scheme_family: implicit
strategy: Transform to Z = 1/sqrt(V), where the noise is additive and the drift is monotone, and step it with drift-implicit Euler solved in closed form as the positive root of a quadratic, so every path stays strictly positive with no clipping.
---

## SDE Reference

Ito SDE for the instantaneous variance V > 0 (the 3/2 model):

    dV = kappa * V * (theta - V) dt + epsilon * V**1.5 dW,     V(0) = V_0

| parameter | value |
|---|---|
| V_0 | 0.15 |
| kappa | 22.84 |
| theta | 0.218 |
| epsilon | 8.56 |
| T | 0.1 (T0 = 0) |

Drift `f(V) = kappa*V*(theta - V)`, diffusion `g(V) = epsilon*V**1.5`.

**Coordinate used by this plan.** `Y = 1/V` is CIR,
`dY = (A - B*Y) dt - epsilon*sqrt(Y) dW` with `A = kappa + epsilon**2 = 96.1136`, `B = kappa*theta = 4.97912`.
Its Lamperti transform `Z = sqrt(Y) = V**(-1/2)` has **additive** noise:

    dZ = [ C/(2 Z) - (B/2) Z ] dt - (epsilon/2) dW,     Z(0) = V_0**(-1/2) = 2.581989

with `C = A - epsilon**2/4 = 77.7952 > 0`. The drift is strictly decreasing in Z on (0, inf) and the
boundary Z = 0 is repelling (it maps to V = inf, which the exact process never reaches). **The noise
carries a minus sign** relative to the `dW` that drives V.

Graded quantities (returned in `functionals`, computed from terminal V):

- `inv_var_mean = mean(1/V_T)` — exact reference 11.622786285052442, tolerance 5%
- `inv_var_variance = var(1/V_T, ddof=1)` — exact reference 45.23510647598556, tolerance 10%

## Numerical Scheme

- **Method (revised)**: drift-implicit TRAPEZOIDAL (Crank-Nicolson) in Z, with f(z) = C/(2z) - (B/2) z and h = dt/2.
  With `w = Z_n + h*f(Z_n) - 0.5*epsilon*dW_n`, solve `Z_{n+1} = w + h*f(Z_{n+1})`, i.e.

      (1 + B*h/2) * Z_{n+1}**2 - w * Z_{n+1} - C*h/2 = 0
      Z_{n+1} = ( w + sqrt(w**2 + 2*(1 + B*h/2)*C*h) ) / ( 2*(1 + B*h/2) )

  (same closed-form positive root as before with dt replaced by h in the quadratic).

  The discriminant is strictly above `w**2` and the root is the positive one, so `Z_{n+1} > 0` for
  every increment, whatever the sign of `w`. Map back with `V = 1/Z**2`.
- **Milstein correction**: none needed — the noise in Z is additive, so Euler is already strong order 1.
- **dt**: 0.004 (contract value; `Nt = max(1, round(T/dt)) = 25`, `dt = T/Nt`)
- **num_paths**: 200000 graded, 50000 second contract call (spec default 50000)
- **seed**: 42 via `np.random.default_rng(seed)`
- **T**: 0.1
- **Expected strong order**: 1.0 (additive noise in Z, smooth monotone drift; V = Z**-2 is a smooth map
  on Z > 0). The spec's floor for a non-Milstein family is 0.5 and the strong gate is one-sided, so a
  measured ~1.0 passes.
- **Expected weak order**: 1.0
- **Reference for scoring**: no closed-form moments of V; the evaluator scores against the two gated
  `martingale` invariants (`1/X` -> 11.622786285052442, `1/X**2` -> 180.3242675039887), the exact
  reciprocal moments, plus Dynkin (`1/X`, `1/X**2`, `tanh(X)`) and the CRN order study.
  `expected_provenance: self_convergence`.

## Implementation Notes

- Contract: `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`. When `dW` is given,
  take `Nt` from its shape, set `dt = T/Nt`, use it exactly (with the minus sign:
  `w = Z - 0.5*epsilon*dW[:, n]`), and draw no randomness of your own.
- The state is V. `terminal_paths` must be `V_T = 1/Z_T**2`, shape `(num_paths,)`, finite and
  strictly positive. `empirical_mean` / `empirical_variance` (ddof=1) are of V. Do not clip V.
- Revision (refine, moment_bias_frac_tol 0.1069): the bias sat in the drift sub-step `C/(2Z) - (B/2)Z`, which
  backward Euler integrates at first order (and the 1/Z singularity makes the constant large). It is now
  integrated by the implicit trapezoid rule (second-order in the drift; the noise is additive so the
  implicit endpoint carries the f' * dW cross term). scheme_family was `implicit` and stays `implicit`
  (still drift-implicit, closed-form positive root, no clipping). Measured bias of inv_var_mean at dt=0.004
  fell from -0.095 to -0.032 and at dt/2 from -0.036 to -0.004 (ratio ~8, i.e. better than first order).
- Precision (with h = dt/2 in the conjugate): when `w` is large and negative the `w + sqrt(...)` form cancels. Use the conjugate form
  in that branch, `Z_{n+1} = C*h / ( sqrt(w**2 + 2*(1+B*h/2)*C*h) - w )`, which is algebraically
  identical and stable (use it for `w < 0`, the direct form for `w >= 0`).
- `observables` are functions of **V**: evaluate `phi(1/Z**2)` at both ends of each step and
  accumulate trapezoidally; return as `path_integrals`.
- `functionals = {"inv_var_mean": mean(1/V_T), "inv_var_variance": var(1/V_T, ddof=1)}`, plus
  `functional_se` for both (`std/sqrt(M)` for the mean; delta-method `sqrt((m4 - s2**2)/M)` for
  the variance).
- Bias: backward Euler on a drift with a `1/Z` singularity carries an O(dt) weak bias in Y = Z**2;
  with `B*dt = 0.02` and `C*dt = 0.31` it is expected to sit well under 1% on the graded moments, but
  the solver should report the dt/2 value as a self-check.
- No exact transition (forbidden by problem.md: a discretised scheme at the given dt is required).
  This plan consumes every supplied increment, so `exact_sampling_components` is not declared.
- No variance reduction: moments, not a payoff, and bias-dominated tolerances.
- Heavy tails in V (infinite fourth moment): the order readout on V may come back `unresolved`.
- numpy only; no work at import time.

## Results

Run (trapezoid revision): `solve_sde(200000, 0.004, 0.1, seed=42)` (Nt = 25), min V_T = 0.01563 (positive, finite).

| quantity | 200000 paths | 50000 paths | exact |
|---|---|---|---|
| empirical_mean (V) | 0.132841 | 0.132480 | 0.132791 (quadrature, not graded) |
| empirical_variance (V, ddof=1) | 0.023919 | 0.019095 | 0.025323 (heavy tail, not graded) |
| inv_var_mean | 11.5909 (SE 0.0150) | 11.5877 (SE 0.0299) | 11.6228 |
| inv_var_variance | 45.109 (SE 0.193) | 44.704 (SE 0.387) | 45.2351 |

Relative errors at 200000 paths: inv_var_mean -0.27%, inv_var_variance -0.28%.
Self-check at dt/2 = 0.002: inv_var_mean 11.6190, inv_var_variance 45.310 (bias ~ -0.004 / +0.075).
dW and observables hooks both confirmed working.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: manufactured_partial
estimated_rel_error: 5.864e-04
error_is_estimate: true
observed_order: 0.9073
observed_order_se: 0.1160
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0189
strong_rel_err_se: 1.497e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: implicit
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 1.3466
invariant_worst_headroom: 0.3419
functional_name: inv_var_variance
functional_rel_tol: 0.1000
functional_rel_error: 8.671e-03
functional_bias_rel: 1.192e-05
functional_se_rel: 8.659e-03
functional_limited_by: sampling
order_check: true
mc_se_rel: 0.0470
resolved: false
dynkin_z: 1.8369
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 38eceab3f9ac7928d049bd4d05450613005f415c87f793b26c393782257734b5
solve_time_s: 0.1180
wall_time_s: 5.4800
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

### Numerical Accuracy
- provenance:              manufactured_partial  (reference route: none. `surrogate_ok: unavailable`; attempted: moment_ode "no moment ODE, or it does not close exactly", kolmogorov "no kolmogorov.bounds declared", stationary_density "no normalizable support declared"). The spec predicted `self_convergence`, so `provenance_as_expected: false` is the plan landing above its prediction; it is not scored on.
- mean_rel_err:            not_run (`moments_ok: unavailable`, no declared reference for the moments of V). Context only: mean of V at 50000 paths is 0.13248 +/- 2.0 x 0.000618.
- variance_rel_err:        not_run, same reason. Var[V] has an infinite fourth moment and the spec declines to grade it. Context only: 0.019095 +/- 2.0 x 0.000897.
- mc_se_rel:               0.0470   resolved: unavailable ("no reference variance to resolve against"). This is not an MC-inconclusive verdict on a graded quantity and not a solver defect. The graded quantities are the two functionals, and they resolve.
- functional_rel_error:    0.00867 against functional_rel_tol 0.10  (bias 1.19e-05 + sampling 0.00866 -> limited by sampling, binding functional inv_var_variance). About 11x inside the gate. inv_var_mean is also clean. The solver's own 50000-path contract values: inv_var_mean 11.5877 (-0.30% against 11.6228), inv_var_variance 44.704 (-1.17% against 45.2351); the 200000-path values in SOLUTION.md are -0.27% and -0.28%.
- observed_order:          0.907 +/- 0.116 (expected 0.5 floor, one-sided; median-based order 1.029). Real convergence at about strong order 1, as claimed. `strong_order_above_band: true` is an overshoot, flagged and never scored on. Strong rel error at dt0 is 0.0189 +/- 0.0015.
- weak_order:              indeterminate: all three test functions (x, x2, tanh) sit at the noise floor or are not shrinking. Not scored on.
- dynkin:                  ok, replicated. First seed z = 1.84 against bar 2.43, landing 0.59 from the bar, so it was re-run on 3 seeds. Median z = 1.74 (seeds 1.84, 1.74, 0.93); pooled z = 2.60 with `pooled_agrees: false`. The median rule governs and it passes, but not by a wide margin. Residual extrapolation order was assumed 1 on all three functions, since the finer residual difference is inside its own MC noise.
- terminal_law:            not declared (inverse non-central chi-squared is not an implemented law).
- shape:                   skewness 7.43 +/- 0.47, excess kurtosis 108.4 +/- 13.0. The heavy tail the spec predicts for V. Diagnostic only.
- constraints:             finite pass, positivity pass (neg_fraction 0), martingale pass (drift 1.35 against bar 6.45, 0.68 decades of headroom), estimator_stability pass (0.0046 against 0.01, 0.34 decades, non-gate and the thinnest margin).
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: no surrogate: the orders, Dynkin and the constraints all hold and the Richardson moments are stable across the ladder. The certification ceiling is also 9 (one circularity break, D1 against a validated operator, no Tier-B evidence). `certified: false`, tier C. `agent_cap`: none; `solver.py` matches `SOLUTION.md` (implicit trapezoid on Z = V^-1/2, positive-root quadratic with conjugate branch, no clipping, `dW` consumed with the minus sign).

### Reading the skips
- `moments_ok`, `variance_ok`, `resolved`, `surrogate_ok`: `unavailable`, meaning the inputs do not exist. Not failures, not passes.
- `cross_check_ok`, `cross_plan_agreement`: `unavailable` (none declared, no sibling entries).
- `orders_ok` was a real verdict (true), not an abstention. No `exact_sampling_components` declaration is needed since the step consumes every supplied increment.
- Accuracy seed study: not requested.
- Moment-bias report on V (report-only, `actionable: false`): variance of V carries an 8.1% graded-step shift, 0.72 SE, so not distinguishable from noise; mean 0.13%. V's moments are not graded.

### Note on the reference (formulator side)
A real reference for the graded quantities exists (1/V is CIR and its moments close exactly) and the spec carries it as the two gated `martingale` invariants. It cannot be declared as a `moment_ode` because that field compares against moments of `terminal_paths` (= V) and has no transformed-state field. The spec says so explicitly, so this is a schema limitation and not a formulator omission. It is why provenance is `manufactured_partial` and the score stops at 9.

### Feedback for solver
- No defect to fix. Both gated functionals clear their tolerances by roughly 11x or more, the strong order is about 1 as claimed, `dW` is consumed exactly and `scheme_family: implicit` is correct.
- The graded error is sampling-limited (bias 1.19e-05 against sampling 8.66e-03 on inv_var_variance). Smaller dt will not help; only more paths or variance reduction would shrink it, and neither is needed against a 10% gate.
- A 10 is not reachable on this path without a declared surrogate for the transformed state. That is a spec property and not something the solver can change.
- Optional watch item: the Dynkin median z of 1.74 against the 2.43 bar, and the thin estimator_stability headroom, are both driven by the heavy tail of V rather than by the scheme. Nothing to change unless the scheme is retuned.

</review>
