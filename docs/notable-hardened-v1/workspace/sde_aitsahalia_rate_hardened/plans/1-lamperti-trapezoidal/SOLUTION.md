---
id: 1
plan_slug: lamperti-trapezoidal
scheme: lamperti-drift-implicit-trapezoidal
scheme_family: implicit
strategy: Lamperti-transform to Y = 2/(sigma*sqrt(X)), where the noise is additive (dY = b(Y) dt - dW), and step Y with the drift-implicit trapezoidal rule (theta = 1/2), which is weak order 2 on additive noise and keeps Y > 0 for every increment because b is strictly decreasing with b -> +inf at 0+.
---

## SDE Reference

Scalar Ito SDE on X > 0 (Ait-Sahalia short-rate model):

    dX = ( a_m1/X - a_0 + a_1*X - a_2*X**2 ) dt + sigma*X**1.5 dW,   X(0) = 1

| parameter | value |
|---|---|
| X_0 | 1.0 |
| a_m1 | 2.0 |
| a_0 | 3.0 |
| a_1 | 4.0 |
| a_2 | 7.0 |
| sigma | sqrt(2) = 1.4142135623730951 |
| T | 0.1 (T0 = 0) |

- drift `f(X) = a_m1/X - a_0 + a_1*X - a_2*X**2`
- diffusion `g(X) = sigma*X**1.5`, `g'(X) = 1.5*sigma*sqrt(X)`
- noise: multiplicative, scalar; `stiff: true`; `milstein_eligible: true`
- graded quantities: `E[X(T)]` (rel. err < 1%) and `Var[X(T)]` (ddof=1, rel. err < 2%), plus the hard
  gate that every returned terminal state is finite and strictly positive.

## Numerical Scheme

- **Method**: Lamperti transform + drift-implicit trapezoidal (theta = 1/2) in the transformed coordinate
- **dt**: 0.02 (the contract step; `Nt = max(1, round(T/dt)) = 5`, `dt = T/Nt`)
- **num_paths**: 200000 at the graded call (`solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)`); the
  kernel's own resolution study uses `evaluation_thresholds.num_paths = 700000` — take `num_paths` from the
  argument, never hardcode it
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 0.1
- **Milstein correction**: not applicable — the noise is additive in Y, so the Milstein term is identically zero
- **Expected strong order**: 1.0 (Euler-type step on additive noise; the map X = 4/(sigma^2 Y^2) is smooth on Y > 0)
- **Expected weak order**: 2.0 (the theta = 1/2 drift-implicit rule reproduces the `1/2 (b b' + 1/2 b'') dt^2` and
  `b' * int dW ds` terms of the order-2 weak Taylor expansion when the noise is additive)
- **Reference for scoring**: Kolmogorov surrogate (`verification.kolmogorov`: Crank-Nicolson backward solve on
  [0.05, 10], payoffs x and x**2, reference E[X(T)] ~ 0.74887, Var[X(T)] ~ 0.049364), plus the Dynkin
  generator check on test functions X, X**2, exp(-X). Provenance `surrogate`.

### The transform

`Y = int dx / g(x)` up to sign; take the positive branch

    Y = 2 / (sigma * sqrt(X)),        X = 4 / (sigma**2 * Y**2),        Y_0 = 2/(sigma*sqrt(X_0)) = sqrt(2)

Ito's formula gives **unit additive noise with a minus sign**:

    dY = b(Y) dt - dW

    b(Y) = -c5*Y**5 + c3*Y**3 - c1*Y + cm1/Y
    c5  = a_m1 * sigma**4 / 32          (= 0.25)
    c3  = a_0  * sigma**2 / 8           (= 0.75)
    c1  = a_1 / 2                       (= 2.0)
    cm1 = 2*a_2/sigma**2 + 3/2          (= 8.5)

    b'(Y) = -5*c5*Y**4 + 3*c3*Y**2 - c1 - cm1/Y**2

Compute the coefficients from the parameters, not as literals. The boundary X -> 0 maps to Y -> +inf (where
the `-c5*Y**5` term pulls back) and X -> inf maps to Y -> 0+ (where `+cm1/Y` repels), so positivity of X is
positivity of Y and finiteness of Y.

**b is strictly decreasing on (0, inf)** at these parameters: with u = Y^2, `-5 c5 u^2 + 3 c3 u - c1` peaks at
u = 0.9 with value -0.9875 < 0, and `-cm1/Y^2 < 0`. So `1 - theta*dt*b'(Y) >= 1` everywhere.

### The step

For n = 0..Nt-1, with `dW_n` the supplied (or drawn) Brownian increment:

    R       = Y_n + 0.5*dt*b(Y_n) - dW_n
    Y_{n+1} = the root Y > 0 of   G(Y) = Y - 0.5*dt*b(Y) - R = 0

`G` is strictly increasing on (0, inf), from -inf at 0+ (since `-0.5*dt*cm1/Y -> -inf`) to +inf, so there is
**exactly one positive root for every real R** — including R <= 0, which a large positive increment produces.
No clipping is ever needed or allowed. Then `X_{n+1} = 4/(sigma**2 * Y_{n+1}**2)`.

Root solve per path, vectorised: safeguarded Newton (G' = 1 - 0.5*dt*b'(Y) >= 1) with a bracket. A good start
is `Y0 = max(R, Y_n, small)`; if a Newton iterate leaves (0, inf) or the bracket, bisect. Iterate to a relative
tolerance ~1e-13 with a fixed iteration cap (~60), and **raise** if any path fails to converge rather than
returning a partly-converged state.

## Implementation Notes

- **Required discretised scheme.** The problem requires a step-by-step scheme at the supplied dt, consuming the
  supplied increments. This plan does: every step uses exactly `dW[:, n]`. Do **not** declare
  `exact_sampling_components` (spec R19; no exact terminal law exists, `verification.terminal_law` is null).
- **Sign of the noise.** In Y the increment enters as `-dW_n`. Use the supplied `dW` with that sign; do not
  redraw or flip independently. The strong-order CRN study reads pathwise differences in X, which are consistent
  across levels regardless of the sign convention as long as every level uses `-dW`.
- **Hooks.** Accept `dW` (shape `(num_paths, Nt)`, already scaled by sqrt(dt); take Nt from its shape, draw no
  randomness) and `observables` (accumulate the trapezoid path integral of phi(X) — evaluate phi on X, not Y).
- **Return** X (not Y) as `terminal_paths`, with `empirical_mean` and `empirical_variance` (ddof=1).
- **Positivity/finiteness**: guaranteed by the root structure above; still assert `np.all(np.isfinite(X)) and
  np.all(X > 0)` before returning, as a defect detector, never as a clamp.
- **Measured by the plan-creator** (scratch probe, 1M paths, seed 1, Kolmogorov reference): at Nt = 5 the mean
  error is +0.000% and the variance error -0.27%, essentially unchanged at Nt = 10, 20 (-0.36%, -0.38%) — i.e.
  the dt bias is already below the Monte Carlo floor at the contract step. Over 24 seeds at 200k paths the
  variance error has s.d. ~0.5% against the 2% gate; the mean error s.d. ~0.06% against 1%. Terminal X observed
  in [0.31, ~4.6].
- **Variance reduction: deliberately none.** The problem grades moments, not a payoff, and the variance is the
  binding moment. An antithetic pair was measured on this scheme (24 seeds, 200k paths): it cut the mean-error
  s.d. 0.060% -> 0.025% but left the variance-error s.d. unchanged-to-worse (0.51% -> 0.60%), because Var of a
  strongly right-skewed law (skew ~1.75) is driven by an even functional the antithetic mirror does not
  cancel. Plain i.i.d. draws, one `(num_paths, Nt)` block, path-major.
- Cost: 5 steps x ~5-10 Newton iterations on 200k paths — well under a second.

## Results

Run: `solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)` (Nt = 5), Lamperti + drift-implicit trapezoidal.

| quantity | empirical | Kolmogorov reference | rel. err | gate |
|---|---|---|---|---|
| mean E[X(T)] | 0.748688 | ~0.74887 | 0.024% | < 1% |
| variance Var[X(T)] (ddof=1) | 0.049581 | ~0.049364 | 0.44% | < 2% |

- terminal X in [0.3212, 4.4054]: all finite and strictly positive; no clipping used.
- Lamperti drift `b(Y)` from the coefficients matches the direct Ito formula `-f/g + 0.75*sigma*sqrt(X)` to 1.4e-14.
- `dW` hook (explicit increments, Nt from `dW.shape[1]`) and `observables` hook (trapezoid path integral of phi(X)) both confirmed working.
- The implicit root solve is a bracketed safeguarded Newton; it raises if any path fails to converge.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: surrogate
estimated_rel_error: 5.645e-03
error_is_estimate: true
observed_order: 0.9879
observed_order_se: 0.0118
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0183
strong_rel_err_se: 1.198e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: implicit
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 8.721e-04
invariant_worst_headroom: 1.0594
mean_rel_err: 2.551e-04
variance_rel_err: 5.645e-03
moment_bias_binding: mean
moment_bias_frac_tol: 0.0381
moment_bias_actionable: false
order_check: true
mc_se_rel: 3.509e-03
resolved: true
dynkin_z: 1.0411
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 0ad844a3ed51befddbe1a6fbf9c9611f16ba3902bc2fd348c79a95ea992e4c9f
solve_time_s: 7.5310
wall_time_s: 69.6800
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              surrogate  (reference route: kolmogorov, Tier A'; moment ODE attempted and does not close, as the spec states)
- mean_rel_err:            2.55e-04 +/- 2.0 x 2.66e-04 (se, absolute; family-wise multiplier 2.28) against tol 1e-2 -- the empirical mean 0.749059 is inside one se of the reference 0.748868
- variance_rel_err:        5.64e-03 +/- 2.0 x 1.74e-04 (se, absolute on a variance of 0.04964) against tol 2e-2 -- reference 0.049365
- mc_se_rel:               3.51e-03 at 700000 paths (resolve bar 1e-2, CI width 7.06e-03)   resolved: true
- functional_rel_error:    not applicable -- the spec declares no gated functional (functionals_ok: unavailable), so the moment errors are the accuracy claim
- observed_order:          0.988 +/- 0.012 (expected strong 0.5 floor, one-sided; median-based estimate 1.007). Above the floor, flagged `strong_order_above_band`, which is an overshoot and is never scored on. This is what the additive-noise Lamperti coordinate should give
- weak_order:              indeterminate -- at the noise floor (the tanh reading of 0.24 is the only usable test function; `x` and `x2` are inside their own noise). Reported, never scored on
- dynkin:                  ok -- z = [-0.90, -1.04, +0.66] against the family-wise bar 2.43 on X, X**2, exp(-X). Extrapolation orders 1.82 and 1.92 were measured on two of the three. Not replicated (|z - bar| = 1.39 is outside the 0.7 margin), so this was not a marginal verdict and a single seed settled it
- terminal_law:            not declared (spec `terminal_law` is null; no exact law exists)
- shape:                   skewness 1.774 +/- 0.017, excess kurtosis 6.62 +/- 0.23 (consistent with the spec's ~1.75 / ~6.5)
- constraints:             positivity OK (gate, headroom 6.0 decades, no non-positive terminal state), finite OK (gate), estimator_stability OK (non-gate, drift 8.7e-04 against bar 1e-2, headroom 1.06 decades)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric -- a surrogate reference passed its trust guard and the moments match it (Tier A', ceiling 10; `d1_is_break: true`, certified)

Other checks: `reported_moments_agree` true (relative difference 0.0, so `ddof=1` is applied correctly), `richardson_stable` true, `provenance_as_expected` true. The Kolmogorov surrogate passed its truncation guard (widening shift 1.3e-06 on the mean, 1.5e-06 on the variance, against guard bars of 1e-3 and 2e-3), so the reference was not demoted. `cross_plan_agreement` is unavailable (a single plan), which corroborates nothing and is not held against it.

Discretization bias, as report-only context. The graded step's mean bias is 3.8e-04 relative (3.8% of its tolerance, a 2.2 se shift, flagged `real` but not actionable). The variance bias is 1.2e-03 relative (6.2% of its tolerance, 0.49 se, not real). Both are far inside the gates. The binding error is therefore the Monte Carlo floor and not `dt`. The strong self-convergence error at dt0 is 1.83e-02 +/- 1.2e-04 with a reverse-triangle bound of 2.46e-02. That gate is not declared in the spec (`strong_rel_err_max` is null), so it is context and not a score input.

Source audit: `solver.py` implements what `SOLUTION.md` describes. It applies the Lamperti map Y = 2/(sigma sqrt(X)), then a drift-implicit trapezoidal step with a bracketed safeguarded Newton root, and consumes `dW[:, n]` with the minus sign in Y. It takes `Nt` from `dW.shape[1]`, draws no randomness of its own when `dW` is supplied, and has no state clip (the final positivity assert is a defect detector, not a clamp). It declares `scheme_family: implicit` and no `exact_sampling_components`, which is correct because the step does consume the increments. The CRN strong order reads about 1.0 and not about 0, which confirms it. No `agent_cap` applied. `solver.scored.py` is byte-identical to `solver.py`.

Caveat on what a 10 here does and does not establish. The Dynkin generator is built from the spec's own drift and diffusion expressions, so it would not catch a drift mis-transcribed from `problem.md`. The Kolmogorov surrogate is built from the same spec, but it is a separate numerical route and the spec records an independent fine-step Euler MC (mean 0.74876 +/- 0.00035) that agrees with it.

### Feedback for solver
- None

</review>
