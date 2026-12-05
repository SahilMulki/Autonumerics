---
id: 4
plan_slug: log-milstein
scheme: milstein-log-coordinate
scheme_family: milstein
strategy: Explicit scalar Milstein, unsplit, in the log coordinate Z = log I. There the drift is only mildly stiff (dt*|a'| <= 1), the lower boundary is at minus infinity, and the Milstein term caps how far a step can jump upward, so the state stays inside (0, N) without clipping.
---

## SDE Reference

Scalar Ito SDE on (0, N):

    dI = I [ (beta N - mu - gamma) - beta I ] dt + sigma I (N - I) dW,   I(0) = 90

| parameter | value |
|---|---|
| N | 100 |
| beta | 0.5 |
| mu | 20 |
| gamma | 25 |
| sigma | 0.03 |
| I(0) = X_0 | 90 |
| T | 0.5 |

Derived values: r = beta N - mu - gamma = 5, f(I) = I (5 - 0.5 I), g(I) = 0.03 I (100 - I), g'(I) = 0.03 (100 - 2I). Equilibrium I* = 10.
Graded call: `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)`.

## Numerical Scheme

- **Method**: explicit Milstein applied to the Ito SDE for Z = log I. It is one explicit map per step, with no operator splitting, no exact sub-flow and no implicit solve.
- **dt**: 0.02. Use the `dt` you are given: Nt = max(1, round(T/dt)) = 25, then dt = T/Nt.
- **num_paths**: 200000
- **seed**: 42
- **T**: 0.5
- **Expected strong order**: 1.0. The noise in Z is scalar and multiplicative, so this is the spec's `expected_strong_order_milstein`.
- **Expected weak order**: 1.0
- **Reference for scoring**: the Kolmogorov solve (`verification.kolmogorov`, bounds [-25, 125], payoffs x and x**2). There are no closed-form moments. For documentation only, the formulator's surrogate values are E = 6.60172 and Var = 39.7989.

### The transformed SDE

Itô's formula with Z = log I, so I = e^Z, gives:

    dZ = a(Z) dt + b(Z) dW
    a(Z) = r - beta*I - 0.5*sigma^2*(N - I)^2        (I = e^Z)
    b(Z) = sigma*(N - I)
    b'(Z) = d b / dZ = -sigma*I

The term -0.5 sigma^2 (N-I)^2 is the Itô correction. It is **required**: dropping it shifts the law badly, since it equals -4.5 at I = 0 and -3.6 at I = 10.

### One step (n -> n+1), vectorised over paths

    I_n   = exp(Z_n)
    dW    = supplied increment for this step     (std sqrt(dt))
    Z_n+1 = Z_n + a(Z_n)*dt + sigma*(N - I_n)*dW
                - 0.5*sigma^2 * I_n*(N - I_n) * (dW**2 - dt)     # Milstein: 0.5*b*b'*(dW^2 - dt)

Start from Z_0 = log(90) and return I_T = exp(Z_Nt).

Check the Milstein term's sign and factor: 0.5 * b * b' = 0.5 * sigma(N-I) * (-sigma I) = -0.5 sigma^2 I (N-I). This is **not** the Milstein correction quoted in the spec, which is for the I coordinate. Do not copy that one.

### Why this is a different scheme, not a third estimator

- There is no splitting and no exact logistic flow. The drift is stepped by explicit Euler in Z.
- The coordinate is log I, not logit. In logit the noise is additive and Milstein reduces to EM. In log I the noise is multiplicative, so the Milstein term is active and affects the result (see below).
- The family is `milstein`, so the kernel holds the plan to the 1.0 strong-order floor on the CRN ladder.

### Stability

The drift derivative in Z is a'(Z) = -beta I + sigma^2 I (N - I). Its magnitude is about 45 at I = 90 and 50 at I = 100, so dt*|a'| <= 1.0 at dt = 0.02 and the explicit step stays stable through the transient. The I coordinate does worse (dt*|f'| up to 1.9), and so does logit (dt*|a_Y'| about 8 at I = 90). This is the reason to use the log coordinate.

## Implementation Notes

- **Consume the supplied `dW`.** Draw one array `dW = rng.standard_normal((num_paths, Nt)) * sqrt(dt)` from `np.random.default_rng(seed)` and use column k on step k. Use no other randomness. Where the kernel passes increments for the CRN order study, use exactly those increments. Do not draw your own.
- **Never clip.** Do not apply a clip, `np.minimum`, `np.maximum`, reflection or rejection to Z or to I. The evaluator scans for clipping.
- **Lower boundary**: I = exp(Z) > 0 by construction. If Z becomes very negative, exp can underflow to 0.0. That value is still finite and inside [0, N], so leave it alone. Z itself stays finite: near I = 0, a = 0.5 > 0 and b = 3.
- **Upper boundary**: the scheme does not guarantee it by construction, but the Milstein term caps each step. The step is a downward-opening parabola in dW, so the largest possible upward step is
  a dt + 0.5 sigma^2 I (N-I) dt + (N-I)/(2I).
  That is smaller than log(N/I) for every I >= 25, so a path cannot cross N from there. Below I of about 23, crossing needs dW of at least 7 standard deviations, roughly 3e-13 per path-step at I = 10. That is about 1e-6 expected exceedances over the whole graded run.
  As a diagnostic, have the solver **count** terminal (and, cheaply, per-step) states with I >= N or that are not finite, and record the counts in Results. The expected count is 0. Report a non-zero count; do not repair it.
- **Measured plausibility** (plan-creator scratch run, seed 42, 2e5 paths, compared against the surrogate 6.60172 / 39.7989):

  | dt | mean rel. err | var rel. err | max I seen |
  |---|---|---|---|
  | 0.02 | -3.33% | +0.82% | 66.1 |
  | 0.01 | -1.76% | +0.13% | 65.2 |
  | 0.005 | -0.95% | +0.47% | 77.9 |

  The mean bias halves with dt, so the weak order is about 1. At the contract dt both gates are met: 3.3% < 5% on the mean and 0.8% < 10% on the variance. The mean's Monte Carlo SE is about 0.2%, so the 5% gate has roughly 1.7 points of margin.
  For contrast, plain EM in the same coordinate reached max I = 99.48 at dt = 0.02, one rounding away from leaving the support, and gave a +2.8% variance error. The Milstein term is what keeps the upper tail bounded. Do not drop it.
- The mean bias is negative because explicit Euler in Z overshoots the transient toward the equilibrium. Do not tune it away with a fudge factor. If the evaluator asks for bias reduction, the legitimate options are inside this family, for example a drift-implicit theta-Milstein in Z (still `milstein`/`implicit` with explicit noise). Do **not** convert the scheme to a Strang split or the logit coordinate: that would merge this plan into the other family and void the cross-family check.
- Return `terminal_paths` (shape `(num_paths,)`, as I, not Z), `empirical_mean = terminal_paths.mean()` and `empirical_variance = terminal_paths.var(ddof=1)`. Use numpy and the standard library only, and do no work at import.

## Results

Graded call `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)` (Nt = 25, dt = 0.02), run via `solver.py`:

| quantity | value |
|---|---|
| empirical_mean | 6.381776 |
| empirical_variance | 40.125293 |
| mean rel. err vs surrogate 6.60172 (documentation only) | -3.33% (gate 5%) |
| variance rel. err vs surrogate 39.7989 (documentation only) | +0.82% (gate 10%) |
| terminal states with I >= N or non-finite | 0 |
| per-step states with I >= N or non-finite (all 25 steps) | 0 |
| max terminal I | 61.33 |

These match the plan-creator's scratch run at dt = 0.02 (-3.33% / +0.82%). The mean bias is negative, as the plan predicted (explicit Euler in Z overshoots the transient), and the mean has about 1.7 points of margin to the 5% gate. No clipping, `np.minimum`/`np.maximum`, reflection or rejection is used. The `dW` hook (explicit increments, Nt taken from `dW.shape[1]`) and the `observables` hook (trapezoid path integrals, shape `(num_paths,)`) both run. The solver also returns a `diagnostics` dict with the support counts above. The spec declares no functionals and no `sub_increments_per_step`, so `functionals`, `functional_se` and `dW_sub` are not implemented.

<metrics>
kind: sde
score: 9
certified: false
provenance: surrogate
estimated_rel_error: 0.0333
error_is_estimate: true
observed_order: 1.0810
observed_order_se: 0.0126
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0596
strong_rel_err_se: 4.987e-04
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 1.714e-03
invariant_worst_headroom: 0.7659
mean_rel_err: 0.0333
variance_rel_err: 8.202e-03
moment_bias_binding: mean
moment_bias_frac_tol: 0.7229
moment_bias_actionable: true
order_check: true
mc_se_rel: 5.333e-03
resolved: true
dynkin_z: 18.4332
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: c896e2b3c9bc5793a1f993ff8c5df699e3aa117ec9ef0be375b505bbc29e00ed
solve_time_s: 0.2340
wall_time_s: 17.6600
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Certified: false. Provenance `surrogate` (Tier A', Kolmogorov route; moment ODE attempted first and does not close). Bound by the rubric: every measurable check passed, and the generator (Dynkin) check ran without reaching a verdict. This is "uncertified, not suspect".

### Numerical Accuracy
- provenance:              surrogate  (reference route: kolmogorov; `moment_ode` attempted and failed because it does not close. Truncation guard clean, shift 9.9e-07 mean / 5.2e-07 variance across [-25,125] vs [-62.5,162.5])
- mean_rel_err:            3.33e-02 +/- 2.0 x 1.42e-02 abs (se_mean 0.01416 on 6.3818 vs reference 6.60172; tol 5e-02) -> pass, MC-resolved
- variance_rel_err:        8.20e-03 +/- 2.0 x 0.214 abs (se_variance 0.2140 on 40.125 vs reference 39.7989; tol 1e-01) -> pass, MC-resolved
- mc_se_rel:               5.33e-03   resolved: true (ci_width_rel 1.08e-02 against bar 5.0e-02, 200000 paths)
- functional_rel_error:    not applicable. The spec declares no gated functional, so `functionals_ok` is unavailable and the moments are the accuracy claim
- moment bias (ladder):    mean 3.61e-02 of reference at the graded dt = 0.72 of its 5% tolerance, binding. It is real (83 se from the extrapolated limit 6.6227). Variance bias is 9.3e-03, 0.09 of its tolerance
- observed_order:          1.081 +/- 0.0126 (expected 1.0, one-sided below the declared floor; median 1.060). Passes. `strong_rel_err` 5.96e-02 +/- 5.0e-04, reverse-triangle bound 6.94e-02 (no strong gate declared by the spec)
- weak_order:              1.18 (x: 1.14, x**2: 1.24, tanh: 1.18; all above the noise floor, in band)
- dynkin:                  UNRESOLVED (z = 18.4 on X against bar 2.43, one seed, not replicated because the outcome is a non-verdict). Not a Dynkin failure; see below
- terminal_law:            not declared
- shape:                   skewness 1.751 +/- 0.0097, excess kurtosis 3.687 +/- 0.0653
- constraints:             finite pass, support [0,100] pass (headroom 6.0 decades each, no terminal state outside), estimator_stability pass (drift 1.7e-03 against bar 1e-02, headroom 0.77 decades)
- cross_plan_agreement:    unavailable (no sibling entries)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. The generator check ran and could not reach a verdict, which a 10 requires, so the score is 9

### Feedback for solver

What passed, so none of it is touched: the plan declares `scheme_family: milstein` and the solver does step with it. It consumes `dW` exactly and takes `Nt = dW.shape[1]`, which is why the CRN ladder reads a real strong order of 1.08 instead of near zero. No state clip appears anywhere: the `gate` scan raised no warning, and the Milstein term does keep the log coordinate inside (0, N) (0 terminal and 0 per-step excursions, max terminal I = 61.3). The Milstein sign and factor in Z, `-0.5 sigma^2 I (N-I)(dW^2 - dt)` from `0.5 b b'` with `b' = -sigma I`, is correct, and the strong order confirms it. `empirical_variance` uses `ddof=1` and agrees with the kernel to 0.0.

The one thing that costs the point:

- **Dynkin did not reach a verdict, and the reason is in the same quantity as the binding mean bias.** `detail.dynkin_ok.window_agreement` shows the extrapolated generator residual for `X` moving from -1.03 on the coarse window to +1.16 on the fine window (323 paired se), and for `X**2` from -346 to -77 (377 se). The raw residuals for `X` are -9.62, -7.34, -4.18, -2.20 down the ladder, a measured order of 0.67 with a sign-change in the extrapolation, so the ladder is not yet asymptotic at these steps. The third test function `exp(-X/10)` is clean (z = -0.016, measured order 1.03). This is a verdict of "cannot tell", not "wrong equation": a wrong drift or coefficient would give hundreds of se with a stable window, and the residual here is shrinking toward zero. The cause is the stiff initial transient (f(90) = -3600, |f'| up to 95), which makes the mean error at dt = 0.02 still carry a significant higher-order term in dt. It is largely a property of the problem at the contract step, and I cannot promise a solver change moves it. What does bear on it is the same fix as the next bullet.
- **The mean carries a 3.6% bias, 0.72 of its 5% tolerance.** The graded mean is 6.3833 against an extrapolated dt-to-0 limit 6.6227, and the bias is negative and first-order (halving: -3.33% at dt = 0.02, -1.76% at 0.01, -0.95% at 0.005, as the plan's own table predicted). More paths will not help: `mc_se_rel` is 5.3e-03 and the mean's own se is 0.2%. The gate is met with 1.7 points of margin, so this is a headroom issue and not a failure. What your own Implementation Notes already name as legitimate is the right next step: raise the order of the **drift** stage inside the log-Milstein family, for example a trapezoid / Heun drift (still explicit, uses the same `dW`, same `milstein` Milstein term) or a drift-implicit theta step in Z. The error in the mean is the explicit-Euler drift overshooting the transient, and the noise-side Milstein correction cannot touch it. Do not add a fudge factor to the mean. Keep it `scheme_family: milstein` and keep consuming `dW`.
- **Declaration check.** Do not add `exact_sampling_components`. This scheme consumes the supplied increments, and the order of 1.08 proves it; declaring it would hide a defect that is not here.
- The solver is clean on contract: `diagnostics` is extra output the kernel ignores, `observables` use the trapezoid on `I`, and the module does no work at import. Note that `solver.scored.py` in the plan directory is byte-identical to `solver.py`.

</review>
