---
id: 3
plan_slug: logit-implicit-euler
scheme: drift-implicit-euler-logit
scheme_family: implicit
strategy: Drift-implicit (backward) Euler in the logit coordinate Y = log(I/(N-I)), where the noise is additive and the drift is strictly decreasing, so each step is a unique, Newton-solvable scalar equation that is unconditionally stable on the stiff transient.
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

Derived: a = beta N - mu - gamma = 5, f(I) = I (5 - 0.5 I), g(I) = 0.03 I (100 - I). Equilibrium I* = 10.
Graded call: `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)`.

## Numerical Scheme

- **Method**: drift-implicit Euler-Maruyama (theta = 1) on the Lamperti/logit-transformed SDE.
- **dt**: 0.02 (use the given `dt`; Nt = max(1, round(T/dt)) = 25, dt = T/Nt)
- **num_paths**: 200000
- **seed**: 42
- **T**: 0.5
- **Milstein correction**: none needed — additive noise in Y (g_Y = sigma N = 3).
- **Expected strong order**: 1.0 (additive noise; the spec's floor for this family is the 0.5 default, one-sided)
- **Expected weak order**: 1.0
- **Reference for scoring**: Kolmogorov solve (`verification.kolmogorov`, bounds [-25, 125], payoffs x and x**2). No closed-form moments.

### The scheme

With Y = log(I/(N - I)), I = N/(1 + e^{-Y}), Ito's formula gives additive noise:

    dY = h(Y) dt + 3 dW,     h(Y) = 5 - 45 e^Y + 4.5 tanh(Y/2)

(5 - 45 e^Y is the logistic drift N(a - beta I)/(N - I) in Y; 4.5 tanh(Y/2) = 0.5 sigma^2 N (2I - N) is the Ito
correction). Step:

    Y_{n+1} - dt * h(Y_{n+1}) = Y_n + 3 dW_n

**Well-posedness**: h'(Y) = -45 e^Y + 2.25 sech^2(Y/2) and sech^2(Y/2) <= 4 e^Y, so h'(Y) <= -36 e^Y < 0 for
all Y. The left side F(Y) = Y - dt h(Y) is therefore strictly increasing with F' >= 1, so the step has exactly
one root for every right-hand side, at any dt. Solve by vectorised Newton,
Y <- Y - (F(Y) - rhs) / (1 - dt h'(Y)), starting from the explicit predictor clipped to a sane range or simply
from Y_n; iterate to |residual| < 1e-12 (typically < 10 iterations). Because F is convex in the stiff
direction (the -45 e^Y term), Newton from the right side of the root is monotone; if a safeguard is wanted,
bracket and fall back to bisection on any path whose Newton update fails to reduce |F - rhs|.

Explicit EM in Y is **not** usable here: at I = 90, dt |h'| = 0.02 * 405 = 8.1, and one explicit step from
Y = log 9 overshoots to Y ~ -5.8 (I ~ 0.3) — the implicit step is what makes this coordinate viable without
splitting. Initial Y0 = log 9. Terminal map I_T = N expit(Y_T), in [0, N] by construction; no clipping.

## Implementation Notes

- **Consume the supplied increments.** Signature `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.
  With `dW` given (shape `(num_paths, Nt)`, pre-scaled by sqrt(dt)) take Nt from its shape, dt = T/Nt, put
  `dW[:, n]` in the right-hand side of step n, draw nothing yourself. Without it: `np.random.default_rng(seed)`,
  one `(num_paths, Nt)` block. No component is sampled from a law; `exact_sampling_components` is not declared.
- **Newton convergence must be checked**, not assumed: report the max iteration count and max final residual
  over all paths and steps in Results. Overflow guard: e^Y is evaluated at Newton iterates; clamp the exponent
  argument (e.g. at 50) during iteration only — the root itself has Y well below that.
- **Observables** (Dynkin; test functions X, X**2, exp(-X/10)): trapezoid path integral of phi(I) over step
  endpoints, returned as `path_integrals`; phi is evaluated on I, not Y.
- **Domain**: logit maps the boundaries to +-infinity; no clipping; harness gates finite and in [0, 100].
- **Bias expectation**: backward Euler damps the relaxation from I = 90 toward I* = 10 more slowly than the exact
  flow (amplification 1/(1 + lambda dt) vs e^{-lambda dt}, with lambda dt up to ~8 at the start), and the slow
  phase (lambda ~ 5, lambda dt = 0.1) carries a first-order weak bias. The transient is over by t ~ 0.05 so most
  of its error is forgotten by T = 0.5, but expect a larger mean bias than a scheme that integrates the drift
  exactly — plausibly 1–3% at dt = 0.02, inside the 5% mean gate but not by the widest margin. The solver should
  measure it with a dt / dt/2 / dt/4 ladder on shared increments and report it.
- Return `terminal_paths` (shape (num_paths,), in I), `empirical_mean`, `empirical_variance` (ddof=1),
  `num_paths`, `dt`, `T`. numpy + stdlib only; no work at import.

## Results

Run: `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)` (Nt = 25), run time about 1.2 s.

| quantity | value |
|---|---|
| empirical_mean | 7.035091 |
| empirical_variance | 39.864185 |
| terminal range | [0.004141, 51.71], all finite, inside [0, 100], no clipping |
| Newton | max 7 iterations per step, max final residual 2.0e-14 (tolerance 1e-12), over all paths and steps |

Implementation: Newton in Y on `Y - dt h(Y) = Y_n + 3 dW_n`, `h(Y) = 5 - 45 e^Y + 4.5 tanh(Y/2)`, with a rigorous
bracket from the bounds `-45 e^Y < 0`, `|tanh| <= 1` and a bisection fallback whenever a Newton iterate leaves it.
`dW` hook (shared increments, Nt from `dW.shape[1]`) and `observables` hook (trapezoid on phi(I), I = N expit(Y))
both implemented and exercised in `__main__`.

Self-check against the spec's documented reference (E = 6.60172, Var = 39.7989, documentation only):

- Mean at the graded step is 7.035, a relative error of about +6.6%, **outside the 5% mean gate**. Variance error is
  about +0.17%, well inside the 10% gate.
- A dt / dt/2 / dt/4 ladder on shared increments (20 000 paths, seed 0) reads mean 7.047 / 6.854 / 6.752 and variance
  40.59 / 40.66 / 40.68; the mean bias roughly halves with dt (first-order weak error, as the plan predicted) and the
  CRN strong order reads 0.94. The bias is larger than the 1-3% the plan expected: it is the backward-Euler damping of the
  fast transient from I = 90, intrinsic to theta = 1 at dt = 0.02, not a code defect (the Newton solve is converged to
  1e-14 and the support is respected).
- The bias cannot be cut by changing `dt` at the graded call (the contract fixes dt = 0.02). Within this plan the
  only remedies are a scheme change, for example a theta = 1/2 (implicit trapezoid) drift treatment in Y, which is the
  evaluator's / conductor's call.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 7
certified: false
provenance: surrogate
estimated_rel_error: 0.0656
error_is_estimate: true
observed_order: 0.9433
observed_order_se: 9.978e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0745
strong_rel_err_se: 4.759e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: implicit
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 1.746e-03
invariant_worst_headroom: 0.7578
mean_rel_err: 0.0656
variance_rel_err: 1.641e-03
moment_bias_binding: mean
moment_bias_frac_tol: 1.2607
moment_bias_actionable: true
order_check: true
mc_se_rel: 4.705e-03
resolved: true
dynkin_z: 16.4522
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: d07f472be4732c06993de71b4815fba91d701f1685ab599d710688581ecbec13
solve_time_s: 1.1770
wall_time_s: 32.5500
cost_source: cpu
</metrics>

<review score=7>

**Score: 7/10**

### Numerical Accuracy
- provenance:              surrogate  (reference route: kolmogorov, bounds [-25, 125] widened to [-62.5, 162.5], truncation shift 9.9e-07 mean / 5.2e-07 variance; moment ODE attempted and does not close). Not certified.
- mean_rel_err:            6.56e-02 +/- 2.0 x 4.7e-03 (family-wise multiplier 2.28; empirical 7.0351 +/- 0.0141 against reference 6.6017). **Outside the 5% gate, and the gap is far larger than the interval.**
- variance_rel_err:        1.64e-03 +/- 2.0 x 4.7e-03 (empirical 39.864 +/- 0.188 against 39.799). Passes the 10% gate with a wide margin.
- mc_se_rel:               4.71e-03   resolved: true (CI width 9.4e-03 against a 5e-02 bar). This is not an MC-inconclusive result.
- functional_rel_error:    not applicable. The spec declares no gated functional, so the kernel wrote none (`functionals_ok: unavailable`).
- moment_bias (binding = mean): graded value 7.0413, Richardson-extrapolated 6.6238, so the dt = 0.02 discretization bias is 6.30% of the mean. That is 1.26x the 5% tolerance and 130.6 standard errors of the shift. The mean's bias term alone exceeds the gate; the variance's bias is 0.127% (0.013 of its tolerance, 0.53 se, not real).
- observed_order:          0.943 +/- 0.010 (expected 0.5 floor, one-sided; `strong_order_above_band: true` is flagged, not failed; additive noise in Y makes ~1 the natural rate). Weak order 0.89 (x 0.92, x^2 0.89, tanh 0.83), consistent with first order.
- strong_rel_err:          7.45e-02 +/- 4.8e-04 (graded-error bound 7.79e-02). The spec sets no `strong_rel_err_max`, so this is not gated.
- weak_order:              0.89, in band.
- dynkin:                  unresolved (score capped below 9/10 for this). Worst z = 16.45 (X**2) and -10.89 (X) against bar 2.43, but these are not a verdict. See feedback. The bounded test function exp(-X/10) is ok (z = 0.23). Single seed, `dynkin_replicated: false`, and the kernel says the outcome is "unresolved", which more seeds cannot change.
- terminal_law:            not declared (`terminal_law_ok: unavailable`).
- shape:                   skewness 1.482 +/- 0.008, excess kurtosis 2.428 +/- 0.044.
- constraints:             finite ok (drift 0), support [0, 100] ok (drift 0), estimator_stability ok (non-gate, drift 1.75e-03 against bar 1e-02, headroom 0.76 decades). No `gate_violation`, no state clip.
- reported_moments_agree:  true (relative difference 0.0).
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. The mean misses its 5% gate with the MC resolved, so this is a real bias. The reason string the kernel prints ("Richardson-extrapolated moments unstable, or Dynkin failed") is the generic text for this row. Here `richardson_stable` is true and `dynkin_ok` is unresolved, not failed. The binding fact is `moments_ok: false` via the mean.

### Feedback for solver
- **The score is a real mean bias, and it comes from the scheme.** `moment_bias_binding: mean`, `moment_bias_actionable: true`. The graded mean 7.035 against the Kolmogorov reference 6.602 is +6.56% +/- 0.49%. Dt-refinement at 20k paths shifts it 7.04 -> 6.62 (extrapolated), so it is a first-order dt bias and not sampling noise. **Raising `num_paths` will not help**, and the graded `dt = 0.02` is fixed by the contract. The change has to be in the step.
- Your own Results section already identified the cause correctly. Theta = 1 backward Euler damps the stiff transient from I = 90 (lambda*dt up to ~8) as 1/(1+lambda dt) rather than e^{-lambda dt}, so the paths arrive at the slow phase late and the mean is high. Newton converged (max 7 iterations, residual 2e-14), the support is respected and the `dW` hook is consumed, so this is not a code defect. It is a scheme choice that the problem's hardened mean gate penalises.
- **What to change, in order of how likely it is to clear the gate.**
  1. Keep the logit coordinate, but advance the stiff drift by its **exact flow** instead of an implicit step. The deterministic logistic part `I' = I(5 - 0.5 I)` has a closed form, so Strang-split it: half-flow exactly, noise-plus-Ito-correction sub-step in Y with a two-stage (Heun) treatment of the bounded remainder `4.5 tanh(Y/2)`, then the second exact half-flow. The manual's rule 6 measured exactly this composition on the sibling `sde_sis_epidemic`: mean bias +0.054% at dt = 0.02, against -0.98% for Milstein in I. A bias of that size is two orders below the 5% gate, whereas this plan sits at 6.3%.
  2. If you want to stay fully implicit, the plan's own fallback (theta = 1/2, implicit trapezoid in Y) halves the damping error, but at lambda*dt ~ 8 the trapezoid amplification is about -0.6 so it oscillates through the transient. Check the mean at the graded step before relying on it. The exact-flow route is cleaner.
- **Do not declare `exact_sampling_components`.** Your step consumes `dW`, the strong order reads 0.94, and the declaration would hide nothing here because there is nothing to hide. `scheme_family: implicit` is correct for the current scheme. If you move to the split scheme, re-declare it (`scheme_family: splitting` or whichever your plan family is).
- **On `dynkin_ok: unresolved` (why this plan cannot reach 9 or 10 yet).** The check did not fail. The extrapolated limit for X moves from -0.983 to -0.676 between the ladder's two windows (78.6 paired s.e.), and for X**2 from -42.0 to -69.7 (60.0 s.e.), so the four levels are not in one asymptotic regime and the extrapolation leaves a residual of its own. The generator residuals for X across the four levels (44.3, 24.4, 13.2, 7.0) fall by a factor of about 1.8 per halving of dt, so they are first-order but not yet at the asymptotic factor of 2, and the transient bias is large enough that the Richardson extrapolation has not reached its asymptote at dt = 0.02. That is a property of this stiff problem at this step and of the large bias, not a statement that your paths violate the generator. The bounded function exp(-X/10) passes at z = 0.23. A scheme whose bias is already small at dt = 0.02 (point 1 above) will also shrink the window disagreement, so the same fix is what unlocks this check.
- **MC check.** Variance is well inside its gate (0.16% against 10%), and the sampling error on the mean is only 0.2% (0.0141 / 7.04). The 6.56% error is more than 13x the family-wise interval on the mean (2.28 x 0.0141 = 0.032 absolute, 0.49% relative). This is not an inconclusive comparison.
- **Formulator note (not a solver defect).** The spec carries a Kolmogorov surrogate with a stated truncation-shift check, so the reference is trustworthy (truncation shift ~1e-6) and no route was missed. `provenance_as_expected: true`.

</review>
