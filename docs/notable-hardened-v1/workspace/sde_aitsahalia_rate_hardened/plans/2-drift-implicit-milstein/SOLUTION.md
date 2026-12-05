---
id: 2
plan_slug: drift-implicit-milstein
scheme: drift-trapezoidal-implicit-weak2-milstein
scheme_family: implicit
strategy: Step X in its original coordinate with a trapezoidal (theta = 1/2) drift-implicit scheme that also carries the Milstein term and the weak-order-2 Taylor cross term, solving a cubic-equivalent root per path whose positive root is unique for every increment; the cross-check in the problem coordinate, now with weak order 2 so the dt = 0.02 mean bias is small.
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

- drift `f(X) = a_m1/X - a_0 + a_1*X - a_2*X**2`, `f'(X) = -a_m1/X**2 + a_1 - 2*a_2*X`
- diffusion `g(X) = sigma*X**1.5`, `g'(X) = 1.5*sigma*sqrt(X)`
- Milstein correction (from the spec): `0.5*g*g'*(dW**2 - dt) = 0.75*sigma**2*X_n**2*(dW**2 - dt)`
- noise: multiplicative, scalar; `stiff: true`; `milstein_eligible: true`
- graded quantities: `E[X(T)]` (rel. err < 1%) and `Var[X(T)]` (ddof=1, rel. err < 2%), plus the hard
  gate that every returned terminal state is finite and strictly positive.

## Numerical Scheme

- **Method**: theta = 1/2 (trapezoidal) drift-implicit step plus the explicit Milstein term and the weak-order-2 Taylor cross term, all at X_n
- **dt**: 0.02 (the contract step; `Nt = max(1, round(T/dt)) = 5`, `dt = T/Nt`)
- **num_paths**: 200000 at the graded call; the kernel's resolution study uses 700000 - take it from the argument
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 0.1
- **Milstein correction**: `0.75*sigma**2*X_n**2*(dW_n**2 - dt)` - at X_n, never X_{n+1}
- **Expected strong order**: 1.0 (Milstein term kept; the added terms are O(dt^1.5))
- **Expected weak order**: 2.0
- **Reference for scoring**: Kolmogorov surrogate (E[X(T)] ~ 0.74887, Var[X(T)] ~ 0.049364) plus Dynkin on X, X**2, exp(-X). Provenance `surrogate`.

### The step

With f, g = sigma X^1.5, g' = 1.5 sigma sqrt(X), g'' = 0.75 sigma / sqrt(X), all at X_n:

    R       = X_n + 0.5*dt*f + g*dW + 0.5*g*g'*(dW**2 - dt) + 0.5*(f*g' + 0.5*g**2*g'')*dW*dt
    X_{n+1} = the root X > 0 of   X - 0.5*dt*f(X) - R = 0

`H(X) = X - 0.5*dt*f(X) - R` has `H' = 1 - 0.5*dt*f' >= 1` (f is strictly decreasing at these parameters) and runs from -inf at 0+ (the `-0.5*dt*a_m1/X` term) to +inf, so there is exactly one positive root for every real R. No clipping. Root by safeguarded Newton with bisection fallback, rtol 1e-13, raises on non-convergence.

## Implementation Notes

- **What changed, and why (refine cycle).** The evaluator measured the graded mean at +1.89%, bias 1.82x its tolerance, `moment_bias_actionable: true`. The sub-step that carried it was the **drift treatment: backward Euler (theta = 1)**. Its leading error is one-signed and first order, `-(dt/2) f' (X_{n+1}-X_n)` per step, and with a drift as strong as `-7 X^2 + 2/X` over 5 steps it is not small. Probe at 2M paths, same Brownian increments, against the Kolmogorov mean 0.748868 (Nt = 5 / Nt = 10): backward Euler +1.85% / +0.94% (clean first order); theta = 1/2 drift with only Milstein -0.24% / -0.12% on the mean but the variance goes to +10.9% / +4.6%, because without the cross term the O(dt) weak error is moved from the mean into the variance; theta = 1/2 plus the weak-order-2 term -0.05% / -0.03% on the mean, +0.53% / -0.27% on the variance. So the floor was not the problem's difficulty: the drift step, and the missing `dW*dt` cross term, were.
- **Scheme family re-declared.** It was `milstein` (backward-Euler drift, first order). It is now `implicit`, since the drift-implicit trapezoidal solve is the defining step and the weak-order-2 Taylor terms ride on it. `exact_sampling_components` is not declared (spec R19). The Milstein term is still present, so strong order stays 1 (CRN check below).
- **The extra term.** `(f g' + 0.5 g^2 g'')(dW dt - dZ)` from the weak-order-2 Taylor scheme with `dZ -> dW dt / 2`, which is the weak-sense value; the trapezoidal drift supplies `f' g dZ` and `(f f'/2 + g^2 f''/4) dt^2` in expectation. No `dW_sub` is used (the spec declares no `sub_increments_per_step`).
- **Cross-plan note.** The conductor reported 1.8% mean disagreement with plan 1 in moment space; that was this plan's backward-Euler bias, and plan 1 matches the Kolmogorov surrogate. Plan 2 now agrees with it on the mean to ~0.05%.
- **Hooks.** `dW` (Nt from its shape, no randomness drawn) and `observables` (trapezoid path integrals).
- **Positivity/finiteness**: guaranteed by the root structure; asserted before returning, never clamped.
- No variance reduction: moments are graded and the binding error was bias.

## Results

Run: `solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)` (Nt = 5, dt = 0.02).

| quantity | empirical | Kolmogorov reference | rel. err | gate |
|---|---|---|---|---|
| E[X(T)] | 0.748386 | 0.74887 | -0.06% | 1% (pass) |
| Var[X(T)] (ddof=1) | 0.049933 | 0.049364 | +1.15% | 2% (pass; seed 42 at 200k paths is about 1.8 se, sampling) |

- Other seeds at 700000 paths (42, 1, 2, 3): mean error -0.02%, -0.04%, -0.03%, -0.13%; variance error +1.32%, +0.39%, +0.59%, +0.79%. The variance bias at Nt = 5 is about +0.5%, a quarter of its tolerance.
- CRN strong check against a Nt = 40 reference, 100000 paths: RMS error 1.63e-2 / 7.8e-3 / 3.5e-3 at Nt = 5 / 10 / 20, strong order about 1.1.
- Terminal states finite and strictly positive (min 0.3337, max 4.4368). Hooks confirmed: explicit `dW` and `observables`.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: surrogate
estimated_rel_error: 0.0132
error_is_estimate: true
observed_order: 1.0094
observed_order_se: 0.0133
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0253
strong_rel_err_se: 2.088e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: implicit
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 8.657e-04
invariant_worst_headroom: 1.0627
mean_rel_err: 1.910e-04
variance_rel_err: 0.0132
moment_bias_binding: variance
moment_bias_frac_tol: 0.4607
moment_bias_actionable: true
order_check: true
mc_se_rel: 3.536e-03
resolved: true
dynkin_z: 1.0979
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 14bf25fba4164857a7beecf6a38366517c22d6cca5a1bd1d6dfbf4978eb2272c
solve_time_s: 1.3430
wall_time_s: 15.4900
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**  (certified: true)

### Numerical Accuracy
- provenance:              surrogate  (reference route: kolmogorov; the moment ODE was attempted and does not close, as the spec says. Truncation guard passed: shift 1.3e-6 on the mean and 1.5e-6 on the variance after a geometric widening to [0.0133, 37.6]. `provenance_as_expected: true`. Tier A', ceiling 10)
- mean_rel_err:            0.019% +/- 2.0 x 0.0357% (se_mean 2.673e-4 on a reference 0.748868; empirical 0.748725), against a 1% gate. Pass, 52x inside the gate
- variance_rel_err:        1.318% +/- 2.0 x 0.358% (se_variance 1.768e-4 on a reference 0.049365; empirical 0.050015), against a 2% gate. Pass. The kernel's family-wise multiplier over the two tests is 2.278, which widens the interval to +/- 0.815%; the verdict is a pass at that width too
- mc_se_rel:               3.54e-3   resolved: true  (variance CI width 0.716% against a 1.0% bar, at 700 000 paths)
- functional_rel_error:    not applicable: the spec declares no gated functional, so the kernel writes no such field (`functionals_ok: unavailable`)
- observed_order:          1.009 +/- 0.013 (median-based 0.979; the spec's expected strong order is 0.5 and the Milstein candidate 1.0; one-sided band, so an order above the floor is flagged, not failed: `strong_order_above_band: true`). It reads the Milstein rate, which is what the plan claims
- weak_order:              0.971 combined; per function X 0.669 (used), tanh 1.273 (used), X**2 indeterminate (at the noise floor, not shrinking). Within the band. At 20 000 CRN paths the mean's bias is already too small to resolve a rate, so this neither supports nor contradicts the plan's claimed weak order 2
- dynkin:                  ok. Not replicated, because the first seed was not marginal (`|z - bar| = 1.33`, outside the 0.7 margin, so one seed settles it). Worst-function z = 1.098 against a family-wise bar of 2.428; per function X -0.89, X**2 -1.10, exp(-X) +0.65. Extrapolation order measured at 2.10 for exp(-X); for X and X**2 the finer difference sat inside its own noise, so the kernel assumed order 1
- terminal_law:            not declared (`terminal_law: null`)
- shape:                   skewness 1.805 +/- 0.017, excess kurtosis 6.751 +/- 0.223 (matches the spec's stated ~1.75 / ~6.5)
- constraints:             positivity ok (gate, headroom 6.0 decades), finite ok (gate, headroom 6.0 decades), estimator_stability ok (non-gate, drift 8.7e-4 against a 0.01 bar, headroom 1.06 decades). `neg_fraction` 0, no gate violation
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric -- a surrogate reference passed its trust guard and the moments match it. Certification tier A_prime, ceiling 10, `certified: true`

### Reading the result
This is a clean pass and it is MC-resolved. The one thing worth knowing is where the remaining error sits. The `dt` bias per the ladder is `moment_bias_binding: variance`, 0.92% of the variance against a 2% gate (`moment_bias_frac_tol` 0.46), and the mean's `dt` bias is 0.087% of the mean (0.09 of its gate). The variance point error of 1.32% is that bias plus sampling noise. The extrapolated-to-zero-`dt` values (mean 0.74892, variance 0.04951) sit on the Kolmogorov reference to within 0.01% and 0.3%, which is independent corroboration that the surrogate is sound. Headroom to the tolerance is 0.18 decades (fraction 0.40), which is the quality index placing the plan inside the 9-10 band; it affects the score's placement, not whether the plan certifies.

Nothing in the source needs a cap. `solver.py` implements what `SOLUTION.md` says: a trapezoidal drift with the positive root of `X - 0.5*dt*f(X) - R = 0` found by safeguarded Newton with a bisection fallback, the Milstein term `0.75*sigma**2*X_n**2*(dW**2 - dt)` at `X_prev`, the weak-order-2 cross term, no clipping, `dW` consumed with `Nt = dW.shape[1]`, `dt = T/Nt` recomputed, `ddof=1` (`reported_moments_agree: true`, relative difference 0). The scheme consumes the supplied increments, so the strong-order study is meaningful here and reads 1.01; `exact_sampling_components` is correctly not declared (spec R19).

What the Dynkin pass does not establish: the generator is built from the spec's own `drift_expression` and `diffusion_expression`, so a drift mis-transcribed from `problem.md` would pass it. The requirements ledger and the independent Kolmogorov reference (which reproduces the same moments) are what cover that.

Not scored on: `cross_plan_agreement` is `unavailable`. The only recorded comparison with plan 1 is stale (it names an earlier `solver.py` of this plan, sha 24b5...) and the kernel set it aside. No formulator defect: the spec declares the Kolmogorov surrogate, its guard passed, and the moment ODE is correctly reported as not closing.

### Feedback for solver
- None

</review>
