---
id: 2
plan_slug: strang-milstein-in-i
scheme: milstein-strang-split
scheme_family: milstein
strategy: Strang-split the stiff logistic drift (exact flow over two half steps) around a scalar Milstein step of the pure diffusion dI = sigma I (N - I) dW, all in the original I coordinate.
---

## SDE Reference

Ito SDE (state I, written X in the spec):

    dI = I [ (beta N - mu - gamma) - beta I ] dt + sigma I (N - I) dW,     I(0) = 90,   t in [0, 0.5]

| parameter | value |
|---|---|
| X_0 = I(0) | 90.0 |
| N | 100.0 |
| beta | 0.5 |
| mu | 20.0 |
| gamma | 25.0 |
| sigma | 0.03 |
| T | 0.5 |

Derived: `a = beta*N - mu - gamma = 5`, endemic level `a/beta = 10`, `mu + gamma = 45`.

- drift `f(I) = I*(a - beta*I)`
- diffusion `g(I) = sigma*I*(N - I)`, `g'(I) = sigma*(N - 2I)`
- the exact process stays in the open interval (0, N); the harness gates every terminal state finite and in [0, N].

## Numerical Scheme

- **Method**: Strang splitting with a Milstein diffusion sub-step. Per step of length `h = dt`:
  1. **Half logistic flow, exact** (h/2): `I <- a I / (beta I + (a - beta I) e^{-a h/2})`.
  2. **Diffusion, Milstein** (h): `I <- I + g(I) dW_n + 0.5 g(I) g'(I) (dW_n^2 - h)`, with g, g' evaluated at the pre-update I.
  3. **Half logistic flow, exact** (h/2) again.
- **dt**: 0.02 (contract step; `Nt = max(1, round(T/dt))`, `dt = T/Nt` -> 25 steps)
- **num_paths**: 100000 for development (spec `evaluation_thresholds.num_paths`); the graded call is `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)`
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 0.5
- **Milstein correction** (from problem_spec.json): `0.5 * g(X_n) * g'(X_n) * (dW**2 - dt) = 0.5 * sigma**2 * X_n*(N - X_n)*(N - 2*X_n) * (dW**2 - dt)`, applied to the diffusion sub-step's input state.
- **Expected strong order**: 1.0 (spec `expected_strong_order_milstein`; the kernel holds a `milstein` plan to this floor)
- **Expected weak order**: 1.0
- **Reference for scoring**: Kolmogorov solve (`verification.kolmogorov`), E[I(0.5)] = 6.60172, Var[I(0.5)] = 39.7989. Dynkin check on `X`, `X**2`, `tanh(X/10)` also available.

## Implementation Notes

- **Hooks (required by the evaluator)**: accept `dW=None` (pre-scaled increments, shape `(num_paths, Nt)`; when given take `Nt = dW.shape[1]`, `dt = T/Nt`, and draw no randomness of your own) and `observables=None` (trapezoidal path integral of each `phi(I)` over each full step). The Milstein sub-step consumes `dW[:, n]` exactly once per step. Do not declare `exact_sampling_components` — every component is stepped with the supplied increments.
- **Exact logistic flow, cancellation-free**: `D = beta*I + (a - beta*I)*E`, `E = exp(-a*h/2)`, `I_new = a*I/D`. D > 0 for all I in (0, N) since a > 0, and the flow maps (0, N) into (0, N). Precompute E once.
- **Stiffness**: f'(90) = -85 makes plain EM unstable at dt = 0.02 (|f'| dt = 1.7); the exact half-flows remove that entirely — the only explicit stage is the diffusion.
- **Domain of the Milstein sub-step**: near the boundaries the step is GBM-like with effective volatility `sigma*N = 3`, and the Milstein quadratic `1 + s w + 0.5 s^2 (w^2 - h)` with `s = 3` has minimum `0.5(1 - s^2 h) = 0.41 > 0`, so it cannot cross 0 (or, by the symmetry `I -> N - I` of g, N). In the interior an exit needs a ~5.6-sigma increment (e.g. starting from the post-half-flow state I ~ 65 on step 1), which is ~1e-8 per draw. **Do not clip.** Count exits; if any path leaves (0, N), redo that path's diffusion sub-step in the logit coordinate `Y = log(I/(N-I))`: `Y <- Y + 0.5 sigma^2 N^2 tanh(Y/2) h + sigma N dW_n` (same dW), map back with `I = N/(1+exp(-Y))`, and report the count in Results. Expected count at the graded call: 0.
- **Known bias**: measured on this problem, this exact composition carries a mean bias of about -0.98% at dt = 0.02 (halving with dt: -0.46% at 0.01), well inside the 5% mean gate; variance sits within ~1% of the reference. The bias is first order in dt and is the Milstein-in-I noise sub-step's, not the splitting's.
- Vectorise over paths; loop only over the 25 steps. Return `terminal_paths` (shape `(num_paths,)`), `empirical_mean`, `empirical_variance` (ddof=1), plus `num_paths`, `dt`, `T`, and `path_integrals` when observables are passed. No work at import time.

## Results

Graded call `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)` (25 steps):

- Empirical mean: 6.558610 (reference 6.60172, -0.65%)
- Empirical variance: 39.698513 (reference 39.7989, -0.25%)
- Domain exits handled by the logit fallback: 1 of 200000 paths (no clipping); terminal range [0.0063, 55.91], all finite and inside (0, 100)
- `dW` and `observables` hooks verified

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: surrogate
estimated_rel_error: 7.235e-03
error_is_estimate: true
observed_order: 1.0611
observed_order_se: 0.0131
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0722
strong_rel_err_se: 6.123e-04
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 2.750e-03
invariant_worst_headroom: 0.5607
mean_rel_err: 7.235e-03
variance_rel_err: 2.777e-03
moment_bias_binding: mean
moment_bias_frac_tol: 0.2239
moment_bias_actionable: true
order_check: true
mc_se_rel: 7.273e-03
resolved: true
dynkin_z: 1.1566
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 1afebdedb1efb3bc67ea7c503ee0650f0b55778c54c12e4d26aee6bf18434904
solve_time_s: 0.1730
wall_time_s: 10.5600
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              surrogate  (reference route: kolmogorov; moment ODE attempted and did not close; truncation guard passed, shift ~3e-7)
- mean_rel_err:            0.00724 +/- 2.0 x 0.0199 (se in absolute units; tol 0.05) -- resolved, passes
- variance_rel_err:        0.00278 +/- 2.0 x 0.289 (se in absolute units; tol 0.10) -- resolved, passes
- mc_se_rel:               0.00727   resolved: true
- functional_rel_error:    not declared by the spec (functionals_ok: unavailable); moment errors are the accuracy claim
- observed_order:          1.061 +/- 0.013 (expected 1.0, one-sided below the declared floor); weak order 1.149 (in band)
- weak_order:              1.15 (x: 1.12, tanh: 1.15, x2: 1.61 noisy), not out of band
- dynkin:                  ok, z = 1.16 against family-wise bar 2.43 (single seed; not replicated because |z - bar| = 1.27 is outside the 0.7 margin, so the verdict is not seed-sensitive)
- terminal_law:            not declared
- shape:                   skewness 1.670 +/- 0.013, excess kurtosis 3.289 +/- 0.086
- constraints:             estimator_stability true (drift 2.75e-3 vs bar 1e-2, headroom 0.56 decades), finite true, support true; no gate violation
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric -- a surrogate reference passed its trust guard and the moments match it (Tier A')

Skips: cross_plan_agreement is `unavailable` (the sibling comparison on record is stale, since a solver.py changed). It never counts against the plan. For information, plan 1 vs this plan agreed within tolerance on mean (1.1% shared seed, 1.7% independent) and variance (2.0%, 1.8%). That corroborates and certifies nothing.

Scheme check: SOLUTION.md claims Strang splitting with exact logistic half-flows around a Milstein step in I, and solver.py implements exactly that. The Milstein term uses the pre-update state and consumes dW[:, n] once per step. Nothing is smuggled in and nothing is clipped, so no cap applies. The measured strong order of 1.06 confirms the correction is correct, since a broken Milstein would read about 0.5.

Bias: the Richardson check puts the graded-step mean bias at 1.12% of the mean, which is 0.22 of the 5% tolerance (`moment_bias_actionable: true`). The graded variance bias is 0.42%, which is 0.04 of its tolerance. The mean error at the graded call is 0.72% with se 0.30%. The error is dominated by the dt bias of Milstein-in-I and not by sampling. More paths would not reduce it.

### Feedback for solver
- None required for the score. Optional, to widen the margin on the binding mean: the residual bias is first order in dt and comes from the Milstein sub-step in the I coordinate. `sde_manual.md` rule 6 measured this exact composition at -0.98% mean bias at dt = 0.02. Taking the noise sub-step in the logit coordinate Y = log(I/(N-I)) with a Heun stage on the bounded drift term 0.5 sigma^2 N^2 tanh(Y/2) cut that bias to +0.05%, with no domain fallback needed. This is a refinement and not a defect.
- Your Results section reports 1 domain exit handled by the logit fallback. The kernel's graded run did not report a gate violation. The fallback is defensible and not a clip.

</review>
