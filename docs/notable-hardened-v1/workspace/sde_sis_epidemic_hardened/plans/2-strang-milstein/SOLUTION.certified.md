---
id: 2
plan_slug: strang-milstein
scheme: milstein-strang-exact-logistic
scheme_family: milstein
strategy: In the original coordinate I, Strang-split the exact logistic drift flow (half steps) around a scalar Milstein step of the pure-noise SDE dI = sigma I (N - I) dW.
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

Derived: a = beta N - mu - gamma = 5, f(I) = I (5 - 0.5 I); g(I) = 0.03 I (100 - I);
g'(I) = 0.03 (100 - 2I). Equilibrium I* = 10. Graded call: `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)`.

## Numerical Scheme

- **Method**: Strang splitting in I — exact logistic flow (dt/2), Milstein noise step (dt), exact logistic flow (dt/2).
- **dt**: 0.02 (use the given `dt`; Nt = max(1, round(T/dt)) = 25, dt = T/Nt)
- **num_paths**: 200000
- **seed**: 42
- **T**: 0.5
- **Milstein correction** (from problem_spec.json): `0.5 * g(X_n) * g'(X_n) * (dW**2 - dt) = 0.5 * sigma**2 * X_n*(N - X_n)*(N - 2*X_n) * (dW**2 - dt)`,
  evaluated at the state entering the noise sub-step.
- **Expected strong order**: 1.0 (Milstein noise sub-step on scalar noise; the splitting commutator error is a
  mean-zero O(dt^1.5) local term, so global strong order 1). This selects the spec's
  `expected_strong_order_milstein: 1.0`.
- **Expected weak order**: 1.0. Measured on the non-hardened twin of this problem with exactly this composition:
  mean bias -0.98% at dt = 0.02, -0.46% at 0.01, -0.22% at 0.005 — clean first order, inside the 5% mean gate.
- **Reference for scoring**: Kolmogorov solve (`verification.kolmogorov`, bounds [-25, 125], payoffs x and x**2). No closed-form moments.

### Sub-steps

- **A — exact logistic flow** of dI/dt = I (a - beta I), a = 5, beta = 0.5, over time h:

      I(h) = a I0 e^{a h} / (a + beta I0 (e^{a h} - 1))

  (equivalently, in odds form u = (N - I)/I: u(h) = 9 + (u0 - 9) e^{-5h}, I = N/(1+u)). Exact, so the stiff
  transient from I = 90 (|f'| = 85) carries no stability limit; it maps [0, N] into [0, N].
- **B — Milstein step** for dI = g(I) dW with the step's increment dW_n:

      I <- I + g(I) dW_n + 0.5 g(I) g'(I) (dW_n^2 - dt)

One step: A(dt/2), B(dt, dW_n), A(dt/2). Initial I = 90.

## Implementation Notes

- **Consume the supplied increments.** Signature `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.
  With `dW` given (shape `(num_paths, Nt)`, pre-scaled by sqrt(dt)) take Nt from its shape, dt = T/Nt, use
  `dW[:, n]` in sub-step B, draw nothing yourself. Without it: `np.random.default_rng(seed)`, one
  `(num_paths, Nt)` block. No component is sampled from a law; `exact_sampling_components` is not declared.
- **Domain preservation of the Milstein sub-step (argue it, then check it).** Viewed as a quadratic in w = dW,
  B's output I + g w + 0.5 g g' (w^2 - dt) has discriminant
  sigma^2 I^2 (N - I) [3I - N + sigma^2 dt (N - I)(N - 2I)^2], which is negative for I below ~27 at dt = 0.02,
  so the step **cannot go negative from the region near I* = 10 where the noise is large**; the mirror argument
  (I -> N - I) protects the upper boundary for I above ~73. In the middle band an escape needs a ~7-sigma
  increment. So at the contract step escapes should be zero; the solver must **count** out-of-[0, N] states
  after every B step and report the count in Results. Do **not** clip — the evaluator scans for clipping and
  the harness gates finiteness and [0, N]. If the count is ever nonzero, report it and the paths' states rather
  than silently repairing them.
- Note also that sub-step A maps any I in (0, N) back into (0, N) (and fixes 0), so a state that stays in range
  through B stays in range through the whole step.
- **Observables** (Dynkin; test functions X, X**2, exp(-X/10)): trapezoid path integral over step endpoints,
  returned as `path_integrals`.
- Return `terminal_paths` (shape (num_paths,)), `empirical_mean`, `empirical_variance` (ddof=1), `num_paths`,
  `dt`, `T`. numpy + stdlib only; no work at import.
- Expected outcome: passes both gates at the contract step with a first-order mean bias of about -1%; this is
  the original-coordinate cross-check for a logit-coordinate scheme, and its agreement with one is a
  cross-family check.

## Results

Run: `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)` (Nt = 25, dt = 0.02).

- Empirical mean: **6.558622**
- Empirical variance: **39.698409**
- Terminal range: [0.006306, 55.91]; every terminal state finite and inside [0, N] (0 violations).
- Formulator's recorded Kolmogorov surrogate (documentation only): mean 6.60172, variance 39.7989, so the mean is -0.65% and the variance -0.25% off it, inside the 5% / 10% gates and consistent with the expected first-order mean bias.
- **Domain escapes in the Milstein sub-step: 14 out-of-[0, N] states, all from 1 path out of 200000.** At step 1 that path sat near I = 60 (the middle band the plan said needs ~7 sigma to escape) and drew dW = -5.22 sqrt(dt); the Milstein output was -4.99. No clipping was applied. The exact logistic flow of a negative state stays negative, so the path stayed outside (0, N) for steps 2-14 (reaching -1.8e8 at step 13), then re-entered through an overshoot and was flowed back inside by the exact drift flow before T. Its terminal state is in range and finite, so the harness gate passes, but this one path's trajectory is not a valid sample of the SDE; its effect on the mean/variance is of order 1/200000 of one outlier. The plan's "zero escapes at the contract step" expectation was therefore wrong by one path (a ~5.2 sigma draw among 5e6 normals), and the discriminant argument covered only the lower and upper bands.
- Hooks confirmed: explicit `dW` (dt taken as T/dW.shape[1]) and a one-entry `observables` dict both run. The return dict also carries `out_of_domain_count` and `out_of_domain_paths`.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: surrogate
estimated_rel_error: 6.528e-03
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
invariant_max_drift: 1.746e-03
invariant_worst_headroom: 0.7580
mean_rel_err: 6.528e-03
variance_rel_err: 2.524e-03
moment_bias_binding: mean
moment_bias_frac_tol: 0.2239
moment_bias_actionable: true
order_check: true
mc_se_rel: 5.104e-03
resolved: true
dynkin_z: 0.0876
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 01bc8543854e8a410a8912594d9026603dd135aa32389c5f78fe0a50b1398584
solve_time_s: 0.2570
wall_time_s: 20.6500
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              surrogate  (reference route: kolmogorov; moment ODE attempted first and does not close; truncation guard passed, shift 9.9e-7 in the mean and 5.2e-7 in the variance on bounds [-25, 125] widened to [-62.5, 162.5])
- reference:               mean 6.601720, variance 39.798875 (Tier A', trust guard clean)
- mean_rel_err:            6.53e-03 +/- 2.0 x 2.13e-03 (empirical 6.558622, se 0.014089; tolerance 5e-2). Resolved against the reference.
- variance_rel_err:        2.52e-03 +/- 2.0 x 5.09e-03 (empirical 39.698409, se 0.202633; tolerance 1e-1). Resolved.
- mc_se_rel:               5.10e-03   resolved: true (CI half-width bar 0.05 against a measured relative width of 0.0102 at 200000 paths)
- functional_rel_error:    not applicable. The spec declares no gated functional, so `functionals_ok` is unavailable and the moments are the accuracy claim.
- moment_bias:             the graded step's mean bias is 1.12% (extrapolated 6.6339 against 6.5597 graded), which is 22.4% of the 5% tolerance and is real at 20 standard errors. The variance bias is 0.42% (4.2% of tolerance). The mean binds. Both are report-only.
- observed_order:          strong 1.061 +/- 0.013 (expected 1.0, one-sided band, median-based 1.081). The Milstein claim is borne out; the declared `milstein` family is the right one and the correction has the correct sign.
- weak_order:              1.149 (tanh), 1.123 (x), 1.611 (x**2, noisier, se 0.042). Diagnostic only and none is out of band.
- strong_rel_err:          0.0722 +/- 6.1e-04 at dt0. The reverse-triangle bound is 0.0836 and no `strong_rel_err_max` is declared, so it is not gated.
- dynkin:                  ok. z = +0.088, -0.073 and -0.068 on X, X**2 and exp(-X/10) against a family-wise bar of 2.43. One seed, `dynkin_replicated: false`, and the plan was not marginal (|z - bar| = 2.34, outside the 0.7 margin), so one seed settled it. The extrapolation orders were 1.95, 1.92 and 1.10, all measured.
- terminal_law:            not declared
- shape:                   skewness 1.659 +/- 0.009, excess kurtosis 3.211 +/- 0.057. These match the spec's recorded values (~1.67 and ~3.3).
- constraints:             finite: pass; support [0, 100]: pass (0 terminal violations); estimator_stability (non-gate): pass, drift 1.75e-03 against bar 1e-2, headroom 0.76 decades
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. A surrogate reference passed its trust guard and the moments match it. The certification tier is A' and `gates_clean` is true.

Skip vocabulary: `cross_plan_agreement`, `cross_check_ok` and `functionals_ok` are `unavailable` because no sibling plan was run in this pass and the spec declares no ordering or gated functional. None of these counts for or against the plan. The accuracy-seed study was `not_run` (`accuracy_seeds` is 0).

### Feedback for solver
- None is required for the score. The notes below are findings the kernel did not score.
- **One path leaves the domain inside the Milstein sub-step.** `solve_sde` counts 14 out-of-[0, N] states from a single path at the graded seed. `SOLUTION.md` reports this honestly and does not clip. The kernel's `support` gate reads only the terminal state, and that path re-enters before T, so the gate cannot see it. The count is not scored, but the discriminant argument in the plan covers only the lower and upper bands. Milstein is a quadratic in dW. In the middle band the minimum of that quadratic goes negative once |dW| is about 5 sqrt(dt), so the failure is a tail event and not a bug. A 5-sigma draw happens about once in 5e6 normals, and this run has 5e6 of them (200000 paths x 25 steps).
- If you wish to remove the escape without clipping, the logit-coordinate noise step is the scheme-level fix (`sde_manual.md` rule 6). It maps the boundaries to +/-infinity and its noise is additive. The plan's own stated reason for staying in I is the cross-family check, which is legitimate. The cost of staying in I is the mean bias below.
- **The mean bias is first order and is the binding moment error.** It is -1.12% at the graded dt = 0.02 (22% of the tolerance) and it halves as dt halves, which is the signature of Milstein in I. It is inside the 5% gate with 4.5x headroom, so this is not a defect. `moment_bias_actionable: true` means a smaller dt, or the transform-then-split composition in `sde_manual.md` rule 6, would remove it. The manual's own measurement shows an 18x reduction there. The plan is held to the contract dt, so only the second option applies.
- The reported and recomputed moments agree to 0.0 relative difference (`ddof=1` is correct), `dW` is consumed exactly with `Nt = dW.shape[1]` and `dt = T/Nt`, and there is no state clip. Nothing else needs changing.

</review>
