---
id: 2
plan_slug: milstein-cv
scheme: milstein
scheme_family: milstein
strategy: Scalar Milstein on X with M = 4 bridge-filled substeps per graded step and exact summation for V; the hinge is the direct pathwise payoff average with a regression control variate on X(1), V(1), X(1)V(1), V(1)^2 and X(1)V(1)^2, all of whose means are exact.
---

## SDE Reference

State `(X, V)`, one Brownian channel, `t in [0, T]`, `T = 1`:

```
dX = mu X dt + sigma(t) X dW,      X(0) = 1
dV = sigma(t)^2 dt,                V(0) = 0
```

- `mu = 0.03`, `K = 1.15`, `vstar = 0.22`.
- `sigma(t)^2 = s_k = u_k + 0.10 * theta_k` on quarter `k = 1..4`: `[0, 1/4), [1/4, 1/2), [1/2, 3/4), [3/4, 1]`.
- The eight latents `u_1..u_4, theta_1..theta_4` are mutually independent, independent of `W`, drawn **once per path before the path starts**.
- Regime: `u_j = 0.0100 + 0.0055 j`, `j = 0..63`, `P(u_k = u_j) = w_j / sum_i w_i`, `w_j = 2 + (j*j mod 23)` (first sixteen: 2, 3, 6, 11, 18, 4, 15, 5, 20, 14, 10, 8, 8, 10, 14, 20).
- Idiosyncratic: density `f(theta) = 10 theta (1 - theta^2)^4` on (0,1), CDF `F = 1 - (1 - theta^2)^5`, inverse `theta = sqrt(1 - (1 - U)^(1/5))`. Moments `E[theta^n] = 120 / prod_{i=1..5} (n/2 + i)`; `E[theta] = 0.369408369...`, `E[theta^2] = 1/6`.
- Ranges: every `s_k` in `[0.0100, 0.4565]`, hence `V(1)` in the same interval.
- Quantity of interest: `hinge = E[ 1{V(1) >= 0.22} * (X(1) - 1.15)^+ ]`, gated at 8% relative.
- Exact terminal moments (from `analytic_moments.values_at_T`): `E[X(1)] = 1.030454533953517`, `Var X(1) = 0.26969993491033`, `E[V(1)] = 0.22499484928651597`, `Var V(1) = 0.0026771226189843734`.
- Graded call: `solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)`, then again at `num_paths=100000`. Moment gates: variance rel. err < 6%, mean rel. err < 2%, each column.
- Milstein (from the spec): `g = sigma(t) X`, `dg/dX = sigma(t)`, correction `0.5 * sigma(t)^2 * X_n * (dW^2 - h)` on X, none on V. One noise channel, so no Lévy area is needed.

## Numerical Scheme

- **Method**: Milstein on X, exact summation on V.
  - **Latents first.** From `rng = np.random.default_rng(seed)`, draw `idx = rng.choice(64, size=(num_paths, 4), p=w/w.sum())` and theta uniforms of shape `(num_paths, 4)` (inverse CDF) **before anything else**; only then, if `dW is None`, draw `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
  - **Substeps, fixed count.** For each graded step `n`, split into `M = 4` substeps of `h = dt/M` with a Brownian bridge that consumes the supplied increment exactly:

    ```python
    Z = sqrt(h) * rng.standard_normal((num_paths, M))
    sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n+1] / M     # rows sum to dW[:, n]
    ```

    Use a **fixed `M`**, never `M = ceil(dt / H_MAX)`: pinning `h` makes the error independent of the graded `dt` and kills the order ladder.
  - **Milstein substep** with the path's current quarter variance `s` (`sq = sqrt(s)`): `X <- X + mu X h + sq X d + 0.5 s X (d^2 - h)`, using the pre-step `X` in every term.
  - **V**: `V += s * h` per substep (exact). At `dt = 0.01` and its halvings every quarter boundary is a grid point; if a step ever straddles one, use the time-weighted variance on each side for V and split the X substep at the boundary.
  - **Hinge**: `p_i = 1{V_i >= vstar} * max(X_i - K, 0)` from the returned paths, corrected by a regression control variate on `C = [X, V, X V, V^2, X V^2]` with exact means
    - `E[X(1)] = e^mu`, `E[V] = mean_Y`, `E[V^2] = variance_Y + mean_Y^2` (from `analytic_moments`),
    - `E[X V] = e^mu E[V]`, `E[X V^2] = e^mu E[V^2]` — exact because `E[X(1) | latents] = e^mu` and V is a function of the latents only.

    Estimator `mean(p - (C - E[C]) beta)`, `beta` from least squares on the full sample; `functional_se["hinge"] = std(residual, ddof=1)/sqrt(num_paths)`. Note the CV means are exact for the *true* process; Milstein's own weak bias in `E[X]` is O(h) and ~1e-4 relative at `M = 4`, far below the sampling error.
- **dt**: the graded `dt` from the call (do not hardcode). `Nt = max(1, round(T/dt))`, `dt = T/Nt`; if `dW` is given, `Nt = dW.shape[1]`, `dt = T/Nt`.
- **Internal substeps**: `M = 4` per graded step (`h = 0.0025` at the graded `dt`). Plan-time sizing (scratch, CRN against the exact log-step on a shared Brownian path, 200 000 paths): hinge bias relative to the exact step −3.8e-4 / −1.9e-4 / −9.8e-5 / −5.1e-5 at `M = 1 / 2 / 4 / 8` (clean first order), and `Var X(1)` bias −7.2e-4 / −3.6e-4 / −1.8e-4 / −9.0e-5. At `M = 4` both are ~50x below the hinge's sampling error (rel. SE ≈ 5e-3 before the CV) and ~300x inside the 6% variance gate. The solver must confirm by running `M = 4, 8, 16` and recording that the graded moments and hinge move by less than a small fraction of their gates; raise `M` only if they do not.
- **num_paths**: 400000 (graded; also called at 100000). **seed**: 42.
- **T**: 1.0
- **Expected strong order**: 1.0 (`expected_strong_order_milstein: 1.0` in the spec; measured RMS strong error at plan time 6.8e-4 / 3.4e-4 / 1.7e-4 / 8.4e-5 at `M = 1 / 2 / 4 / 8`, order 1.00). V's CRN differences are exactly zero (latents identical across levels) and are excused automatically.
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`provenance: analytic`) for both columns; Dynkin on the three declared space-time-harmonic test functions. The hinge has no closed form and `verification.functional_reference` is documentary (the kernel does not read it), so the graded functional error is the ladder's dt bias plus the self-reported `functional_se`.

## Implementation Notes

- **This plan is the pathwise cross-check.** It never uses the conditional Black-Scholes formula or a normal-CDF approximation: the hinge is averaged directly over simulated `(X(1), V(1))`. Agreement with a conditional-MC estimate is therefore a genuine independent check of that estimator's formula.
- **Expected accuracy**: sampling-limited. Pre-CV rel. SE ≈ 5.3e-3 at 400 000 paths; the control variate on `X` and its products with `V` should cut that by a modest factor (the payoff is strongly correlated with `X` on high-`V` paths). Report the CV-corrected value as `hinge` and the raw average as `hinge_raw`.
- **CRN discipline**: latents first, shapes depending only on `num_paths`, identical whether or not `dW` is supplied. The bridge normals `Z` are drawn after the latents and after `dW` (when it is drawn), per graded step.
- **Positivity**: `1 + sq d + 0.5 s (d^2 - h) + mu h = 0.5 (1 + sq d)^2 + 0.5 - 0.5 s h + mu h > 0` for `s h < 1`, so the Milstein factor never goes negative; no guard is needed (do not add a clip that would bias the moments).
- **Outputs**: `terminal_paths` shape `(num_paths, 2)`, columns `(X, V)`; `empirical_mean` / `empirical_variance` (ddof=1) per column; `functionals = {"hinge": ..., "hinge_raw": ...}`; `functional_se = {"hinge": ...}`.
- **Observables (Dynkin)**: accumulate `∫ phi(state) ds` with the trapezoid rule on the graded grid (substep-level accumulation is also fine), `phi` evaluated on the `(num_paths, 2)` array `[X, V]`; return as `path_integrals`.
- **Two path counts**: the hinge is an average over `num_paths` sampled paths, so it differs between the 400k and 100k calls and agrees within sampling noise.
- **Cost**: 400 Milstein substeps x 400 000 paths plus 1.6e8 bridge normals — a few seconds; the kernel's `dt/4` level is 4x that.

## Results

Run: `solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)`, 3.4 s (M = 4 bridge substeps per graded step).

| Quantity | Empirical | Exact | Rel. err |
|---|---|---|---|
| mean X(1) | 1.030627 | 1.030455 | 1.7e-4 |
| var X(1) | 0.269790 | 0.269700 | 3.3e-4 |
| mean V(1) | 0.224967 | 0.224995 | 1.2e-4 |
| var V(1) | 0.002670 | 0.002677 | 2.5e-3 |

Hinge (400 000 paths): CV-corrected **0.088537 +/- 0.000246** (functional_se), raw 0.088682 +/- 0.000470 (CV cuts the SE by 1.9x). Documentary reference 0.0889207 (CV estimate 0.4% below, 1.6 se). At `num_paths=100000`: 0.088528 +/- 0.000494 — a genuine, different MC estimate.

Substep check (200 000 paths, seed 42, M = 4 / 8 / 16): hinge 0.089123 / 0.089127 / 0.089129, mean X 1.030790 / 1.030790 / 1.030791, var X 0.270665 / 0.270688 / 0.270699. Moving M changes the hinge by 6e-6 (0.007%, ~2% of its SE) and var X by 1.3e-4 relative, so M = 4 is retained.

Hooks confirmed: explicit `dW` (100 and 200 steps) gives `dt = T / dW.shape[1]`; `observables` returns `path_integrals` of shape `(num_paths,)`; a non-aligned `dt = 0.03` (steps straddling quarter boundaries) keeps V(1) inside [0.0100, 0.4565]. No `dW_sub` (spec declares no `sub_increments_per_step`).

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 2.538e-03
error_is_estimate: false
observed_order: 0.9907
observed_order_se: 0.0127
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 2.154e-04
strong_rel_err_se: 1.683e-06
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 1.655e-03
invariant_worst_headroom: 0.7811
reference_outcome: validated
mean_rel_err: 1.670e-04
variance_rel_err: 2.538e-03
functional_name: hinge
functional_rel_tol: 0.0800
functional_rel_error: 2.811e-03
functional_bias_rel: 2.733e-05
functional_se_rel: 2.784e-03
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 2.384e-03
moment_bias_actionable: false
accuracy_seeds: 16
accuracy_seed_median_rel_error: 2.640e-03
accuracy_seed_median_se_rel: 8.527e-04
accuracy_refined_num_paths: 800000
accuracy_refined_rel_error: 3.591e-03
accuracy_refined_se_rel: 6.615e-03
order_check: true
mc_se_rel: 4.610e-03
resolved: true
dynkin_z: 1.6912
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: ec8d506220991d248f0b559da91d7552aa51ffd639bb20211d59459710f721db
solve_time_s: 3.6990
wall_time_s: 266.1100
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**  (certified: true; bound by the rubric, Tier A, headroom 1.36 decades, quality 0.65)

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments; closed form validated against the spec's own structure, `reference_outcome: validated`. Path A, so no surrogate was needed and `surrogate_ok: unavailable` is the expected reading, not a failed route)
- mean_rel_err:            X 1.67e-04 (1.030627 vs 1.030455, se 8.2e-04); V 1.23e-04 (0.224967 vs 0.224995, se 8.2e-05). Gate 2%, tested at a family-wise multiplier of 2.61 over 5 tests
- variance_rel_err:        X 3.33e-04 (0.269790 vs 0.269700, se 1.24e-03); V 2.54e-03 (0.002670 vs 0.002677, se 5.5e-06). Gate 6%, worst component V at 2.54e-03
- mc_se_rel:               4.61e-03 at 400,000 paths   resolved: true (2 x se is inside half the tolerance band)
- functional_rel_error:    2.81e-03 against functional_rel_tol 0.08  (bias 2.73e-05 + sampling 2.78e-03 -> limited by sampling, binding functional hinge). The bias term is about 0.1% of the sampling term, so `dt` is not what limits this plan; only paths or variance reduction could move it, and at 28x inside the gate nothing needs to
- observed_order:          0.9907 +/- 0.0127 (expected 1.0 for Milstein, one-sided below the declared floor; median-based estimate 0.9899). Strong error at the graded dt is 2.15e-04 relative +/- 1.7e-06, from self-convergence at dt0 with a measured order and a 2.0x inflation. The V column's CRN differences are exactly zero (latents identical across levels) and are excused
- weak_order:              1.19 from `tanh` (in band). `x` and `x2` were at the noise floor or not shrinking, which is expected at 20,000 CRN paths and is not a defect
- dynkin:                  ok. z = (1.28, 1.69, -0.53) against family-wise bar 2.43 on (X, X^2 e^-V, heat kernel). Not replicated (`dynkin_seeds: 1`, `dynkin_replicated: false`): the worst z sits 0.74 under the bar, outside the 0.7 margin, so this plan was not marginal and one seed settled it. The extrapolation orders were 0.94 and 1.04 where measured; the first function's own order estimate was flagged non-believable (-0.52) and the check fell back to an assumed order 1 for it, with z = 1.28 the lowest of the three positive values, so the verdict does not rest on it
- terminal_law:            not declared (the spec states that none of the three implemented laws fits a lognormal variance mixture)
- shape:                   X skewness 1.763 +/- 0.023, excess kurtosis 6.50 +/- 0.31; V skewness 0.010 +/- 0.003, excess kurtosis -0.295 +/- 0.005. Reported, not scored
- constraints:             all five pass. martingale drift 1.67e-04 against bar 2.08e-03 (1.10 decades of headroom); estimator_stability 1.66e-03 against 0.01 (0.78 decades); finite, positivity (`neg_fraction` 0, no negative X) and integrated_variance_range (V within [0.0100, 0.4565]) at 6.0 decades. Nothing gated was near its bar
- reported_moments_agree:  true (relative difference 2e-14), so the solver's own `empirical_mean` / `empirical_variance` match the kernel's recomputation and `ddof=1` is correct
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments and the estimates are MC-resolved. The Tier A certification ceiling is also 10, so nothing was lowered

Skips and one soft spot. `cross_plan_agreement` and `cross_check_ok` are `unavailable`: the spec declares no ordering between functionals and no sibling plan was used, so this is not a failure. The hinge's accuracy rests on the solver's own `functional_se` and the ladder's dt bias, because the kernel does not read `verification.functional_reference` (it is documentary). For the record, the solver's 0.088537 against the documentary 0.0889207 is 0.43% low, which is 1.6 of the solver's own standard errors and 19x inside the 8% gate. The kernel's `accuracy_refine` at 2x the paths (800,000) came back `resolved: false` (error 3.59e-03 +/- 6.6e-03), so the refinement could not separate itself from the graded run. That is the check being limited by Monte Carlo noise, not a defect. The 16-seed accuracy study is the stronger evidence: median graded error 2.64e-03 +/- 8.5e-04, with a worst seed of 9.2e-03, which is 6.5x inside the 6% variance gate.

Source read against the plan, no cap warranted. `solver.py` implements what `SOLUTION.md` declares: a scalar Milstein step on X using the pre-step `X` in every term (`X + MU*X*h + sqrt(s)*X*d + 0.5*s*X*(d*d - h)`), V by exact summation of `s*h`, the latents drawn first from a stream whose shape depends only on `num_paths`, and the supplied `dW` consumed exactly (`Nt = dW.shape[1]`, `dt = T/Nt`). The bridge fill `Z - mean(Z) + dW/M` keeps each substep row summing to the supplied increment. There is no state clip, and no conditional Black-Scholes formula or deterministic quadrature of the hinge, so the hinge is a genuine num_paths-dependent estimate and the two-count trap in the spec is avoided. The regression control variate is unbiased only if its means are exact, and they are: `E[X(1)]`, `E[V]`, `E[V^2]` come from the spec, and `E[XV]` and `E[XV^2]` follow from `E[X(1) | latents] = e^mu` with V a function of the latents alone.

### Feedback for solver
- None. Nothing is left to fix on the graded criteria: every gate passes with at least 1.1 decades of headroom, the strong order reads 0.991 +/- 0.013 against the Milstein claim of 1.0, and the declared scheme matches the source.
- Optional, not scored. (a) The bridge normals `Z` are drawn from the same `rng` after `dW`, so at a different `Nt` the stream position and the sub-increments differ across CRN levels. The measured order is clean (0.991) so this did no harm here, but a dedicated `SeedSequence` child for the bridge would make the levels share their sub-increments exactly. (b) The hinge control variate's coefficient `beta` is fitted on the same sample it corrects, which carries an O(1/num_paths) bias. It is negligible beside the 2.8e-03 sampling error here, and the reported `functional_se` is the regression-residual standard error, which is the right quantity.

</review>
