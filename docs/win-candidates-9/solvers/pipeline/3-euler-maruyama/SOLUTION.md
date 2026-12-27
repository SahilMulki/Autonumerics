---
id: 3
plan_slug: euler-maruyama
scheme: euler-maruyama
scheme_family: euler-maruyama
strategy: Euler-Maruyama on X with M = 4 bridge-filled substeps per graded step and exact summation for V; the hinge is the plain pathwise payoff average with no variance reduction — the baseline control, expected to pass every gate but rank last on accuracy.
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
- Idiosyncratic: density `f(theta) = 10 theta (1 - theta^2)^4` on (0,1), CDF `F = 1 - (1 - theta^2)^5`, inverse `theta = sqrt(1 - (1 - U)^(1/5))`.
- Ranges: every `s_k` in `[0.0100, 0.4565]`, hence `V(1)` in the same interval.
- Quantity of interest: `hinge = E[ 1{V(1) >= 0.22} * (X(1) - 1.15)^+ ]`, gated at 8% relative.
- Exact terminal moments (from `analytic_moments.values_at_T`): `E[X(1)] = 1.030454533953517`, `Var X(1) = 0.26969993491033`, `E[V(1)] = 0.22499484928651597`, `Var V(1) = 0.0026771226189843734`.
- Graded call: `solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)`, then again at `num_paths=100000`. Moment gates: variance rel. err < 6%, mean rel. err < 2%, each column.

## Numerical Scheme

- **Method**: Euler-Maruyama on X, exact summation on V.
  - **Latents first.** From `rng = np.random.default_rng(seed)`, draw `idx = rng.choice(64, size=(num_paths, 4), p=w/w.sum())` and theta uniforms of shape `(num_paths, 4)` (inverse CDF) **before anything else**; only then, if `dW is None`, draw `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
  - **Substeps, fixed count.** For each graded step `n`, split into `M = 4` substeps of `h = dt/M` with a Brownian bridge that consumes the supplied increment exactly:

    ```python
    Z = sqrt(h) * rng.standard_normal((num_paths, M))
    sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n+1] / M     # rows sum to dW[:, n]
    ```

    Use a **fixed `M`**, never a pinned `h`: pinning `h` makes the error independent of the graded `dt` and kills the order ladder.
  - **EM substep** with the path's current quarter variance `s`: `X <- X + mu X h + sqrt(s) X d`.
  - **V**: `V += s * h` per substep (exact). Every quarter boundary is a grid point at `dt = 0.01` and its halvings; if a step ever straddles one, use the time-weighted variance on each side.
  - **Hinge**: `mean(1{V >= vstar} * max(X - K, 0))` over the returned paths, `functional_se["hinge"] = std/sqrt(num_paths)`. No variance reduction — this plan is the baseline.
- **dt**: the graded `dt` from the call (do not hardcode). `Nt = max(1, round(T/dt))`, `dt = T/Nt`; if `dW` is given, `Nt = dW.shape[1]`, `dt = T/Nt`.
- **Internal substeps**: `M = 4` per graded step (`h = 0.0025`). Plan-time sizing (scratch, CRN against the exact log-step, 200 000 paths): hinge bias relative to exact 5.0e-4 / 3.5e-4 / 3.4e-4 / 0.9e-4 at `M = 1 / 2 / 4 / 8` (each within 1–2 of its own s.e., all ≥ 15x below the hinge's sampling error ≈ 5e-3 rel.); `Var X(1)` bias −2.3e-3 / −1.1e-3 / −5.7e-4 / −2.8e-4 (clean first order; ~100x inside the 6% gate at `M = 4`). The solver must confirm by running `M = 4, 8, 16` and recording that the graded moments and hinge move by less than a small fraction of their gates.
- **num_paths**: 400000 (graded; also called at 100000). **seed**: 42.
- **T**: 1.0
- **Expected strong order**: 0.5 (spec `expected_strong_order: 0.5`; plan-time RMS strong error 2.0e-2 / 1.4e-2 / 1.0e-2 / 7.2e-3 at `M = 1 / 2 / 4 / 8`, order 0.50). V's CRN differences are exactly zero and excused automatically.
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`provenance: analytic`) for both columns; Dynkin on the three declared space-time-harmonic test functions. The hinge has no closed form and `verification.functional_reference` is documentary (the kernel does not read it), so the graded functional error is the ladder's dt bias plus the self-reported `functional_se`.

## Implementation Notes

- **Role**: the baseline. It passes the 8% hinge gate with a ~15x margin (rel. SE ≈ 5.3e-3 at 400 000 paths) and should rank last because nothing in it reduces the sampling error, which is what binds.
- **CRN discipline**: latents first, shapes depending only on `num_paths`, identical whether or not `dW` is supplied. Bridge normals `Z` are drawn after the latents and after `dW` (when it is drawn).
- **Positivity**: `sqrt(s) * sqrt(h) <= 0.676 * 0.05 = 0.034` at `M = 4`, so the EM factor `1 + mu h + sqrt(s) d` goes negative only for a ~29-sigma increment; no guard is needed (do not clip — a clip biases the moments). The `X > 0` constraint is gated, so the solver should assert it in its self-test.
- **Outputs**: `terminal_paths` shape `(num_paths, 2)`, columns `(X, V)`; `empirical_mean` / `empirical_variance` (ddof=1) per column; `functionals = {"hinge": ...}`; `functional_se = {"hinge": ...}`.
- **Observables (Dynkin)**: accumulate `∫ phi(state) ds` with the trapezoid rule on the graded grid, `phi` evaluated on the `(num_paths, 2)` array `[X, V]`; return as `path_integrals`.
- **Two path counts**: the hinge is an average over `num_paths` sampled paths, so it differs between the 400k and 100k calls and agrees within sampling noise.

## Results

`solver.py` run at the graded call `solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)` (3.3 s):

| | X (col 0) | V (col 1) |
|---|---|---|
| empirical mean | 1.030627 | 0.224967 |
| exact mean | 1.030455 | 0.224995 |
| mean rel. err | 1.67e-4 | 1.23e-4 |
| empirical variance (ddof=1) | 0.269703 | 0.002670 |
| exact variance | 0.269700 | 0.002677 |
| variance rel. err | 1.10e-5 | 2.54e-3 |

- **hinge** = 0.088696, `functional_se` = 0.000469 (rel. SE 5.3e-3); documentary reference 0.0889207, rel. err 2.5e-3 (gate 8%).
- Second call at `num_paths=100000`: hinge = 0.089444, SE 0.000952 (differs from the 400k value, within sampling noise).
- Constraints self-checked: all paths finite, X > 0, V in [0.0100, 0.4565].
- Substep study (200k paths, same seed), M = 4 / 8 / 16: mean X 1.030802 / 1.030802 / 1.030785; Var X 0.270640 / 0.270722 / 0.270644; hinge 0.089245 / 0.089222 / 0.089208. Moments and hinge move by far less than their gates (hinge by 4e-4 relative, M=4 to 16), so M = 4 is adequate.
- Hooks confirmed: explicit `dW` (Nt taken from `dW.shape[1]`, `dt = T/Nt`), and `observables` returning `path_integrals` of shape `(num_paths,)`. Latents are drawn first from `default_rng(seed)` with shapes depending only on `num_paths`, so CRN levels share them.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 2.538e-03
error_is_estimate: false
observed_order: 0.4718
observed_order_se: 0.0123
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0188
strong_rel_err_se: 1.348e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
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
functional_rel_error: 5.455e-03
functional_bias_rel: 1.625e-04
functional_se_rel: 5.293e-03
functional_limited_by: sampling
accuracy_seeds: 16
accuracy_seed_median_rel_error: 2.932e-03
accuracy_seed_median_se_rel: 8.237e-04
accuracy_refined_num_paths: 800000
accuracy_refined_rel_error: 3.235e-03
accuracy_refined_se_rel: 6.579e-03
order_check: true
mc_se_rel: 4.594e-03
resolved: true
dynkin_z: 1.7171
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 5ecc7acf0d62fbcb90be3b36ebc188ed93bb6c9c1f2663a1b8c7468d6340e218
solve_time_s: 4.1550
wall_time_s: 374.1600
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

Certified, Path A (closed-form moments), no cap applied. `solver.py` implements what `SOLUTION.md` describes: Euler-Maruyama on X with M = 4 bridge-filled substeps that consume the supplied `dW` exactly, V integrated exactly, latents drawn first with a shape that depends only on `num_paths`. No clip, no short-circuit to the exact law.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, mean and variance on both columns; reference_outcome validated; `moment_ode` also declared but not needed)
- mean_rel_err:            X 1.67e-04 (+/- 2 x 8.2e-04 abs se on a mean of 1.0305, so inside its noise), V 1.23e-04 (se 8.2e-05 abs); gate 2e-02
- variance_rel_err:        X 1.10e-05 (se 1.24e-03 abs), V 2.54e-03 (se 5.5e-06 abs, i.e. 2.06e-03 rel); gate 6e-02. Worst moment is V's variance at 2.54e-03, about 24x inside its gate
- mc_se_rel:               4.59e-03   resolved: true (per-component 2 x se interval widths 9.2e-03 for X and 4.1e-03 for V, both under the 0.03 bar)
- functional_rel_error:    5.46e-03 against functional_rel_tol 8.0e-02  (bias 1.63e-04 + sampling 5.29e-03 -> limited by sampling, binding functional hinge). Graded value 0.088696 +/- 0.000469 (1 se). The ladder's own bias is tiny (the d21 and d10 differences are 1.5e-05 and 1.2e-05 on a hinge of 0.0898 at 20 000 paths), so the substeps are doing their job and paths, not dt, are the only lever left. The plan declared no variance reduction, so nothing further is claimed.
- observed_order:          0.472 +/- 0.012 (expected 0.5, one-sided below the declared floor); the median-based order is 0.516. The 0.472 reading is 2.3 se under 0.5 yet inside the check's band, so `orders_ok: true`. Component 0 (X) only: V's CRN differences are exactly zero and are excused. Strong relative error at the graded dt is 1.88e-02 (se 1.3e-04), with the Richardson-implied bound 2.76e-02; no `strong_rel_err_max` is declared, so it is not gated.
- weak_order:              indeterminate: all three test functions (x, x^2, tanh) are at the noise floor or not shrinking
- dynkin:                  ok. z = (1.31, 1.72, -0.58) on (X, X^2 e^{-V}, heat kernel) against the family-wise bar 2.43. Single seed, `dynkin_replicated: false`: the plan was not marginal, though only just (the largest z sits 0.71 under the bar against a 0.7 replication margin). Extrapolation order was assumed 1 for the first two functions and measured 1.12 for the third. This establishes that X diffuses with exactly the variance V accumulates, which is the coupling the moments cannot see. It does not test the latent law, which the moments test; and it is built from the spec's own generator.
- terminal_law:            not declared (the spec says no implemented law fits a lognormal variance mixture)
- shape:                   X skewness 1.756 +/- 0.023, excess kurtosis 6.44 +/- 0.31; V skewness 0.0099 +/- 0.0031, excess kurtosis -0.295 +/- 0.0048. Reported for context only.
- constraints:             finite pass, positivity pass, integrated_variance_range pass (all gated); non-gate invariants: martingale pass (drift 1.67e-04 against bar 2.08e-03), estimator_stability pass (1.66e-03 against 1.0e-02, the tightest headroom at 0.78 decades). `neg_fraction` 0, no state clip anywhere in the source.
- accuracy seed study:     16 fixed seeds, median graded error 2.93e-03 (median se 8.2e-04, p10 1.0e-03, p90 7.6e-03). The 2x-path refinement re-measured 3.23e-03 +/- 6.58e-03 and is marked `resolved: false`. That statement is about the ranking's ability to separate this plan from another at that path count, not a solver or score defect; it does not touch `score` or `certified`.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved. Tier A certification also sits at 10, so nothing capped it.

Skip vocabulary: `surrogate_ok` unavailable (not needed, the closed form is the reference), `cross_plan_agreement` and `cross_check_ok` unavailable (no cross-plan evidence consumed), `terminal_law_ok` and `cross_moment_ok` not declared. None of these counts against the plan. `provenance_as_expected: true`.

CRN note, for the record and not a defect: the bridge normals `Z` are drawn after the latents and after any `dW`, and their shape depends on `Nt`, so the ladder levels share the supplied increments and the latents but not the intra-step bridge noise. That is a property of any substepped scheme that fills in below the supplied grid, and it is consistent with the 0.47-0.52 strong order read here.

### Feedback for solver
- None

</review>
