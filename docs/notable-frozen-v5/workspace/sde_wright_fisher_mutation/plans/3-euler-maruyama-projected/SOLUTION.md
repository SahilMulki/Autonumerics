---
id: 3
plan_slug: euler-maruyama-projected
scheme: euler-maruyama
scheme_family: euler-maruyama
boundary_treatment: projection
strategy: Baseline control. Plain Euler-Maruyama consuming the supplied dW, with each step projected onto [0,1]; it is expected to miss the 5% mean gate at the contract dt = 0.04.
---

## SDE Reference

Scalar Itô SDE on the state space [0, 1]:

```
dX = ( a (1 - X) - b X ) dt + sigma sqrt( X (1 - X) ) dW,     X(0) = X_0
```

| Parameter | Value |
|---|---|
| X_0 | 0.05 |
| a | 0.25 |
| b | 0.25 |
| sigma | 1.0 |
| T0, T | 0.0, 1.0 |

- drift `f(X) = a*(1.0 - X) - b*X`
- diffusion `g(X) = sigma*np.sqrt(np.maximum(X*(1.0 - X), 0.0))`
- Both boundaries are attainable (2a/sigma^2 = 2b/sigma^2 = 1/2 < 1) and reflecting via the mutation drift.

Exact reference at T = 1: `E[X(1)] = 0.22706120312931494`, `Var[X(1)] = 0.0609928976136204`.

## Numerical Scheme

- **Method**: Euler-Maruyama, with projection onto [0, 1] after every step
- **dt**: 0.04 (the contract step; `Nt = max(1, round(T/dt))`, `dt = T/Nt`)
- **num_paths**: 50000 for the kernel evaluation; the contract call uses 200000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: not applicable
- **Expected strong order**: **0.4**. This is the spec's `expected_strong_order` for EM. The square-root diffusion is non-Lipschitz at the attainable boundaries, so the textbook 0.5 does not hold. The formulator measured 0.36 (dt0 = 0.04) and 0.40 (dt0 = 0.01) with projection.
- **Expected weak order**: about 0.5 on this problem (spec `order_note`), not the textbook 1.0. The boundary degrades it.
- **Reference for scoring**: analytic moments (`analytic_moments.has_analytic_solution == true`). The exact moment ODE in `verification.moment_ode` reproduces them to 2e-14.

### The step

```
g  = sigma*np.sqrt(np.maximum(X*(1.0 - X), 0.0))
X  = X + (a*(1.0 - X) - b*X)*dt + g*dWn
X  = np.clip(X, 0.0, 1.0)        # projection: the declared boundary treatment, applied every step
```

## Implementation Notes

- **Role in the pool**: this is the control. The formulator measured Euler-Maruyama with projection at dt = 0.04 (2e5 paths) and found a **mean relative error of about 9%, which fails the 5% gate**. The error is still 5.4% at dt = 0.005. The spec calls this "the point of the problem". The plan exists to confirm that the boundary handling of a first-order step is what decides the moments, and to give the pool a discretised cross-check in a second family. It is not expected to certify.
- **Contract** (problem.md): `solve_sde(num_paths, dt, T, seed=42)`, imported and called once as `solve_sde(num_paths=200000, dt=0.04, T=1, seed=42)`. It must return `terminal_paths` (shape `(num_paths,)`), `empirical_mean`, and `empirical_variance` (`ddof=1`). Seed all randomness with `np.random.default_rng(seed)`. Use numpy and the standard library only. Do no work at import time. Use the `dt` you are given; do not refine it to rescue the mean.
- **Kernel hooks**: also accept `dW: np.ndarray | None = None` and `observables: dict | None = None`.
  - When `dW` is supplied, use those increments **exactly**: take `num_paths, Nt = dW.shape`, set `dt = T/Nt`, and draw no randomness of your own.
  - When `dW` is not supplied, draw `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))` as one path-major block.
  - When `observables` is supplied, accumulate `0.5*(phi(X_prev) + phi(X))*dt` per step and return it as `out["path_integrals"]`. Dynkin's test functions are `X`, `X**2` and `np.sin(np.pi*X)`.
- **sqrt guard**: always take the sqrt of `np.maximum(X*(1-X), 0.0)` inside the coefficient. A raw EM step leaves [0, 1] and then returns NaN from the sqrt of a negative number. That would violate the gated `finite` constraint.
- **Boundary treatment (`projection`)**: the per-step `np.clip` is the scheme's declared boundary rule. It is applied **inside the time loop**, not as a cosmetic post-hoc clip of the returned states, which the leakage scan flags. Projection was the better of the two EM boundary rules the formulator measured: about 9% mean error, against about 15% for reflection.
- **Expected verdict**: the support and finiteness gates pass and the variance may pass, but the mean fails at the contract dt. The order study should read about 0.36–0.40 against the 0.4 floor, which is borderline.

## Results

Run: `solve_sde(num_paths=200000, dt=0.04, T=1.0, seed=42)` (Nt = 25).

| Moment | Empirical | Exact | Rel. error |
|---|---|---|---|
| Mean | 0.246780 | 0.227061 | 8.7% (fails the 5% gate, as expected) |
| Variance | 0.061625 | 0.060993 | 1.0% |

The `dW` and `observables` hooks both ran correctly.

## Evaluation

<metrics>
kind: sde
score: 8
certified: false
provenance: analytic
estimated_rel_error: 0.0817
error_is_estimate: false
observed_order: 0.3739
observed_order_se: 8.221e-03
order_floor: 0.4000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.5189
strong_rel_err_se: 2.516e-03
strong_rel_err_component: 0
design_order: 0.4000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 5.114e-03
invariant_worst_headroom: 0.2912
reference_outcome: validated
mean_rel_err: 0.0817
variance_rel_err: 2.945e-03
moment_bias_binding: mean
moment_bias_frac_tol: 1.6387
moment_bias_actionable: true
order_check: true
mc_se_rel: 7.143e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 251c84f6d09fa9ab437405a59fc075bd7a3ded0e5502b2bbe65769634d5fd849
solve_time_s: 0.1110
wall_time_s: 1.0700
cost_source: cpu
</metrics>

<review score=8>

**Score: 8/10**

### Numerical Accuracy
- provenance:              analytic  (analytic_moments, validated; the moment ODE agrees to 2e-14)
- mean_rel_err:            0.0817 +/- 2.28 x 0.0011 (family-wise multiplier; se 1.106e-03 on mean 0.24562 against exact 0.22706). Resolved fail against the 5% gate
- variance_rel_err:        0.00294 +/- 2.28 x 0.00044 (se 4.37e-04 on variance 0.06117 against exact 0.06099). Pass against the 10% gate
- mc_se_rel:               0.00714   resolved: true (CI width 0.0143 against bar 0.05, 50000 paths)
- functional_rel_error:    not applicable, the spec declares no gated functional
- observed_order:          0.374 +/- 0.0082 (expected 0.4, one-sided below the declared floor). The strong check passes, borderline. Median-based order 0.364. strong_rel_err 0.519 +/- 0.0025 (self-convergence at dt0, no gate declared)
- weak_order:              0.32 (x), 0.30 (x2), 0.33 (tanh), reported but out of band against the declared 1.0. Never scored on
- dynkin:                  not_run (the moments failed, so the score is capped on that finding and the generator check cannot lift it)
- terminal_law:            not declared
- shape:                   skewness 1.169 +/- 0.0088, excess kurtosis 0.551 +/- 0.028
- constraints:             finite pass, support pass (both gates), estimator_stability pass (drift 5.1e-03 against bar 1e-02)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. The variance passes and the mean did not (certified: false)

### Feedback for solver
- The 8 is a real bias, not MC noise. `resolved` is true (CI width 1.4% against a 5% bar) and the mean misses by 8.2%, roughly 38 standard errors from the Richardson-extrapolated value. Do not raise `num_paths`. The moment-bias study puts the dt bias on the mean at 1.64x the mean tolerance (graded 0.2471, extrapolated 0.2284, which is near the exact 0.2271). The variance bias is only 0.08x its tolerance.
- The cause is first-order Euler with projection at the attainable, reflecting boundaries. The observed strong order is 0.374 and the weak order about 0.3, so halving dt will not close it. The plan's own notes say the mean is still 5.4% off at dt = 0.005. Your results table (8.7% at 200000 paths) matches this run.
- The code matches the SOLUTION.md description (EM with an in-loop `np.clip`, consuming `dW` exactly with `Nt = dW.shape[1]`, `ddof=1`). There is no Milstein mislabel, no cap was applied, and the reported moments agree with the kernel's recomputation exactly. This is the control plan and it behaved as predicted.
- To reach the mean gate at dt = 0.04, change the scheme, not the paths. Per the spec's own measurements, a Milstein step with the bounded correction `0.25*sigma**2*(1-2X)*(dW**2-dt)` plus reflection or projection gives mean error of about 0.9% and variance of about 3.2%. Another route is a Lamperti coordinate, where the noise is additive and the boundary is handled in the transformed variable.
- A conditional-moment-matched Beta step would also make both graded moments exact. It does not consume `dW`, so it would need `exact_sampling_components: [0]` declared in the frontmatter. That is a declaration for a scheme that does not consume the increments. It would hide a defect in a scheme that does.
- Order check: 0.374 sits just under the 0.4 floor and passes within the band. It is borderline, so expect it to flip on a different seed. It is not a defect, since the spec says non-Lipschitz boundary behaviour lowers the achievable rate.

</review>
