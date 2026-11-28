---
id: 2
plan_slug: milstein-reflected
scheme: milstein
scheme_family: milstein
boundary_treatment: reflection
strategy: Scalar Milstein step using the bounded product form 0.5*g*g' = sigma^2*(1-2X)/4, consuming the supplied dW, with each step's overshoot reflected back into [0,1] as the declared boundary treatment.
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
- `dg/dX = sigma*(1 - 2X)/(2*sqrt(X(1-X)))`. This is singular at 0 and 1, **but the Milstein product is bounded**: `g*g' = sigma^2*(1 - 2X)/2`.
- Both boundaries are attainable (2a/sigma^2 = 2b/sigma^2 = 1/2 < 1) and reflecting via the mutation drift.

Exact reference at T = 1: `E[X(1)] = 0.22706120312931494`, `Var[X(1)] = 0.0609928976136204`.

## Numerical Scheme

- **Method**: Milstein (scalar), with reflection at 0 and 1 after every step
- **dt**: 0.04 (the contract step; `Nt = max(1, round(T/dt))`, `dt = T/Nt`)
- **num_paths**: 50000 for the kernel evaluation; the contract call uses 200000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: `0.5 * g(X_n) * g'(X_n) * (dW**2 - dt) = 0.25 * sigma**2 * (1 - 2*X_n) * (dW**2 - dt)`
- **Expected strong order**: **0.5**. This is the spec's `expected_strong_order_milstein`, not the textbook 1.0. Near each boundary the process is locally CIR-like with dimension delta = 4a/sigma^2 = 1 < 2, so the diffusion is non-Lipschitz there. The known L1 strong-rate bound in this regime is delta/2 = 0.5 for any method (Hefter & Herzwurm 2018). The formulator measured 0.55 (dt0 = 0.04) and 0.53 (dt0 = 0.01) on a CRN ladder with projection.
- **Expected weak order**: 1.0. The formulator measured a mean relative error of 0.9% at dt = 0.04 and 0.3% at dt = 0.01.
- **Reference for scoring**: analytic moments (`analytic_moments.has_analytic_solution == true`). The exact moment ODE in `verification.moment_ode` reproduces them to 2e-14.

### The step

```
g    = sigma*np.sqrt(np.maximum(X*(1.0 - X), 0.0))
Xt   = X + (a*(1.0 - X) - b*X)*dt + g*dWn + 0.25*sigma**2*(1.0 - 2.0*X)*(dWn**2 - dt)
# reflection (declared boundary treatment), applied inside the loop every step
Xt   = np.where(Xt < 0.0, -Xt, Xt)
Xt   = np.where(Xt > 1.0, 2.0 - Xt, Xt)
X    = np.clip(Xt, 0.0, 1.0)     # only catches a double overshoot; part of the same treatment
```

Every coefficient uses `X_n`, the state *before* the step. That includes the correction term. Evaluating it at `X_{n+1}` is the classic bug that drops the measured strong order.

## Implementation Notes

- **Contract** (problem.md): `solve_sde(num_paths, dt, T, seed=42)`, imported and called once as `solve_sde(num_paths=200000, dt=0.04, T=1, seed=42)`. It must return `terminal_paths` (shape `(num_paths,)`), `empirical_mean`, and `empirical_variance` (`ddof=1`). Seed all randomness with `np.random.default_rng(seed)`. Use numpy and the standard library only. Do no work at import time. Use the `dt` you are given.
- **Kernel hooks**: also accept `dW: np.ndarray | None = None` and `observables: dict | None = None`.
  - When `dW` is supplied, use those increments **exactly**: take `num_paths, Nt = dW.shape`, set `dt = T/Nt`, and draw no randomness of your own. The CRN order study depends on this.
  - When `dW` is not supplied, draw `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))` as one path-major block.
  - When `observables` is supplied, accumulate `0.5*(phi(X_prev) + phi(X))*dt` per step and return it as `out["path_integrals"]`. Dynkin's test functions are `X`, `X**2` and `np.sin(np.pi*X)`.
- **Positivity / sqrt guard**: always take the sqrt of `np.maximum(X*(1-X), 0.0)` inside the coefficient. Use the bounded product form of the correction. Never compute `g'` on its own, because it is singular at the boundary.
- **Boundary treatment (`reflection`)**: the exact process is pushed back into [0, 1] by the mutation drift, and reflection is the matching discrete rule. It is part of the scheme and is applied **inside the time loop**. It must not be a post-hoc clip of the returned terminal states: the spec notes that a post-hoc clip is flagged by the leakage scan. The final `np.clip` in the step only absorbs the vanishingly rare overshoot larger than the domain width. The gated constraints `finite` and `support` on [0, 1] then hold for every path.
- **Formulator measurements at dt = 0.04 (2e5 paths)**: Milstein with reflection gives a mean relative error of 0.9% and a variance relative error of 3.2%. Both pass the 5% / 10% gates, with the variance about 3x inside its tolerance.
- **Dynkin**: g = 0 at both boundaries and the boundaries are entrance-reflecting, so Dynkin's identity holds for C^2 test functions with no local-time term. A correct Milstein step should pass it.
- **Refinement**: none is permitted at grading, because the contract fixes dt = 0.04. If the evaluator reports the variance bias as binding, the lever is the boundary rule (reflection vs projection), not dt.

## Results

Run: `solve_sde(num_paths=200000, dt=0.04, T=1.0, seed=42)` (Milstein + in-loop reflection)

- Empirical mean: 0.230518 (exact 0.227061, rel. err 1.52%)
- Empirical variance: 0.063209 (exact 0.060993, rel. err 3.63%)
- dW and observables hooks confirmed working.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 0.0290
error_is_estimate: false
observed_order: 0.5585
observed_order_se: 0.0116
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.2212
strong_rel_err_se: 1.563e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 5.098e-03
invariant_worst_headroom: 0.2926
reference_outcome: validated
mean_rel_err: 0.0107
variance_rel_err: 0.0290
moment_bias_binding: variance
moment_bias_frac_tol: 0.2646
moment_bias_actionable: true
order_check: true
mc_se_rel: 7.386e-03
resolved: true
dynkin_z: 2.2272
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: a54f1209751b91985ea6010139a5c6482d9d0cd9bf1098258037c02a7e17a8ed
solve_time_s: 0.1230
wall_time_s: 4.9800
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (analytic_moments, validated against the spec's generator; certified, Tier A)
- mean_rel_err:            0.0107 +/- 2.0 x 1.12e-03 (se of mean; tol 0.05)
- variance_rel_err:        0.0290 +/- 2.0 x 4.64e-04 (se of variance; tol 0.10)
- mc_se_rel:               7.39e-03   resolved: true (CI width rel 0.0152 against bar 0.05, 50000 paths)
- functional_rel_error:    not applicable, the spec declares no gated functional
- moment dt bias:          variance bias 0.0265 relative, 26.5% of its tolerance (binding, actionable: true); mean bias 0.0096, 19.2% of tolerance. Both are real shifts (21 and 12 se) but well inside the gates
- observed_order:          0.559 +/- 0.0116 (expected 0.5, one-sided below the declared floor; median-pathwise 0.73)
- weak_order:              1.195 (x), 1.230 (x2), 1.175 (tanh), against 1.0, inside the band
- dynkin:                  ok; z = 2.23 against bar 2.43 on the first seed, marginal, so replicated: median z = 1.71 over 3 seeds (2.23, 1.71, 1.29). Pooled z 3.02 did not agree with the median, and the median decides
- terminal_law:            not declared
- shape:                   skewness 1.257 +/- 0.0092, excess kurtosis 0.727 +/- 0.0312
- constraints:             finite ok, support ok (zero drift), estimator_stability ok (drift 5.1e-03 against bar 0.01, headroom 0.29 decades)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved

### Feedback for solver
- None required for the score. The Milstein correction uses X_n and the bounded product form, dW is consumed exactly, and reflection is applied inside the loop, so the code matches the SOLUTION.md description. No cap applied.
- Note: the Dynkin check was marginal on the first seed (2.23 against 2.43) and the pooled estimate is 3.02. That is a small, consistent generator residual from the dt = 0.04 step, shrinking at order about 1.2 across the ladder. It passed on the median, but it is the closest check to failing.
- Note: the strong order of 0.56 matches the spec's 0.5, not the textbook 1.0 for Milstein. That is the non-Lipschitz boundary behaviour, not a defect in the correction term.
- Note: the variance dt bias is the binding moment at 26.5% of its tolerance. The contract fixes dt = 0.04, so the lever is the boundary rule. It is not needed for this score.

</review>
