---
id: 1
plan_slug: lamperti-strang-split
scheme: lamperti-strang-splitting
scheme_family: other
strategy: Step Z = sqrt(1/V) (the Lamperti coordinate, unit-additive noise) by Strang splitting, with the drift sub-flow taken exactly because Z^2 obeys a linear ODE under it and the noise sub-step a plain additive shift by -(eps/2) dW.
---

## SDE Reference

    dV = kappa * V * (theta - V) dt + epsilon * V**1.5 dW,    V(0) = 0.15,   t in [0, 0.1]

| parameter | value |
|---|---|
| X_0 = V(0) | 0.15 |
| kappa | 22.84 |
| theta | 0.218 |
| epsilon | 8.56 |
| T | 0.1 |

- drift f(V) = kappa*V*(theta - V); diffusion g(V) = epsilon*V**1.5
- Graded (functionals dict): `inv_var_mean` = E[1/V(T)] (rel tol 5%), `inv_var_variance` = Var[1/V(T)], ddof=1 (rel tol 10%).
- `terminal_paths` must be V(T) itself, shape (num_paths,), every entry finite and strictly positive.

### Coordinate change used by this plan

U = 1/V is a CIR process (Ito):

    dU = (beta - a*U) dt - epsilon*sqrt(U) dW,   a = kappa*theta = 4.97912,  beta = kappa + epsilon**2 = 96.1136

(note the noise sign flips). The Lamperti coordinate of the original SDE is Z = sqrt(U) = V**(-1/2) (up to the factor -2/epsilon):

    dZ = [ c/Z - (a/2) Z ] dt - (epsilon/2) dW,   c = (4*beta - epsilon**2)/8 = 38.8976

Unit-additive noise, and c > 0 (Feller ratio of U is 2.62 > 1).

## Numerical Scheme

- **Method**: Strang splitting in Z: half drift flow (h = dt/2), full noise step, half drift flow.
  - Drift sub-flow, exact: under dZ/dt = c/Z - (a/2)Z, q = Z^2 obeys dq/dt = 2c - a q, so
    `q(h) = m + (Z^2 - m) * exp(-a*h)` with `m = 2c/a = (beta - epsilon**2/4)/a = 15.6243`;
    set `Z <- sign(Z) * sqrt(q(h))`.
  - Noise sub-step, exact: `Z <- Z - 0.5*epsilon*dW_n`.
  - Return `U = Z**2`, `V = 1/U`.
- **dt**: 0.025 (the contract step; Nt = max(1, round(T/dt)) = 4, dt = T/Nt). Do not hardcode another step.
- **num_paths**: 200000 graded call, 50000 second call (spec default `num_paths` 50000)
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 0.1
- **Milstein correction**: none needed; the noise is additive in Z (Milstein == EM in this coordinate).
- **Expected strong order**: 1.0 (Strang splitting of an additive-noise SDE with exact sub-flows). `scheme_family: other`, so the kernel applies a one-sided band; the order is measured on V and may come back `unresolved` because V is heavy-tailed (infinite 4th moment), which costs nothing.
- **Expected weak order**: 2.0 for the graded functionals (see below); declare 1.0 as the conservative general weak order.
- **Reference for scoring**: none on V (moment ODE, Kolmogorov and stationary routes are all null in the spec) -- self-convergence on the dt ladder for the gated functionals, plus two ungated martingale invariants with exact reference values, E[1/V_T] = 11.622786285052442 and E[1/V_T^2] = 180.3242675039887. Score band 6-8.

## Implementation Notes

- **Why this is the lead plan.** The first two moments of U are closed under both sub-flows: the drift flow is affine in q = Z^2 (so affine in U and in U^2 = q^2), and the noise shift maps E[Z^2], E[Z^4] affinely (E[(Z+s)^4] = E Z^4 + 6 s^2 E Z^2 + 3 s^4 with odd moments of the shift vanishing). The scheme is therefore a Strang composition of a linear moment system, so the bias in both graded functionals is O(dt^2), not O(dt) -- at 4 steps that is far inside 5%/10%.
- **Positivity without clipping.** Every step ends with a drift half-flow, and `q(h) >= m*(1 - exp(-a*h)) > 0` for h > 0 whatever the sign of Z, so U(T) > 0 and V(T) = 1/U(T) is finite and strictly positive by construction. Do not clip or `abs()` the state; the sign of Z is irrelevant because only Z^2 is returned, and the drift field is odd in Z so the flow is consistent on both sides.
- **Initial condition**: Z_0 = sqrt(1/0.15) = 2.581989.
- **dW hook**: when `dW` is supplied (shape (num_paths, Nt), already scaled by sqrt(dt)), use it exactly, take Nt from its shape, and draw no randomness. Otherwise draw `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))` in one block. The scheme consumes every supplied increment, so do NOT declare `exact_sampling_components`.
- **observables hook**: accumulate the trapezoid path integral of each phi on V = 1/Z^2 at the step endpoints (the spec's Dynkin test functions are 1/X, 1/X**2, X/(1+X), all evaluated on V).
- **Functionals**: from U = 1/V_T directly (do not recompute 1/(1/U)): `inv_var_mean = mean(U)`, `inv_var_variance = var(U, ddof=1)`. Also return `functional_se`: `std(U, ddof=1)/sqrt(M)` for the mean and `sqrt((mean((U-Ubar)**4) - s2**2)/M)` for the variance.
- `empirical_mean` / `empirical_variance` (ddof=1) of V itself are required by the contract but not graded; V has an infinite 4th moment, so the V variance is noisy -- expected, not a defect.
- **Two path counts**: plain iid Monte Carlo at both counts; no antithetics or control variates (the harness's differ-and-agree check assumes the iid sampling noise of each count). The 200000 and 50000 results come from the same seed and must differ -- they will, since the draw shape differs.
- The problem forbids sampling the exact noncentral chi-squared law of U_T or any exact transition; this plan steps a discretised scheme at the given dt and its noise sub-step is the supplied increment.
- No barrier or absorbing boundary is declared by the spec; no boundary treatment applies.
- No work at import; numpy + stdlib only.
- **V-variance dt bias (conductor bias note, 3.726x its tolerance): examined, left unchanged.** `scheme_family` stays `other` (was `other`; no change to what the scheme is). The bias sits in the final drift half-flow, not in the noise sub-step (that one is an exact additive shift, so there is no stage whose order can be raised). The half-flow ends every step with `q >= m(1 - exp(-a*dt/2))`, i.e. U(T) >= ~0.94 and V(T) <= ~1.06 at Nt = 4. That floor is what makes V strictly positive and finite without clipping, and it also truncates V's power-law tail (density ~ v^-3.62), which is exactly where Var[V] lives. Measured on a common dW (400k paths), Var V = 0.0119 / 0.0156 / 0.0189 / 0.0225 at Nt = 4 / 8 / 16 / 64, while inv_var_variance is 44.93 / 45.16 / 45.09 / 45.12 (exact 45.235) and inv_var_mean 11.612 / 11.607 / 11.603 / 11.607 (exact 11.6228). Variants that remove the floor were tried and rejected: noise-outer Strang (noise dW/2, full drift flow, noise dW/2) gave Var V 0.067 / 0.144 at Nt = 4 / 8 (erratic, heavy-tail blow-up) and inv_var_mean 11.526 at Nt = 4 (0.8% below exact, against 0.09% for the current scheme); Lie ordering with noise last gave Var V of order 1e3-2e4 and inv_var_variance 53.0 (17% off, out of tolerance). So the V-variance bias cannot be lowered at the contract Nt = 4 without disturbing the gated functionals; `solver.py` is unchanged (identical to `solver.scored.py`).

## Results

Run: `uv run python solver.py`, seed 42, dt = 0.025 (Nt = 4), T = 0.1.

| num_paths | mean V(T) | var V(T) (ddof=1) | inv_var_mean (se) | inv_var_variance (se) |
|---|---|---|---|---|
| 200000 | 0.129026 | 0.012277 | 11.63357 (0.0150) | 45.1089 (0.192) |
| 50000 | 0.128977 | 0.012255 | 11.64778 (0.0300) | 44.9230 (0.374) |

- Exact references (spec): inv_var_mean = 11.62279, inv_var_variance = 45.23511. At 200000 paths the errors are +0.09% and -0.28%, far inside the 5% / 10% tolerances. The 50000 count differs from the 200000 one by less than 1 se in each functional.
- All terminal V finite and strictly positive (min V = 0.0161 at 200000 paths), with no clipping.
- Hooks checked: explicit `dW` (Nt taken from its shape, dt = T/Nt) and a one-entry `observables` dict both run.
- `V` moments are not graded; V has an infinite 4th moment, so its variance is noisy.

## Evaluation

<metrics>
kind: sde
score: 9
certified: false
provenance: manufactured_partial
estimated_rel_error: 2.071e-03
error_is_estimate: true
observed_order: 0.9101
observed_order_se: 0.0493
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.1152
strong_rel_err_se: 4.501e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 0.2686
invariant_worst_headroom: 0.2922
functional_name: inv_var_variance
functional_rel_tol: 0.1000
functional_rel_error: 9.963e-03
functional_bias_rel: 1.627e-03
functional_se_rel: 8.336e-03
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 3.7260
moment_bias_actionable: true
order_check: true
mc_se_rel: 0.0191
resolved: false
dynkin_z: 0.3628
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 6bddbfe6e4c440e70a9e4dfef829c8606096adfec0123e4279f953bde3e0a8d3
solve_time_s: 0.1050
wall_time_s: 1.4000
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

### Numerical Accuracy
- provenance:              manufactured_partial  (reference route: none. `moment_ode` does not close for V, no `kolmogorov.bounds` are declared, and the spec does not declare the process ergodic, so there is no surrogate. One circularity break is earned, from D1 against a validated operator, and no Tier-B evidence exists. The spec expected `self_convergence`, so `provenance_as_expected` is false. That is not a solver defect and is not scored on.)
- mean_rel_err:            not measured. `moments_ok` is `unavailable` because there is no reference for V. The spec says V moments are not graded.
- variance_rel_err:        not measured, for the same reason.
- mc_se_rel:               0.0191 (variance relative standard error at 50 000 paths).  resolved: **not applicable**. The kernel's detail reads "no reference variance to resolve against", so `resolved: false` here means the check could not run. It is not an MC-inconclusive verdict, and it is not a request for more paths.
- functional_rel_error:    9.96e-03 against functional_rel_tol 0.10 (binding functional `inv_var_variance`). Bias 1.63e-03 + sampling 8.34e-03, so it is limited by **sampling**. The `dt` bias is already about 61 times inside the gate and the remaining term is Monte Carlo noise, which paths or variance reduction would reduce. It is well inside the gate, so no action is needed. `inv_var_mean` is clean on the ladder, with a bias of 2.4e-05 against a 0.05 gate.
- observed_order:          0.910 +/- 0.049 (expected 0.5, one-sided below the declared floor). The median over paths is 0.980. This is above the floor and is flagged `strong_order_above_band`, which is never charged. `strong_rel_err` is 0.115 +/- 0.0045, ungated because the spec declares no `strong_rel_err_max`.
- weak_order:              1.856 (out of band against the declared 1.0). This is reported only and never scored on. The per-function estimates are 1.86 (x), 1.13 (x^2) and 2.64 (tanh), with large standard errors, so this is noise and not a bonus.
- dynkin:                  ok. z = 0.363 against a family-wise bar of 2.428 on one seed. The check was not marginal (|z - bar| = 2.07 against a 0.7 margin), so the verdict is not seed-sensitive (`dynkin_replicated: false`). Per function: 1/X z = 0.36 (extrapolation order measured at 2.44), 1/X^2 z = -0.20 (order assumed 1, since the finer difference is inside its own noise), X/(1+X) z = 0.35 (order 1.59). The generator is built from the spec's own drift and diffusion, so this confirms the paths integrate the equation in the spec. It cannot catch a drift mis-transcribed from `problem.md`.
- terminal_law:            not declared.
- shape:                   skewness 3.344 +/- 0.042, excess kurtosis 16.24 +/- 0.42 (V at 50 000 paths). It is heavy-tailed, as expected for an inverse-gamma-like V.
- constraints:             finite pass (drift 0), strict_positivity pass (drift 0), martingale pass (drift 0.2686, 1.38 decades inside its bar), estimator_stability pass (drift 0.0051 against a 0.01 bar, 0.29 decades of headroom). The state is not clipped. The `check_solver_file` scan raised no `state_clip` warning, and positivity comes from the exact drift half-flow.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. "no surrogate: the orders, Dynkin and the constraints all hold and the Richardson moments are stable across the ladder". The certification ceiling is also 9 (one circularity break, no Tier-B evidence). `certified: false` is the evidence path's ceiling and not a finding against the solver.

Other findings:
- **Skip vocabulary.** `surrogate_ok`, `moments_ok`, `variance_ok`, `resolved` and `cross_check_ok` are `unavailable` (the inputs do not exist). `cross_plan_agreement` is `unavailable` because the stored comparisons are stale, since a sibling `solver.py` changed. Nothing was `not_run`, and nothing was unresolved apart from the order study's and Dynkin's own per-function abstentions noted above.
- **V-moment dt bias, context only.** The Richardson study puts the V variance at dt = 0.025 at 0.01257, against an extrapolated 0.02003 (bias 37% of the value, 3.7 times the pipeline-default 10% tolerance). The mean bias is 2.7%, within the 5% default. The spec says V moments are not graded, so this does not enter the score. It does show the scheme is far from asymptotic for V's tail at Nt = 4, and that the gated functionals sit in U = 1/V space, where the scheme is nearly exact.
- **Consistency with the exact values.** The kernel does not use them as a reference, because the spec could only pass them through ungated invariants. At 50 000 paths the solver's functionals are `inv_var_mean` 11.648 (+0.21% against the exact 11.6228) and `inv_var_variance` 44.923 (-0.69% against the exact 45.2351). Both are inside their sampling bars and far inside 5% and 10%. This corroborates the result and is not certification.
- **Formulator-side observation, not a solver defect.** The exact references for the graded functionals were recoverable (the CIR law of U), and the spec records them under `functional_references`. Its requirements ledger (R10) flags that the functionals vocabulary has no field to carry them into the gated check. The result is that the plan is graded by `dt`-ladder self-convergence plus D1 and lands on `manufactured_partial` (cap 9) when an exact-referenced functional could have supported a higher tier. The spec acknowledged this and it was not an omission. It is a vocabulary gap worth feeding back.

### Feedback for solver
- None needed. There is no failing check. The score is 9 and not 10 because of the evidence path (one circularity break, no surrogate), and no change to `solver.py` can move it.
- `SOLUTION.md` and `solver.py` agree. The scheme is Strang splitting in Z = V^(-1/2) with an exact drift half-flow and an additive noise shift. It consumes the supplied `dW` exactly and takes `Nt` from its shape. The declaration of `scheme_family: other` with no `exact_sampling_components` is correct, so no cap was applied.
- Optional, if more headroom is wanted: the functional error of 9.96e-03 is nearly all sampling noise (8.34e-03), so extra paths or an antithetic variance reduction would be the only lever. The plan's note that the harness's differ-and-agree check assumes iid sampling at each count argues against antithetics, so the current choice is reasonable.

</review>
