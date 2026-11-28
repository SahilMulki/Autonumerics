---
id: 3
plan_slug: step-increment-conditional-expectation
scheme: step-increment-conditional-expectation
scheme_family: other
levy_area_treatment: conditional-mean
strategy: The best scheme that uses only the step increments dW (each iterated integral replaced by its conditional expectation given dW), run as the Clark-Cameron control; strong order 1/2 and expected to miss the 2% pathwise gate.
---

## SDE Reference

Two-dimensional Ito system, two **independent** Brownian motions W1, W2:

```
dS(t) = mu dt + dW2(t),     S(0) = S_0
dU(t) = S(t) dW1(t),        U(0) = U_0
```

| Parameter | Value |
|---|---|
| `S_0` | 1.0 |
| `U_0` | 0.0 |
| `mu`  | 1.0 |
| `T0`, `T` | 0.0, 1.0 |

- State order: `(S, U)`; `terminal_paths[:, 0] = S`, `terminal_paths[:, 1] = U` (the contract's `(X, Y)`).
- Drift `[mu, 0]`. Diffusion matrix, rows `(S, U)`, columns `(W1, W2)`: `[[0, 1], [S, 0]]`.
- **Channel convention:** `dW[..., 0] = W1` (drives U), `dW[..., 1] = W2` (drives S).
- Exact moments at `T = 1`: `E[S] = 2`, `Var(S) = 1`, `E[U] = 0`, `Var(U) = 17/6 = 2.8333`,
  `Cov(S, U) = 0`. General `t`: `E[S] = S_0 + mu t`, `Var(S) = t`, `E[U] = U_0`,
  `Var(U) = S_0^2 t + S_0 mu t^2 + mu^2 t^3/3 + t^2/2`. U is a Gaussian variance mixture (excess
  kurtosis about 1.36), not Gaussian.

## Numerical Scheme

- **Method**: one-step conditional-expectation scheme. The exact one-step increment of U is
  `S_n dW1 + I_(2,1) + mu*I_(0,1)`; this scheme replaces each iterated integral by its
  conditional mean given the step increments,
  `E[I_(2,1) | dW] = 0.5*dW1*dW2` and `E[I_(0,1) | dW] = 0.5*dt*dW1`. That is the L2-optimal
  one-step use of `dW` alone, so it attains the smallest constant the Clark–Cameron bound allows
  for this step, and equals the trapezoidal (Heun) rule on the U row.
- **dt**: 0.04 (`Nt = 25`). This is the harness's graded step; do not change it.
- **num_paths**: 10400 (kernel moment evaluation); the harness calls with 1000.
- **seed**: 42
- **T**: 1.0
- **Update, per step n**:

  ```
  S_{n+1} = S_n + mu*dt + dW2_n                                   (exact)
  U_{n+1} = U_n + S_n*dW1_n + 0.5*dW1_n*dW2_n + 0.5*mu*dt*dW1_n
          = U_n + 0.5*(S_n + S_{n+1})*dW1_n                       (same thing)
  ```

- **Milstein correction**: the spec's correction term is `I_(2,1) = 0.5*dW1*dW2 - A_12`. This
  plan deliberately uses only its conditional mean `0.5*dW1*dW2` and drops the Levy area `A_12`,
  so it is **not** a Milstein scheme and does not claim Milstein's order. `dW_sub` is accepted by
  the signature and **not read**.
- **Expected strong order**: 0.5 (the Clark–Cameron rate for any scheme using only `dW`)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`analytic_moments`, validated against the closed
  moment ODE in `verification.moment_ode`), Dynkin on `U^2`, `S*U`, `tanh(U)`; the pathwise
  relative strong error from the CRN ladder is the ranking signal.

### Predicted accuracy

The missing Levy area has variance `dt^2/4` per step, so summed over `1/dt` steps it leaves an
RMS pathwise error of `sqrt(dt)/2 = 0.10`, plus a negligible `mu*dt/sqrt(12)` from the
drift-diffusion term: **about 6.0% relative** to `sqrt(E[U_T^2]) = 1.683`. Plain Euler–Maruyama,
which drops `I_(2,1)` entirely, sits at `sqrt(dt/2)` -> about 8.4% (the spec's measured value).
Either way the 2% gate is missed by a factor that halving `dt` does not close: reaching 2% at
strong order 1/2 needs `dt` about 0.0045, nine times finer than the graded step.

This plan is the control. Its job is to show, on the same Brownian path and the same kernel,
that the step increments alone cannot reach the gate, and to give a pathwise-independent family
whose terminal moments must still agree with the exact ones.

## Implementation Notes

- **Use only `dW`.** Do not read `dW_sub`, do not draw any randomness when `dW` is given, and do
  not sub-step. Take `Nt = dW.shape[1]`, `dt = T / Nt`. Without `dW`:
  `Nt = max(1, round(T / dt))`, `dt = T / Nt`, and draw `dW` of shape `(num_paths, Nt, 2)` with
  `np.random.default_rng(seed)` scaled by `sqrt(dt)`.
- **S is integrated exactly** by `S_{n+1} = S_n + mu*dt + dW2_n`. That consumes the supplied
  `dW2`; it is exact *integration*, not exact *sampling*, so no `exact_sampling_components` is
  declared. The kernel abstains on component 0 at roundoff automatically.
- **Why no exact-transition or conditional-Monte-Carlo leg.** `verification.terminal_law` gives
  `S_T ~ Normal(S_0 + mu T, T)`, and U is conditionally Gaussian given the W2 path. Both would be
  the right move on a distribution-graded problem; here the grade is **path by path** against a
  reference driven by the same Brownian path, so drawing S from fresh randomness or integrating U
  out replaces the path the reference was built on and fails the gate however exact the law.
- **Order band.** `scheme_family: other` on a spec that declares `expected_strong_order: 0.5`
  puts this plan on a two-sided band at 0.5. A measured order near 1.0 would mean `dW_sub` is
  being read; near 0.0 would mean `dW` is not being consumed.
- **Memory.** `dW_sub`, if passed, is up to 1.065 GB; never copy or reduce it.
- **Signature.** `solve_sde(num_paths, dt, T, seed=42, dW=None, dW_sub=None, observables=None)`.
  The trailing `observables` keyword is optional and keeps the harness's call valid; it powers the
  Dynkin check: for each `phi` in `observables`, accumulate `0.5*(phi(X_n) + phi(X_{n+1}))*dt`
  per path on the step-level states (`X` of shape `(num_paths, 2)`) and return them under
  `path_integrals`.
- **Return**: `terminal_paths` shape `(num_paths, 2)` in `(S, U)` order; `empirical_mean` and
  `empirical_variance` (`ddof=1`) as lists of two floats; also `num_paths`, `dt`, `T`.
- numpy and the standard library only; no work at import time.
- **Channel order is an ambiguity (R16).** `problem.md` does not state which last-axis index is
  W1; the spec fixes `0 = W1`, `1 = W2`. Follow it exactly.
- **Known kernel limit.** The kernel does not certify against `strong_rel_err_max = 0.02`, so
  this plan is expected to score 9 uncertified despite failing the real gate. It must be
  separated from a passing plan by `strong_rel_err` in the ranking, and must never be shipped
  over a plan whose `strong_rel_err` is below 0.02.

## Results

Run: `solve_sde(num_paths=10400, dt=0.04, T=1.0, seed=42)` (Nt = 25, dW drawn as one (10400, 25, 2) block, dW_sub not read).

- Empirical mean (S, U): [2.002703, -0.013054]  (exact: [2, 0])
- Empirical variance (S, U): [0.993979, 2.879848]  (exact: [1, 2.8333])
- Variance rel. error on U: about 1.6%. The `dW=` and `observables=` hooks both ran (dt = 0.04; path_integrals shape (1000,)).
- Pathwise strong error is expected to be about 6% (strong order 0.5), so this plan is the control and misses the 2% gate.

## Evaluation

See the review below.

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 0.0142
error_is_estimate: false
observed_order: 0.5027
observed_order_se: 0.0248
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.1531
strong_rel_err_se: 1.865e-03
strong_rel_err_tol: 0.0200
strong_rel_err_component: 1
design_order: 0.5000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0283
invariant_worst_headroom: 0.0650
reference_outcome: validated
mean_rel_err: 4.770e-03
variance_rel_err: 0.0142
moment_bias_binding: variance
moment_bias_frac_tol: 0.0764
moment_bias_actionable: false
order_check: true
mc_se_rel: 0.0182
resolved: true
dynkin_z: 1.5108
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 1b35f32dc71a8406ab4e14ce33911961d5109cbed8f0a6f585c0a6edbc5aadba
solve_time_s: 1.5310
wall_time_s: 13.8000
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

### Numerical Accuracy
- provenance:              analytic  (analytic_moments, reference validated against the spec's moment ODE)
- mean_rel_err:            S 4.77e-03 (tol 0.05; 1.9905 vs 2, se 0.0097); U absolute 0.0283 vs 0 (se 0.0164, 2.53 x se = 0.0415 > 0.0283, within the family-wise bar)
- variance_rel_err:        S 1.42e-02 (se 0.0137); U 1.13e-02 (2.8013 vs 2.8333, se 0.0509), tol 0.10; worst 1.42e-02
- mc_se_rel:               0.0182   resolved: true (U ci_width_rel 0.0359 against a 0.05 bar, at 10400 paths)
- functional_rel_error:    not declared by the spec (functionals_ok unavailable)
- observed_order:          0.5027 +/- 0.0248 (expected 0.5, one-sided below the declared floor; median order 0.487)
- weak_order:              indeterminate, at the noise floor
- dynkin:                  ok, z = 1.51 against bar 2.43, one seed; dynkin_replicated false, so this plan was not marginal
- terminal_law:            S only: KS 0.00435 vs critical 0.00875, standardized, passes
- shape:                   U skewness 0.059 +/- 0.048, excess kurtosis 1.43 +/- 0.14 (spec says about 1.36; consistent)
- constraints:             finite true (gate); martingale true (non-gate, drift 0.0283 against bar 0.0328, headroom 0.065 decades, thin but within its CI)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                strong_gate_not_measured. The spec declares a pathwise gate strong_rel_err_max = 0.02. The kernel's strong error (0.153) is a self-convergence estimate for ranking only, so the gate cannot be evaluated and the plan is capped at 9, uncertified.

Read this 9 carefully. It is a kernel limit, not a pass. The measured strong_rel_err on U is 0.1531 +/- 0.0019, about 7.7 times the 2% bar. The plan's own SOLUTION.md predicted this and declares itself a control. The moments are right at every dt, and the pathwise gate would fail in the real harness.

### Feedback for solver
- The scheme does what it claims. It consumes `dW` exactly, takes `Nt = dW.shape[1]`, draws no randomness when `dW` is given, and the order reads 0.503 +/- 0.025 against the claimed 0.5. `reported_moments_agree` holds to 7e-15. No defect to fix in `solver.py`.
- Moment, Dynkin, terminal-law and constraint checks all pass, with the MC resolved. Nothing here needs more paths.
- The pathwise error on U is 15.3% (se 0.19%) against the 2% gate. That is worse than your 6% prediction and also worse than the spec's 8.4% Euler figure, because the kernel's self-convergence estimator is a different statistic. Either way, no `dW`-only scheme closes the gap, since Clark-Cameron bounds it below by c*sqrt(dt). Halving dt cannot reach 2% at order 1/2.
- If a plan that passes the real gate is wanted, it must read `dW_sub` and build I_(2,1) from it, with `I_(0,1)` replaced by 0.5*dt*dW1 (not assembled exactly, which would make the U update sub-grid Euler and be excluded as a step bypass). The spec records that this reads strong order about 0.97 and strong_rel_err about 0.0124. Keep the current solver as the control. Do not ship it over a plan whose strong_rel_err is below 0.02.
- The plan's `scheme_family: other` with `levy_area_treatment: conditional-mean` is correct, and no `exact_sampling_components` is needed because S is integrated with the supplied `dW2`.

</review>
