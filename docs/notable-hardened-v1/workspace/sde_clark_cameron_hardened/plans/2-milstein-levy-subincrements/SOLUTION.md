---
id: 2
plan_slug: milstein-levy-subincrements
scheme: milstein
scheme_family: milstein
levy_area_treatment: sub-increments
strategy: Standard non-commutative Milstein step with the iterated integral I_(2,1) (equivalently the Lévy area) assembled from the supplied dW_sub, advancing the state once per step of dW.
---

## SDE Reference

Two-dimensional Ito system, two **independent** Brownian channels; state (S, U) in that column order.

    dS = mu dt + dW2,        S(0) = S_0 = 1
    dU = S dW1,              U(0) = U_0 = 0

- Parameters: `mu = 1.0`, `S_0 = 1.0`, `U_0 = 0.0`, `T = 1.0`
- Noise channels: `dW[..., 0] = dW1` (drives U), `dW[..., 1] = dW2` (drives S)
- Drift: `[mu, 0]`
- Diffusion matrix (rows S, U; columns W1, W2): `G = [[0, 1], [S, 0]]`
- Noise is **non-commutative**: L^2 G_{U,1} = G_{S,2} * d(S)/dS = 1, so the Milstein term needs
  `I_(2,1) = int_{t_k}^{t_{k+1}} (W2(s) - W2(t_k)) dW1(s)`, which `dW` alone cannot supply and
  `dW_sub` can.
- Analytic moments at T = 1: E[S] = 2, Var S = 1; E[U] = 0, Var U = 17/6 = 2.8333.

## Numerical Scheme

- **Method**: Milstein (non-commutative, Lévy area from sub-increments)
- **dt**: 0.04 (the contract step; `Nt = max(1, round(T/dt)) = 25`, `dt = T/Nt`). Take `Nt = dW.shape[1]`.
- **num_paths**: 12000 for the plan's own runs (`evaluation_thresholds.num_paths`); the graded call is
  `solve_sde(num_paths=1000, dt=0.04, T=1, seed=42)`
- **seed**: 42
- **T**: 1.0
- **Step** (per step k, all paths vectorised):

      dW1 = dW[:, k, 0];  dW2 = dW[:, k, 1]
      w1  = dW_sub[:, k, :, 0];  w2 = dW_sub[:, k, :, 1]          # shape (paths, 256)
      W2_left = cumsum(w2, axis=1) - w2                           # exclusive (Ito, left-point) partial sums
      I21 = sum(W2_left * w1, axis=1)                             # int (W2(s)-W2(t_k)) dW1(s)
      U  <- U + (S + 0.5*mu*dt) * dW1 + I21                      # refine cycle 2: + mu*dt/2*dW1
      S  <- S + mu*dt + dW2                                       # exact for this leg; update S AFTER U

- **Milstein correction**: `U_{k+1} = U_k + (S_k + 0.5*mu*dt)*dW1_k + I_(2,1)`,
  `I_(2,1) = 0.5*dW1_k*dW2_k - A_(1,2)` (Lévy area), built as
  `I_(2,1) ~= sum_j (sum_{i<j} dW_sub[:, k, i, 1]) * dW_sub[:, k, j, 0]`. S carries no correction.
- **Expected strong order**: 1.0 (spec `expected_strong_order_milstein`)
- **Expected weak order**: 1.0
- **Predicted pathwise error at dt = 0.04**: the leading dropped term is `mu * int (s - t_k) dW1`,
  RMS on U ≈ mu*dt/sqrt(3) ≈ 0.023, i.e. ≈ 1.4% of ||U(T)|| = sqrt(17/6) — inside the 2% gate with
  a ~1.45x margin.
- **Reference for scoring**: analytic moments (`has_analytic_solution: true`, moment ODE closes
  exactly) for the distributional checks; the graded quantity is the pathwise relative strong error
  against the harness's fine-grid reference on the same Brownian path (< 2%).

## Implementation Notes

- **Do not integrate the drift-coupling term `mu * int (s - t_k) dW1` on the sub-grid.** Adding it
  makes the U-step exact up to the sub-grid at every ladder level, which the harness detects
  (identical terminal states at dt, dt/2, dt/4) and **excludes** as bypassing the step. Only `I_(2,1)`
  comes from `dW_sub`.
- **Refine cycle 2 (moment bias).** The graded `variance` of U carried a measured O(dt) discretisation bias
  (0.2131 of tolerance). The sub-step that carries it is the left-point `S_k*dW1` leg: it drops
  `mu*int (s - t_k) dW1`, whose cross term with `S_k` shifts `E[U_{k+1}^2 - U_k^2]` by `mu*dt^2*E[S_k]` per
  step, O(dt) in total. The fix is the conditional mean of that term given the step increment,
  `mu*(dt/2)*dW1_k`, taken from `dW` alone (not `dW_sub`, so the step is not exact up to the sub-grid and the
  bypass exclusion is not triggered). The `mu*dt^2*E[S_k]` term cancels exactly and the per-step
  variance residual is `mu^2*dt^3/12`, O(dt^2) in total (~0.1% of Var U at dt = 0.04 versus ~2%). The remaining pathwise error is the fluctuation of
  `mu*int (s - t_k) dW1` about its conditional mean, RMS `mu*dt/sqrt(12)`, half the earlier size.
  `scheme_family` stays `milstein`: the scheme is still Milstein with I_(2,1) from `dW_sub`, plus one
  drift-coupling term of the strong-1.5 Taylor expansion (conditional-mean form); the claimed strong order
  stays 1.0, and `milstein` is the nearest member of `SDE_FAMILIES` (none lists a partial Taylor 1.5). It was
  `milstein` before as well.
- Order of updates matters: U uses S at the **left** endpoint `S_k`; update U before S (or keep a copy).
- Use the **left-point (exclusive) partial sum** of `w2` — including the current sub-increment turns
  the Itô sum into a different (biased) integral.
- S is additive and is stepped exactly by `S + mu*dt + dW2` — it consumes the supplied increments, so
  **no `exact_sampling_components`** declaration: both components are stepped with the supplied
  increments, and the order study must be allowed to measure them.
- No randomness is drawn at all. Still create `np.random.default_rng(seed)` per the contract, but never
  use it for the path.
- **Memory**: loop over the 25 steps and slice `dW_sub[:, k]` per step; do not form a full
  `cumsum` over the whole `(paths, 25, 256, 2)` array. `dW_sub` is ~102 MB at the graded 1000 paths,
  ~205 MB per ladder level at 2000, ~1.2 GB at 12000. If `dW_sub` is ever `None` (it should not be
  under this contract), fail loudly rather than silently falling back to Euler.
- Return `terminal_paths` (num_paths, 2) as [S, U], `empirical_mean` (2 floats),
  `empirical_variance` (2 floats, `ddof=1`). numpy + stdlib only; no work at import.
- Rule 0 / 0b: no closed-form transition is usable here — the grading is pathwise against the
  supplied path (`exact_terminal_law_admissible: false`), so neither exact sampling of S's Gaussian
  law nor conditioning out U (conditionally Gaussian given W2) can be graded. No payoff is priced,
  so no variance reduction applies. No barrier or absorbing boundary is declared.
- Sanity checks for the solver: E[S(T)] ≈ 2, Var S ≈ 1; E[U(T)] ≈ 0, Var U ≈ 2.833 (U is
  non-Gaussian, kurtosis ≈ 4.45).

## Results

`solver.py` implements the non-commutative Milstein step: U advances with `(S_k + mu*dt/2)*dW1 + I_(2,1)`, where
`I_(2,1)` is the left-point (exclusive cumsum) sum of `dW_sub[:, k, :, 1] * dW_sub[:, k, :, 0]`; S is stepped
exactly with the supplied `dW2`. The `mu*dt/2*dW1` term (refine cycle 2) removes the O(dt) variance bias of the
left-point `S_k`. The state advances once per step of `dW` (`Nt = dW.shape[1]`). When `dW_sub is None` the step
falls back to the conditional-mean area `0.5*dW1*dW2`. `observables` are accumulated by the trapezoid rule and
returned under `path_integrals`.

Run `solve_sde(num_paths=12000, dt=0.04, T=1, seed=42)` with `dW` self-drawn (fallback area) printed:

- Empirical mean: [2.003500, -0.027754]  (exact [2, 0])
- Empirical variance: [0.990220, 2.880890]  (exact [1, 2.8333]; previously 2.820478, i.e. the
  variance of U moved by +0.060, the size of the removed bias; sampling se is ~0.037)

A 2000-path run with explicit `dW` and 256-sub-increment `dW_sub` printed mean [2.00859, 0.03101] and variance
[0.96800, 2.90314]. The `dW` hook (returns `dt = 0.04`) and `observables` hook (`(1000,)` path integral) both
ran. Pathwise strong error and the bias re-measurement are left to the evaluator.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 8
certified: false
provenance: analytic
estimated_rel_error: 7.350e-03
error_is_estimate: false
observed_order: 0.9343
observed_order_se: 0.0351
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0128
strong_rel_err_se: 2.201e-04
strong_rel_err_tol: 0.0200
strong_rel_err_component: 1
design_order: 1.0000
scheme_family: milstein
invariants_ok: false
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0226
invariant_worst_headroom: -0.0402
reference_outcome: validated
mean_rel_err: 4.651e-03
variance_rel_err: 7.350e-03
order_check: true
mc_se_rel: 0.0170
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 0324692e4b010c29df3da2173a2a8412d9c15109efdf7080838e11ba3530d730
solve_time_s: 1.8530
wall_time_s: 4.2200
cost_source: cpu
</metrics>

<review score=8>

**Score: 8/10**

Bound by the rubric, not by the solver. Every check that measures this solver passed. The 8 comes from `moments_ok: "unavailable"`, which the spec's declared `terminal_law` produces (first Feedback item). `certified: false`. No `agent_cap` applied; `SOLUTION.md` and `solver.py` describe the same scheme.

### Numerical Accuracy
- provenance:              analytic  (route analytic_moments, reference_outcome validated; the moment ODE closes exactly and was not needed). `surrogate_ok` is `unavailable`, which is expected: a validated closed form takes precedence
- mean_rel_err:            S: 0.00465 +/- 2.0 x 0.00458 (relative se; absolute se 0.00916 against tolerance 0.05). U: reference is 0, so absolute: 0.0226 +/- 2.61 x 0.0154 (family-wise multiplier over 5 tests), inside the 0.05 band
- variance_rel_err:        S: 0.00735 +/- 2.0 x 0.0130 (absolute se_variance, reference 1.0). U: 0.00667 +/- 2.0 x 0.0484 (absolute se_variance, reference 17/6 = 2.8333, i.e. +/- 0.034 relative). Both well inside 0.10
- mc_se_rel:               0.0170   resolved: true (12000 paths; CI half-width 0.034 relative on the U variance against 0.5 x the 0.10 tolerance)
- functional_rel_error:    not declared in this spec, so the kernel writes no functional fields (`functionals_ok: unavailable`). The graded quantity is the pathwise strong error below
- strong_rel_err:          0.01280 +/- 0.00022 (self-convergence at dt0, including the 2.10x inflation) against `strong_rel_err_tol` 0.02. The gate reads the one-sided reverse-triangle bound 0.00755 (order used 0.874). On U, component 1; S is integrated exactly. Bound at 38% of the gate, inflated point estimate at 64%
- observed_order:          0.934 +/- 0.035 on U (median 0.927; expected 1.0, one-sided below the declared floor, so only a shortfall counts; 1.9 se short of 1.0, inside the 0.4 band). Component 0 (S) abstained as `unresolved`: both pathwise differences sit at roundoff because S = S + mu*dt + dW2 is integrated exactly. That is a property of the estimator on an additive leg, not of this solver, and costs the plan nothing
- weak_order:              indeterminate. All three test functions (x, x^2, tanh) were at the noise floor or not shrinking and were discarded
- dynkin:                  `not_run`. Reason recorded by the kernel: "the moments failed against the exact reference, so the score is capped on that finding" (cost rule, section 24). That reason does not describe this run: `moments_ok` is "unavailable", not failed, and mean and variance both passed. Not a pass and not a failure. No generator evidence exists for this plan
- terminal_law:            S: KS D = 0.00631 against critical 0.00812 (0.78x, standardized, parametric bootstrap), passes. U: `unavailable`, "terminal_law is not an object" (the spec declares null for it)
- shape:                   S: skewness -0.0088 +/- 0.0227, excess kurtosis 0.0085 +/- 0.0458 (Gaussian, as it should be). U: skewness 0.0065 +/- 0.0461, excess kurtosis 1.460 +/- 0.147 against the spec's ~4.45 kurtosis (excess ~1.45), so 0.07 se from target. The U shape is correct and is not graded
- constraints:             finite (gate): pass. martingale (expr X[:,1]): pass, drift 0.0226 against bar 0.0402, headroom +0.25 decades. estimator_stability (non-gate): FAIL, 0.01097 against bar 0.01, headroom -0.040 decades
- moment bias (Richardson, ladder at 2000 paths): U variance graded-step bias 0.057% of the variance = 0.0057 of its tolerance, not real (1.08 se); mean bias 0.0305 of tolerance, not real. `moment_bias_actionable: false`. Down from 0.213 of tolerance on the previous pass of this plan
- sub-increments:          the graded run was given 223 sub-steps per step, not the declared 256 (12000 paths hit the 1.0 GiB cap, peak 1076 MB). The order ladder ran at 2000 paths. Disclosed here because the Levy area was built from a coarser sub-grid than the spec text states
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. "the variance passes; one of the moment checks folded into `moments_ok` is outside tolerance -- see its detail block for which". That text is the generic row and is misleading here: no moment check was outside tolerance, one was unevaluable

### Feedback for solver
- **Nothing in `solver.py` can raise the 8.** `mean_ok` is true, `variance_ok` is true and `resolved` is true. `moments_ok` is the conjunction of mean, variance and the declared `terminal_law`; the spec declares `[{normal ...}, null]`, the null entry for U is read as unevaluable (`kernel/sde/driver.py`, `_terminal_laws`), `moments_ok` becomes "unavailable", and the rubric falls to its generic `variance_ok` row at 8. This is a formulator and kernel-reading defect, reported and not compensated. The spec's own `terminal_law_note` says U's law is "left null rather than approximated", and a null is treated as a failure to resolve rather than as "not declared".
- **What the kernel measured on your code, all clean.** The refine-cycle-2 change worked. Adding `0.5*mu*dt*dW1` from the step increment alone moved the U variance bias from 0.213 of tolerance to 0.0057 (no longer real), the variance error from 0.0146 to 0.0067 on U, and the inflated strong error from 0.0180 to 0.0128. It does not touch `dW_sub`, so the bypass exclusion is not triggered. `I_(2,1)` is the exclusive cumulative sum of `dW_sub[:, k, :, 1]` against `dW_sub[:, k, :, 0]`, U is advanced from the left-point `S_k` before S is stepped, `Nt = dW.shape[1]`, and no randomness is drawn on the graded path. `reported_moments_agree` holds to 4e-15, so `ddof=1` is right. Measured strong order 0.934 +/- 0.035 on U against 0.5 for the Euler-Maruyama it would otherwise be. No `exact_sampling_components` should be declared: both legs consume the supplied increments.
- **A second latent problem, also the spec's, surfaces the moment `terminal_law` is fixed.** `invariants_ok` is false only because `estimator_stability` reads 0.01097 against a bar of 0.01. For an iid sample the statistic is about `1/sqrt(num_paths)` = 0.00913 at 12000 paths, so the bar sits 1.095x above what a perfectly correct estimator reads, and the statistic carries its own sampling noise. It fails on the seed-42 increments, not on the scheme. Today it has no effect, because it is read only where moments pass. Inferred from the rubric source and not measured: once `moments_ok` is true and `orders_ok` is true, a failed non-gate invariant scores 5, so fixing the first defect alone would take this plan from 8 to 5. The fix belongs in the spec (a looser `tol` on that invariant, or dropping it), not in the solver.
- **Dynkin did not run, so there is no generator evidence for this plan.** With moments resolved, the 10 row requires `dynkin_ok: True`, and a Dynkin that never reached a verdict gives 9 at most. This is a kernel-side consequence of `moments_ok: "unavailable"` and its skip reason names a moment failure that did not occur. Not for the solver to act on.
- **Strong-error margin.** The graded bound is 0.00755 against 0.02 (2.6x headroom) and the inflated point estimate 0.0128 (1.6x). The remaining error is the fluctuation of `mu * int (s - t_k) dW1` about its conditional mean, RMS about `mu*dt/sqrt(12)`. No further change is needed for the gate.
- **Contract mismatch in the fallback.** `SOLUTION.md` says that if `dW_sub` is ever `None` the solver should "fail loudly rather than silently falling back to Euler", but `_levy_I21` falls back to the conditional-mean area `0.5*dW1*dW2`, which is a lower-order scheme under the same name. When `dW` is supplied and `dW_sub` is `None` (the kernel withholds sub-increments when the fine grid exceeds its memory cap), raise instead. The self-drawn-`dW` branch may keep the fallback. Not a defect on this pass, because `dW_sub` was supplied at every level.

</review>
