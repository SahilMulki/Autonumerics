---
id: 3
plan_slug: euler-maruyama
scheme: euler-maruyama
scheme_family: euler-maruyama
strategy: Euler-Maruyama on the supplied dW (dW_sub unused) with the U step's within-step S motion replaced by its conditional means given dW (0.5*dW1*dW2 and 0.5*mu*dt*dW1); the order-0.5 pathwise control with an 8x smaller Var U bias; still expected to miss the 2% pathwise gate.
---

## SDE Reference

Two-dimensional Ito system, two **independent** Brownian channels; state (S, U) in that column order.

    dS = mu dt + dW2,        S(0) = S_0 = 1
    dU = S dW1,              U(0) = U_0 = 0

- Parameters: `mu = 1.0`, `S_0 = 1.0`, `U_0 = 0.0`, `T = 1.0`
- Noise channels: `dW[..., 0] = dW1` (drives U), `dW[..., 1] = dW2` (drives S)
- Drift: `[mu, 0]`
- Diffusion matrix (rows S, U; columns W1, W2): `G = [[0, 1], [S, 0]]`
- Analytic moments at T = 1: E[S] = 2, Var S = 1; E[U] = 0, Var U = 17/6 = 2.8333.

## Numerical Scheme

- **Method**: Euler-Maruyama
- **dt**: 0.04 (the contract step; `Nt = max(1, round(T/dt)) = 25`, `dt = T/Nt`). Take `Nt = dW.shape[1]`.
- **num_paths**: 12000 for the plan's own runs (`evaluation_thresholds.num_paths`); the graded call is
  `solve_sde(num_paths=1000, dt=0.04, T=1, seed=42)`
- **seed**: 42
- **T**: 1.0
- **Step** (per step k, vectorised over paths):

      U <- U + (S + 0.5*mu*dt) * dW1 + 0.5 * dW1 * dW2            # S is the left endpoint S_k
      S <- S + mu*dt + dW2                                        # update S AFTER U

- **Milstein correction**: not applied (this is the control). The two added terms are conditional
  means given `dW`: `E[I_(2,1) | dW1, dW2] = 0.5 dW1 dW2` and `E[mu I_(0,1) | dW1] = 0.5 mu dt dW1`.
  `dW_sub` is accepted in the signature and ignored, so the Levy area stays dropped.
- **Expected strong order**: 0.5 (spec `expected_strong_order`)
- **Expected weak order**: 1.0
- **Predicted pathwise error at dt = 0.04**: the dropped `I_(2,1)` term gives RMS on U ≈ sqrt(dt/2)
  ≈ 0.14, i.e. ≈ 8% of ||U(T)|| — **expected to fail the 2% pathwise gate**. Distributional moments
  should still be accurate (weak order 1): E[U] = 0 exactly, and E[U_N^2] = sum_k E[S_k^2] dt is a
  left Riemann sum of E[S^2], an O(dt) bias of about -0.08 on Var U = 2.833 (≈ 2.8%, inside the 10%
  variance tolerance).
- **Reference for scoring**: analytic moments (`has_analytic_solution: true`, moment ODE closes
  exactly) for the distributional checks; the graded quantity is the pathwise relative strong error
  against the harness's fine-grid reference on the same Brownian path (< 2%).

## Implementation Notes

- This plan is the discretised baseline that the order study should read at ≈ 0.5; it exists to
  confirm the kernel separates the Lévy-area schemes from the scheme that drops them, not as a
  shipping candidate. Do not "improve" it by refining dt — the contract fixes the step.
- U uses S at the left endpoint `S_k`; update U before S.
- S is stepped exactly by `S + mu*dt + dW2`; both components consume the supplied increments, so no
  `exact_sampling_components` declaration.
- No randomness drawn; create `np.random.default_rng(seed)` per the contract but do not use it for
  the path.
- Return `terminal_paths` (num_paths, 2) as [S, U], `empirical_mean` (2 floats),
  `empirical_variance` (2 floats, `ddof=1`). numpy + stdlib only; no work at import.
- No barrier/absorbing boundary is declared; no payoff, so no variance reduction applies.

## Refine cycle 2 (variance bias)

- **Which sub-step carries the bias**: the U update. Under plain EM, E[dU_k^2 | S_k] = S_k^2 dt, but
  the exact value is S_k^2 dt + mu S_k dt^2 + dt^2/2 + mu^2 dt^3/3, because S moves inside the step.
  Summed over 25 steps that is -0.0797 on Var U (the O(dt) left-Riemann bias of E[S^2], measured by
  the kernel at 0.3874 of the variance tolerance).
- **What changed**: the U step now includes the conditional means of the two dropped integrals,
  built from `dW` alone. The `mu` cross term (`mu S_k dt^2`) is restored exactly and the Levy-area
  variance is restored from 0 to dt^2/4 (exact dt^2/2). Moment recursion, exact for this scheme:
  Var U bias -0.0797 -> -0.0101 at dt = 0.04 (8x), -0.0399 -> -0.0050 at 0.02. The residual
  -dt/4 is the Levy-area variance that only `dW_sub` can supply, and using it is plan 1/2's scheme,
  not this control's.
- **Scheme family**: unchanged, `euler-maruyama` (it was `euler-maruyama` before). The added terms
  are conditional means, so the pathwise Levy area is still dropped and the strong order stays 0.5;
  declaring `milstein` would claim order 1.0 that this step does not have. The weak-order gain is
  in the bias above, not in the strong order. No `levy_area_treatment` is declared because none is
  applied.
- The pathwise gate is still expected to fail (strong error dominated by the dropped area,
  unchanged at order 0.5); the Var U bias is what this cycle addresses.

## Results

Run: `solve_sde(num_paths=12000, dt=0.04, T=1.0, seed=42)` (Nt = 25, own dW drawn as one (12000, 25, 2) block).

- Empirical mean (S, U):     [2.003500, -0.027754]   (exact [2, 0])
- Empirical variance (S, U): [0.990220, 2.880890]    (exact [1, 2.8333])

Distributional moments are inside tolerance (Var U +1.7% off, which is MC noise: se about 0.037 at
12000 paths, against a scheme bias of -0.010 from the moment recursion). The explicit-`dW` hook and the one-entry `observables` hook
both ran cleanly. `dW_sub` is accepted and ignored, as planned; the pathwise 2% gate is expected to
fail for this control.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 8
certified: false
provenance: analytic
estimated_rel_error: 7.350e-03
error_is_estimate: false
observed_order: 0.5105
observed_order_se: 0.0350
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.1528
strong_rel_err_se: 2.608e-03
strong_rel_err_tol: 0.0200
strong_rel_err_component: 1
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: false
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0227
invariant_worst_headroom: -0.0402
reference_outcome: validated
mean_rel_err: 4.651e-03
variance_rel_err: 7.350e-03
moment_bias_binding: variance
moment_bias_frac_tol: 0.1029
moment_bias_actionable: true
order_check: true
mc_se_rel: 0.0170
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 815becb0d3988df43ec194cf0df12369329a6032271ceaba8b45544403fa21ae
solve_time_s: 1.3510
wall_time_s: 3.5600
cost_source: cpu
</metrics>

<review score=8>

**Score: 8/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, reference_outcome validated; the spec also declares a closed `moment_ode`, which was not needed)
- mean_rel_err:            S: 4.65e-03 +/- 2.0 x 9.16e-03 (abs se), tol 0.05, pass. U: absolute 2.27e-02 +/- 2.608 x 1.54e-02 (family-wise multiplier for 5 tests; U's reference mean is 0, so the comparison is absolute), bar 0.05, pass.
- variance_rel_err:        S: 7.35e-03 (1.0074 against 1.0) +/- 2.0 x 1.30e-02 (abs se), tol 0.10, pass. U: 1.92e-03 (2.8388 against 2.8333) +/- 2.0 x 4.83e-02 (abs se), tol 0.10, pass.
- mc_se_rel:               1.70e-02   resolved: true (per-component CI width 2.6% and 3.4% against a 5% bar, at 12000 paths). This is not an MC-inconclusive result and more paths would not change the score.
- functional_rel_error:    not declared (the spec has no `functionals`), so the kernel writes no such field. The graded quantity is the pathwise strong error below.
- strong error (graded):   strong_rel_err = 0.1528 +/- 2.6e-03 on U (self-convergence at dt0, bracket [0.137, 0.173]) against `strong_rel_err_max` = 0.02. The kernel's reverse-triangle upper bound is 0.0998 and its point estimate of that bound is 0.0845. Every one of these is 4 to 8 times over the gate, so the bound did not merely fail to decide. The kernel's `strong_gate_not_measured` cap (at 9) reads the bound as "undecided" and did not bind.
- observed_order:          0.5105 +/- 0.0350 (expected 0.5, one-sided below the declared floor; per-component median 0.4976). On target. The plan consumes `dW`. Component 0 (S) abstained as `unresolved` because its ladder differences are at roundoff (7e-16 against a floor of 2e-12): S is integrated exactly, which is a property of the problem and not a defect.
- weak_order:              indeterminate: all three observables (x, x^2, tanh) sit at the noise floor or are not shrinking. Not scored on.
- dynkin:                  not_run (kernel default `run_dynkin: false`). The reason string says "the moments failed against the exact reference", which contradicts the moment table above, where both moments pass. Treat the skip as cost-driven. A skipped check is not a pass and not a failure.
- terminal_law:            S (component 0): KS 6.31e-03 against critical 8.12e-03 (standardized, parametric bootstrap), pass. U (component 1): `unavailable`, because the spec declares `null` for it.
- shape:                   S: skewness -0.0088 +/- 0.0227, excess kurtosis 0.0085 +/- 0.0458 (Gaussian, as it should be). U: skewness 0.0056 +/- 0.0464, excess kurtosis 1.476 +/- 0.148 (U is a Gaussian variance mixture, so a positive excess is expected).
- constraints:             finite: pass (gate). martingale (E[U_T] = 0): pass, drift 0.0227 against bar 0.0401. estimator_stability: FAIL, 0.0110 against bar 0.0100 (headroom -0.040 decades), non-gate. `invariants_ok` is therefore false. See note 4.
- dt bias in the moments:  variance is binding. Graded value 2.8777 against the extrapolated 2.9076 (1.03% shift, 2.14 se on the 2000-path ladder), which is 0.103 of the variance tolerance, flagged actionable but small. The mean shift is 0.35 se and not real. Richardson is stable on both statistics.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. "the variance passes; one of the moment checks folded into `moments_ok` is outside tolerance."

Notes on the score. No cap applied. `SOLUTION.md` describes Euler-Maruyama with two conditional-mean terms and `solver.py` implements exactly that, so there is no mislabel, and no lookup table. The 8 is transcribed unchanged.

1. **What bound the 8, and a mismatch in the kernel's reason text.** The reason string says a moment check is outside tolerance. The detail block says otherwise: mean and variance pass on both components, and the S-component KS passes. The one item folded into `moments_ok` that is not True is the U component's terminal law, which is `unavailable` because the spec supplies `null` for it, so `moments_ok` reads `unavailable`, not False. I am inferring this is what sent the rubric to its 8 row. A solver cannot change it, and it would cost every plan on this problem the same 2 points whatever its scheme.
2. **Formulator point.** U's `terminal_law` is `null` because U is a Gaussian variance mixture that no implemented law covers. That gives every plan on this problem an analytic-path ceiling of 8 for a reason unrelated to the solver. The exact moments and the closed `moment_ode` were both available and agree, so the reference itself is sound. Whether a declared U law (for example a mixture-aware reference) should exist is for the formulator.
3. **The pathwise gate did not lower the score.** The problem is graded path by path (`strong_rel_err_max` 0.02) and this plan misses it by 5 to 8 times. `strong_rel_err_gated` is false in the evidence, so the rubric did not charge it. The 8 therefore says "distributionally correct", not "passes the problem's own criterion". Read the strong-error line above before the score.
4. **The `estimator_stability` failure is probably an artifact of the near-zero mean.** The check divides a batch-means standard error by `|mean(X)|`. U's true mean is 0, so a relative statistic on it cannot settle. I did not isolate which component produced 0.0110, so treat this as likely, not proven. It is non-gate and did not bind the score.
5. **Stale numbers in the plan's own Results section.** The solver's sha256 changed between passes (782a... to 815b...), and the Results block above quotes the earlier run (U variance 2.8809). The kernel's figures here are authoritative.
6. **Sub-increment cap.** The graded run reduced the declared 256 sub-steps per step to 223 to fit the 1 GiB cap at 12000 paths, and the CRN ladder ran at 64. This plan ignores `dW_sub`, so neither affects it.

### Feedback for solver
- The code is correct for what it claims. It consumes the supplied `dW` with `Nt = dW.shape[1]` and recomputes `dt = T/Nt`. It steps U with the left-endpoint S and updates S afterwards, and S is exact. Its reported `empirical_mean` and `empirical_variance` agree with the kernel's recomputation to 3e-15, so `ddof=1` is right. The measured order of 0.5105 +/- 0.035 confirms the dropped Levy area is the only error. Nothing here needs fixing for the distributional checks.
- This plan cannot pass the problem's own gate, and the added conditional-mean terms do not change that. The pathwise error on U is 0.1528 +/- 0.0026 against a 0.02 limit. The dominant error is the dropped iterated integral I_(2,1), which is O(dt^(1/2)) per path. The terms `0.5*dW1*dW2` and `0.5*mu*dt*dW1` are the conditional means given `dW`, so they improve the variance of U (weak error) while leaving the pathwise error at order 0.5. Refining `dt` is excluded by the contract, and more paths do nothing because the error is pathwise and not Monte Carlo.
- To close the gap, a sibling plan needs the Levy area from the supplied `dW_sub`. Add I_(2,1) to the U update, approximated as `sum_j (sum_{i<j} dW_sub[:, k, i, 1]) * dW_sub[:, k, j, 0]`, and drop the `0.5*dW1*dW2` term it replaces. Keep the S update unchanged. The spec's own note puts the remaining error of that scheme near mu*dt/sqrt(3), about 1.4% relative, inside the gate. Integrating the I_(0,1) term from `dW_sub` is excluded by the spec as bypassing the step.
- If a Milstein-style plan declares `scheme_family: milstein`, it must also declare `levy_area_treatment`, because `milstein_ineligible_reason` is `levy_area`. Otherwise the `milstein_claim` cap binds at 8.
- No frontmatter change is needed on this plan. It consumes the increments, so `exact_sampling_components` must not be declared, and the order check passing confirms that.
- The variance bias of about 0.03 at the graded step (1.0% of Var U, 2.1 se) is well inside the 10% tolerance. It is not a defect.

</review>
