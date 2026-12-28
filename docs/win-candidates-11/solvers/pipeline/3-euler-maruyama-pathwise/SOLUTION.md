---
id: 3
plan_slug: euler-maruyama-pathwise
scheme: euler-maruyama
scheme_family: euler-maruyama
exact_sampling_components: 1
strategy: Exact chain switch times give Tau exactly. X is stepped by Euler–Maruyama on M Brownian-bridge substeps per supplied increment, with occupation-weighted volatility. The hinge is the plain pathwise payoff average over the simulated (X, Tau), the fully discretised cross-check with no conditional formula in it.
---

## SDE Reference

State `(X, Tau)`. `J` is a hidden two-state chain: it must be simulated but is not returned.

```
dX   = mu * X dt + sigma(J(t)) * X dW,        X(0)   = X_0
dTau = 1{J(t) = 1} dt,                         Tau(0) = 0
J on {0 (low), 1 (high)}, J(0) = 1. It leaves 1 at rate r_hi and leaves 0 at rate r_lo,
independent of W.
sigma(1) = sigma_hi,  sigma(0) = sigma_lo
At maturity: X(T) <- X(T-) * exp(a*U) / m_a,  U ~ Uniform(0,1), one draw per path,
             m_a = E[exp(aU)] = (exp(a) - 1)/a
```

| parameter | value | parameter | value |
|---|---|---|---|
| X_0 | 1.0 | r_hi | 1.6 |
| mu | 0.03 | r_lo | 2.4 |
| sigma_hi | 0.46 | a | 0.08 |
| sigma_lo | 0.14 | K | 1.25 |
| J_0 | 1 (high) | corridor | [tau_lo, tau_hi] = [0.50, 0.70], closed |
| Tau_0 | 0.0 | T | 1.0 |

The quantity of interest is `hinge = E[ 1{0.50 <= Tau(1) <= 0.70} * (X(1) - K)^+ ]`, where `X(1)` is the post-shock value.

Analytic terminal values: `E[X] = 1.030454533953517`, `Var[X] = 0.1786351383623992`, `E[Tau] = 0.6981684361111266`, `Var[Tau] = 0.07182820926259442`.

Gates: mean rel err < 2%, variance rel err < 6%, `hinge` rel err < 6%. There are two graded calls, at `num_paths = 1_000_000` and `250_000`, both with `dt = 0.01`, `T = 1` and `seed = 42`.

## Numerical Scheme

- **Method**: Euler–Maruyama on X with regime-aware, occupation-weighted volatility. The chain is sampled exactly.
- **dt**: the graded `dt = 0.01` is the **outer** grid only. Use `Nt = max(1, round(T/dt))`, `dt = T/Nt`, and never hardcode a step.
- **Internal substeps**: fixed count `M = 4` per outer step, with `h = dt/M` (start value; set by the refinement test below). Use a fixed `M`, never a pinned `h`.
- **num_paths**: 1_000_000 graded / 250_000 second call. **seed**: 42.
- **T**: 1.0
- **Expected strong order**: 0.5
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (provenance `analytic`). Dynkin is expected to come back `unavailable`: the spec declares no generator for the non-Markov `(X, Tau)`. That caps every plan at 9, uniformly. The hinge is judged by its ladder convergence and its reported `functional_se`.

## The scheme, step by step

1. **Streams.** `rng = np.random.default_rng(seed)`. Then `w_rng, chain_rng, u_rng, sub_rng = rng.spawn(4)`. The consumption of `chain_rng` and `u_rng` must depend only on `num_paths`, never on `dt` or on whether `dW` was supplied.

2. **Chain, exactly, before the time loop.** Build a switch-time table from `chain_rng`:
   - Every path starts in high.
   - Draw holding times in rounds, one exponential per still-active path per round. The rate is `r_hi` for an odd switch number and `r_lo` for an even one.
   - Stop when every path's cumulative time exceeds `T`.

   Evaluate the cumulative occupation `O(t)` at every substep time, working in path batches of about 100k. Set `Tau = O(T)` and **clip it to `[0, T]`**, because `tau_in_range` is a hard gate and roundoff can exceed `T`.

3. **X substeps.** For outer step `n`, take the supplied `dW[:, n]`, or `sqrt(dt)*w_rng.standard_normal` per step if none is supplied. Build `M` bridge sub-increments that sum exactly to it:
   ```
   Z   = sqrt(h) * sub_rng.standard_normal((B, M))
   dWs = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n+1] / M
   ```
   On substep `j`:
   ```
   occ = O(t_{n,j+1}) - O(t_{n,j})
   s2  = sigma_lo**2 + (sigma_hi**2 - sigma_lo**2) * occ / h
   X   = X + mu*X*h + sqrt(s2)*X*dWs_j
   ```
   Never allocate a `(1e6, 100)` float64 array (800 MB). Accept a supplied `dW` of shape `(num_paths, Nt)` or `(num_paths, Nt, 1)`.

4. **Shock.** `U = u_rng.random(num_paths)`. Then `X = X * exp(a*U) / m_a`.

5. **Hinge, pathwise.**
   ```
   payoff = 1{0.50 <= Tau <= 0.70} * max(X - K, 0)
   hinge  = mean(payoff)
   functional_se["hinge"] = std(payoff, ddof=1) / sqrt(num_paths)
   ```
   This estimator uses no closed-form conditional law, and that independence is its purpose. It reads the stepped X and the simulated Tau jointly, so it is the one hinge value whose agreement with a law-based estimate counts as a genuine cross-family check.

   Its per-path CV is about 6.2, giving about 0.6% relative SE at 1e6 paths and 1.2% at 250k. That is well inside the 6% gate, but it is the noisiest of the possible estimators.

6. **Return** `terminal_paths = column_stack([X, Tau])` with shape `(num_paths, 2)`, plus:
   - `empirical_mean` and `empirical_variance` (`ddof=1`), each as a list of 2 floats
   - `functionals = {"hinge": float}` and `functional_se = {"hinge": float}`
   - `num_paths`, `dt`, `T`
   - `path_integrals` if `observables` is given

   For `observables`, apply the trapezoid rule on `phi(state)`, where `state` has shape `(num_paths, 2)` and holds pre-shock X and `O(t)`. Signature: `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.

## Implementation Notes

- **Choosing M.** Hold the chain, U and the outer `dW` fixed. Run M = 4, 8, 16 and take the first M past which `E[X]`, `Var[X]` and the hinge each move by less than 1/20 of their gate (0.1%, 0.3% and 0.3% relative). Under these common random numbers the differences isolate the dt bias from the sampling noise. Record the numbers in Results.

  An a priori estimate: the EM second-moment bias is about `T*(2mu + sigma^2)^2*h/2`, which gives about 2.6e-3 relative variance error at h = 0.01 in the high regime and about 6e-4 at M = 4. The measurement decides, not this estimate.
- **Declared fields.** `exact_sampling_components: 1` because Tau comes from exact switch times and is never stepped with the supplied increments. X is **not** declared: it is stepped with `dW`, and the order study should measure it at about 0.5.
- **Sanity checks to print:**
  - the empirical corridor fraction, about 0.2038
  - the fraction with `Tau == 1`, about `exp(-1.6) = 0.2019`
  - `E[e^{-mu T} X]`, which should be about 1 (a non-gated martingale invariant)
- **Two-count gate.** Every reported quantity must differ between the 1e6 and 250k calls, and agree within the noise those counts imply. Print `|Δhinge| / sqrt(se1² + se2²)`.
- **Constraints, all of them hard gates:**
  - all entries finite
  - `X > 0`: an EM step would need `dWs < -1/sigma ≈ -2.2`, about 40 sd at `h = 0.0025`. Assert it anyway.
  - `0 <= Tau <= T`, which needs the clip
- No boundary is declared. The corridor discontinuity is evaluated on the exact `Tau`, so there is no monitoring error. The `(X - K)^+` kink is weak-order-benign for EM at this `h`.
- numpy and stdlib only (no scipy). Do no work at import.

## Results

`solver.py` run at the graded arguments (`dt = 0.01`, `T = 1`, `seed = 42`), M = 4 substeps per outer step (h = 0.0025). Components are (X, Tau).

| num_paths | mean X | mean Tau | var X | var Tau | hinge (se) |
|---|---|---|---|---|---|
| 1,000,000 | 1.030924 | 0.698260 | 0.179434 | 0.071610 | 0.016280 (1.01e-4) |
| 250,000 | 1.029231 | 0.698881 | 0.177487 | 0.071674 | 0.015983 (1.99e-4) |
| exact | 1.030455 | 0.698168 | 0.178635 | 0.071828 | -- |

Relative errors at 1e6 paths: mean X 0.046%, mean Tau 0.013%, var X 0.447%, var Tau 0.303% (gates 2% / 6%). At 250k: mean X 0.119%, var X 0.643%. Hinge relative SE 0.62% (1e6) and 1.24% (250k), against a 6% gate.

Sanity checks (1e6): corridor fraction 0.2048 (about 0.2038), P(Tau = 1) 0.2014 (exp(-1.6) = 0.2019), E[exp(-mu T) X] = 1.00046. Two-count gate: |dhinge| / sqrt(se1^2 + se2^2) = 1.33, so the two counts differ and agree within noise.

M refinement (1e6 paths, same chain, U and outer dW; only the bridge noise differs):

| M | mean X | var X | hinge |
|---|---|---|---|
| 4 | 1.030924 | 0.179434 | 0.016280 |
| 8 | 1.030963 | 0.179542 | 0.016279 |
| 16 | 1.030916 | 0.179538 | 0.016280 |

Largest move from M = 4 to any finer M: mean 0.0045%, variance 0.060%, hinge 0.0089%, against thresholds of 0.1%, 0.3%, 0.3%. M = 4 is kept. The remaining 0.45% variance error is mostly sampling noise (var X sampling s.e. at 1e6 paths is of the same order), not dt bias.

Hooks checked: an explicit `dW` (shape `(N, Nt)`) sets `dt = T/Nt` and reproduces bit-identically; `observables` receive `(N, 2)` states (pre-shock X, O(t)) and return `path_integrals`. Runtime is about 14 s at 1e6 paths and 4 s at 250k.

## Evaluation

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 6.426e-03
error_is_estimate: false
observed_order: 0.4991
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0786
strong_rel_err_se: 6.280e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 1.848e-03
invariant_worst_headroom: 0.2545
reference_outcome: validated
mean_rel_err: 1.187e-03
variance_rel_err: 6.426e-03
functional_name: hinge
functional_rel_tol: 0.0600
functional_rel_error: 0.0209
functional_bias_rel: 8.492e-03
functional_se_rel: 0.0124
functional_limited_by: both
accuracy_seeds: 16
accuracy_seed_median_rel_error: 4.028e-03
accuracy_seed_median_se_rel: 4.982e-04
accuracy_refined_num_paths: 1000000
accuracy_refined_rel_error: 4.474e-03
accuracy_refined_se_rel: 5.205e-03
order_check: unresolved
mc_se_rel: 5.199e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 7e6ff30b64404122abaaef219b63cf8d3d93856d6fe47af26a1a28ae4b4f5feb
solve_time_s: 3.9950
wall_time_s: 91.5700
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated; the surrogate route was not needed, so `surrogate_ok` is `unavailable`, which is not a failure)
- mean_rel_err:            X 1.19e-03 +/- 2 x 8.43e-04 (relative half-width 1.6e-03), Tau 1.02e-03 +/- 2 x 5.35e-04; gate 2%. Pass on both components.
- variance_rel_err:        X 6.43e-03 +/- 2 x 9.23e-04 (relative half-width 1.0e-02), Tau 2.15e-03 +/- 2 x 1.65e-04 (relative half-width 4.6e-03); gate 6%. Pass on both.
- mc_se_rel:               5.2e-03   resolved: true (per-component CI widths 1.03e-02 and 4.6e-03 against the 3e-02 bar, ci_mult 2.0). The comparison decides; this is a real pass and not an MC-inconclusive one.
- accuracy seed study:     16 seeds, median variance error 4.03e-03 +/- 5.0e-04 (p10 2.6e-03, p90 6.5e-03). At 1e6 paths the error is 4.47e-03 +/- 5.2e-03. The graded-seed 6.4e-03 is a typical draw, not a lucky or an unlucky one.
- functional_rel_error:    2.09e-02 against functional_rel_tol 6.0e-02 (bias 8.49e-03 + sampling 1.24e-02 -> limited by both, binding functional hinge). hinge = 0.01598 at the evaluated count. Inside the gate by 2.9x, so this is not a defect. Caveat on the bias term below.
- observed_order:          X (component 0) 0.4991 +/- 0.0128 (expected 0.5, one-sided below the declared floor). Tau (component 1) abstained.
- weak_order:              indeterminate, at the noise floor (all three test functions flagged "at the noise floor, or not shrinking")
- dynkin:                  unavailable. The spec's `drift_expression` is guidance prose, so no generator can be built (`dynkin_replicated: false`, one seed, which more seeds cannot change). See the feedback.
- terminal_law:            not declared (`terminal_law: null` in the spec, with a stated reason)
- shape:                   X skewness 1.469 +/- 0.023, excess kurtosis 4.758 +/- 0.294; Tau skewness -0.598 +/- 0.003, excess kurtosis -0.679 +/- 0.006. These are context only, since no law is declared.
- constraints:             finite pass, x_positive pass, tau_in_range pass (all three gates drift 0.0); martingale pass (drift 1.19e-03 against bar 2.13e-03, headroom 0.25 decades, the tightest, and it is the same 1.19e-03 as the X mean error); estimator_stability pass (1.85e-03 against 1e-02). No gate violation.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every moment is within tolerance and resolved, but `dynkin_ok` never reached a verdict, and the rubric holds that at 9. The Tier A certification ceiling is 10 and did not bind.

### What the checks did and did not establish
- **Order check, `orders_ok: "unresolved"`.** This is an abstention by the estimator, not a defect and not scored on. The plan declares `exact_sampling_components: 1`, and the Tau pathwise difference is exactly zero (`roundoff_floor` 7e-13), so there is no ratio to take on that component. The declaration is correct and it is a case of the non-consumption test: Tau comes from exact chain switch times drawn from `chain_rng`. X is the component that consumes `dW`, and on X the order is 0.4991 +/- 0.0128 with `orders_ok: true`. That reading matches the 0.5 the spec gives for every scheme here, Milstein included, because of regime switches that fall inside a step. So the solver does consume the supplied increments, the CRN ladder worked on X, and the near-zero-order worry does not apply.
- **Hinge bias term.** The ladder's hinge increments d21 = 1.335e-4 and d10 = 1.351e-4 are the same size, with observed order 0.017 and `order_rejected: true`. They are not shrinking with dt, at 20 000 ladder paths. So the 8.5e-03 "bias" is most likely the ladder's own sampling noise on a quantity with a per-path CV near 6, and is not a measured dt bias. The plan's own M-refinement points the same way: hinge moves 0.0089% between M = 4 and M = 16 at 1e6 paths, and the moment-bias study reads `bias_rel` 0 for both graded moments (`actionable: false`). I would not ask for a smaller dt on this evidence. The sampling term, 1.24e-02 at 250 000 paths, is what actually binds, and halves to about 6e-03 at the 1e6 graded count.
- **Strong error.** `strong_rel_err` 0.0786 +/- 6.3e-04 (reverse-triangle bound 0.1006, order used 0.472) is reported only. The spec declares no `strong_rel_err_max` and the route is not pathwise-graded, so it is not gated.
- **Cross-plan agreement, cross_check and surrogate_ok.** All `unavailable`: no sibling plan was cached for comparison, the spec declares no ordering relation, and the analytic route was enough. None of these is a pass, and none counts against the plan.
- **State clips.** The two `np.clip` / `np.maximum(.., 0)` calls on the occupation segments and on `Tau` are guards on a quantity bounded by construction, with `tau_in_range` drift 0.0 and `x_positive` drift 0.0. The coefficient clip is inside the square root (`np.sqrt(np.maximum(s2, 0))`), the endorsed form. No hidden excursion.
- **Cap check.** `SOLUTION.md` describes Euler-Maruyama with Brownian-bridge substeps on X and an exact chain for Tau. `solver.py` implements exactly that, with a plain pathwise hinge, so no agent cap applies.

### Feedback for solver
- No change is needed for the score. The 9 comes from `dynkin_ok: "unavailable"`, which is a property of the spec and not of this solver (below), and nothing in `solver.py` can move it. Moments, constraints, invariants, the X strong order (0.4991 +/- 0.0128) and the hinge gate (2.09e-02 against 6e-02) are all clean.
- The one margin worth knowing about is the `martingale` invariant, at 0.25 decades of headroom (drift 1.19e-03 against a bar of 2.13e-03). That is sampling noise in `E[exp(-mu T) X(T)]` at 250 000 paths, and it is the same number as the X mean error. It tightens by 2x at the 1e6 count and needs no code change.
- If hinge precision is ever the goal, the lever is variance, not dt. This plan is deliberately the plain pathwise estimator with a per-path CV near 6, and that is its stated purpose as the cross-check. A sibling plan that conditions on the chain path is where the variance is removed. Do not fold it into this plan, because that would defeat the independence the plan claims.

### Note for the formulator / kernel (not the solver)
- `verification.generator` is deliberately absent, `drift_expression` is prose, and the spec's own `dynkin_note` records this as a gap and predicts exactly this outcome: Dynkin `unavailable`, capping every plan at 9 under the analytic rubric. It happened as predicted and applies uniformly. The same note names a J-free route (test functions `phi(X, Tau) = X^p exp(-c p (p-1)/2 Tau)`, whose generator involves no regime), and that would need a kernel route that does not exist yet. It is a recorded gap and not an omission, but it is also the only thing standing between this plan and a 10, and a clean solver cannot clear it.
- Also from the spec: it says the moment ODE closes exactly and agrees with the closed forms to 1e-12, so the surrogate route would have been available had the analytic one not been. Nothing was missed there.

</review>
