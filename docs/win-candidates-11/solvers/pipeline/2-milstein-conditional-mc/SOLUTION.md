---
id: 2
plan_slug: milstein-conditional-mc
scheme: milstein
scheme_family: milstein
exact_sampling_components: 1
strategy: Exact chain switch times give Tau exactly. X is stepped by Milstein in X-space on M Brownian-bridge substeps per supplied increment, with occupation-weighted volatility on each substep. The hinge is the conditional Monte Carlo average of 1{corridor}(Tau) times the closed-form call price given Tau, with W and U integrated out.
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

- **Method**: Milstein on X with regime-aware, occupation-weighted volatility. The chain is sampled exactly.
- **dt**: the graded `dt = 0.01` is the **outer** grid only. Use `Nt = max(1, round(T/dt))`, `dt = T/Nt`, and never hardcode a step.
- **Internal substeps**: fixed count `M = 4` per outer step, with `h = dt/M` (start value; set by the refinement test below). Use a fixed `M`, never a pinned `h`: a pinned `h` flattens the order ladder.
- **num_paths**: 1_000_000 graded / 250_000 second call. **seed**: 42.
- **T**: 1.0
- **Milstein correction**: `0.5 * s2 * X * (dWs**2 - h)` on X and none on Tau. Here `s2` is the substep's occupation-weighted variance rate below. This is the spec's `0.5*sigma(J_n)**2*X_n*(dW**2 - dt)` with `sigma^2` replaced by its exact substep average.
- **Expected strong order**: 0.5. This is the spec's `expected_strong_order_milstein`. A regime switch inside a step caps every family at 0.5, even though Milstein is order 1 on switch-free steps. Do not claim 1.0.
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (provenance `analytic`). Dynkin is expected to come back `unavailable`: the spec declares no generator for the non-Markov `(X, Tau)`. That caps every plan at 9, uniformly. The hinge is judged by its ladder convergence and its reported `functional_se`.

## The scheme, step by step

1. **Streams.** `rng = np.random.default_rng(seed)`. Then `w_rng, chain_rng, u_rng, sub_rng = rng.spawn(4)`. The consumption of `chain_rng` and `u_rng` must depend only on `num_paths`, never on `dt` or on whether `dW` was supplied. Otherwise the CRN ladder sees a different chain at each level.

2. **Chain, exactly, before the time loop.** Build a switch-time table from `chain_rng`:
   - Every path starts in high.
   - Draw holding times in rounds, one exponential per still-active path per round. The rate is `r_hi` for an odd switch number and `r_lo` for an even one.
   - Stop when every path's cumulative time exceeds `T`.

   From the table, evaluate the cumulative occupation `O(t)` at every substep time. Work in path batches (e.g. 100k paths) to bound memory. Set `Tau = O(T)` and **clip it to `[0, T]`**, because roundoff can push it to `1 + 1e-16` and `tau_in_range` is a hard gate.

3. **X substeps.** For outer step `n`, take the supplied `dW[:, n]`, or `sqrt(dt)*w_rng.standard_normal` per step if none is supplied. Build `M` bridge sub-increments that sum exactly to it:
   ```
   Z   = sqrt(h) * sub_rng.standard_normal((B, M))
   dWs = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n+1] / M
   ```
   On substep `j`:
   ```
   occ = O(t_{n,j+1}) - O(t_{n,j})
   s2  = sigma_lo**2 + (sigma_hi**2 - sigma_lo**2) * occ / h
   X   = X + mu*X*h + sqrt(s2)*X*dWs_j + 0.5*s2*X*(dWs_j**2 - h)
   ```
   Using the exact substep-average variance keeps X's integrated variance consistent with the exact `Tau`. That consistency matters, because the hinge couples the two. Freezing `J` at the substep start would instead add a systematic error on switching substeps.

   Never allocate a `(1e6, 100)` float64 array (800 MB). Generate per step, in path batches. Accept a supplied `dW` of shape `(num_paths, Nt)` or `(num_paths, Nt, 1)`.

4. **Shock.** `U = u_rng.random(num_paths)`. Then `X = X * exp(a*U) / m_a`.

5. **Hinge by conditional Monte Carlo.** Given the chain path, `X(T-)` is exactly lognormal with log-variance `V = sigma_lo^2 T + c*Tau`, where `c = sigma_hi^2 - sigma_lo^2`. So integrate W and U out:
   ```
   C(tau) = int_0^1 BS_call(F(u), K, V(tau)) du,  F(u) = X_0 e^{mu T} e^{a u} / m_a
   BS_call = F N(d1) - K N(d2),  d1 = (ln(F/K) + V/2)/sqrt(V),  d2 = d1 - sqrt(V)   (no discounting)
   hinge   = mean_i [ 1{0.50 <= Tau_i <= 0.70} * C(Tau_i) ]       over the simulated Tau
   functional_se["hinge"] = std(per-path terms, ddof=1) / sqrt(num_paths)
   ```
   Integrate over `u` with 24-node Gauss–Legendre. Tabulate `C` on 32–48 Chebyshev nodes in `[0.5, 0.7]` using stdlib `math.erfc`, then evaluate it vectorised through the interpolant. Only corridor paths, about 20%, need it, and numpy has no vectorised erf.

   Measured per-path CV is 1.98, against about 6.2 for the raw payoff: roughly 10× less variance at equal paths, and about 0.2% relative SE at 1e6. The sampled quantity is the simulated `Tau`, so this is a genuine Monte Carlo estimate and changes between the two graded path counts.

6. **Return** `terminal_paths = column_stack([X, Tau])` with shape `(num_paths, 2)`, plus:
   - `empirical_mean` and `empirical_variance` (`ddof=1`), each as a list of 2 floats
   - `functionals = {"hinge": float}` and `functional_se = {"hinge": float}`
   - `num_paths`, `dt`, `T`
   - `path_integrals` if `observables` is given

   For `observables`, apply the trapezoid rule on `phi(state)`, where `state` has shape `(num_paths, 2)` and holds pre-shock X and `O(t)`, at outer-grid resolution or finer. Signature: `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.

## Implementation Notes

- **Choosing M.** Hold the chain, U and the outer `dW` fixed. Run M = 4, 8, 16 and take the first M past which `E[X]`, `Var[X]` and the raw diagnostic hinge each move by less than 1/20 of their gate (0.1%, 0.3% and 0.3% relative). Record the numbers in Results.

  An a priori estimate: the X-space second-moment bias is about `T*(2mu + sigma^2)^2*h/2`, which in the high regime is about 3.7e-4·h/0.01 on `E[X^2] ≈ 1.24`. That gives about 2.6e-3 relative variance error at h = 0.01 and about 6e-4 at M = 4. M = 4 is therefore expected to pass the test, but the measurement decides, not this estimate. Do not use a stability heuristic in its place.
- **Declared fields.** `exact_sampling_components: 1` because Tau comes from exact switch times and is never stepped with the supplied increments. X is **not** declared: it is stepped with `dW`, and the order study should measure it at about 0.5.
- **The conditional-MC hinge does not depend on X's discretization.** It reads only `Tau`, so the Milstein step is checked by the moments and the order study, not by the hinge. Report the raw pathwise estimate `mean(1{corr}(Tau) * (X - K)^+)` and its SE under a separate `diagnostics` key, not in `functionals`. Assert it agrees with the conditional-MC value within 3 combined SEs: that comparison is the one that exercises the stepped X.

  Also check that the empirical corridor fraction is about 0.2038, and that the fraction with `Tau == 1` is about `exp(-1.6) = 0.2019`.
- **Two-count gate.** Every reported quantity must differ between the 1e6 and 250k calls, and agree within the noise those counts imply. Print `|Δhinge| / sqrt(se1² + se2²)`.
- **Constraints, all of them hard gates:**
  - all entries finite
  - `X > 0`: a Milstein step would need `dWs < -1/sigma ≈ -2.2`, which is about 40 sd at `h = 0.0025`, so this cannot happen in practice. Assert it anyway.
  - `0 <= Tau <= T`, which needs the clip
- **Non-gated invariant:** `E[e^{-mu T} X] = 1`.
- No boundary is declared. The corridor discontinuity is evaluated on the exact `Tau`, so there is no monitoring error.
- numpy and stdlib only (no scipy). Do no work at import.

## Results

`uv run python .../solver.py`, outer `dt = 0.01` (Nt = 100), M = 4 substeps (h = 0.0025), seed 42, T = 1. About 8 s at 1e6 paths and 2 s at 250k.

| | num_paths = 1,000,000 | num_paths = 250,000 | exact |
|---|---|---|---|
| mean X | 1.030681 (rel err +2.2e-4) | 1.029959 (-4.8e-4) | 1.030454534 |
| var X | 0.178650 (+8.5e-5) | 0.177662 (-5.4e-3) | 0.178635138 |
| mean Tau | 0.698313 (+2.1e-4) | 0.697884 (-4.1e-4) | 0.698168436 |
| var Tau | 0.071830 (+2.2e-5) | 0.071927 (+1.4e-3) | 0.071828209 |
| hinge (conditional MC) | 0.016102 +- 0.000032 | 0.016098 +- 0.000064 | no reference |

Empirical mean and variance are returned as lists `[X, Tau]`, `ddof=1`.

Checks:
- Raw pathwise hinge `mean(1{corr}(Tau)(X-K)^+)` is 0.016119 +- 0.000101 at 1e6 and 0.016079 +- 0.000199 at 250k. It agrees with the conditional-MC value to 0.16 and 0.09 combined SE (loose, since both read the same Tau). This is the comparison that exercises the stepped X. Reported under `diagnostics`, not in `functionals`.
- Corridor fraction 0.2037 / 0.2038 (expected 0.2038). Fraction with `Tau == T` 0.2023 / 0.2019 (expected 0.2019). `E[e^{-mu T} X]` is 1.00022 / 0.99952.
- Two-count gate: `|dhinge| / sqrt(se1^2 + se2^2) = 0.062`. The hinge differs between the calls, 0.016102 vs 0.016098. The 250k call reuses the first 250k paths of the 1e6 call, because one seed drives both streams, so the pair is nested and the difference is smaller than for independent draws.
- Constraints are asserted in the solver: all finite, `X > 0`, `0 <= Tau <= T`. None fired.
- `Tau` from the exact switch table matches the sum of substep occupations to 1.1e-16. The Chebyshev interpolant of `C(tau)` (40 nodes) matches direct 24-node Gauss-Legendre evaluation to 8e-17.
- `dW` hook: a supplied `(1000, 100)` array runs with `dt = T/Nt = 0.01`, and no randomness is drawn for W. `observables` hook: `{"x": phi}` returns `(1000,)` path integrals. `phi` receives the `(num_paths, 2)` state of pre-shock X and running occupation.

M-refinement test (chain, U and outer dW fixed; 1e6 paths; the bridge noise differs between M, so the moves include a small sampling component):

| M | E[X] | Var[X] | raw hinge |
|---|---|---|---|
| 4 | 1.029786 | 0.178230 | 0.016100 |
| 8 | 1.029786 | 0.178191 | 0.016105 |
| 16 | 1.029754 | 0.178230 | 0.016093 |

The M = 4 to 8 moves are 3.5e-7, 2.2e-4 and 3.1e-4 relative, against limits of 1e-3, 3e-3 and 3e-3 (1/20 of each gate). M = 4 is kept.

Open points. Dynkin is expected to be `unavailable` (no generator is declared for the non-Markov state), which caps the score at 9 uniformly. The hinge does not depend on `dt`, since it reads only the exact Tau, so its ladder is flat by construction.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 5.447e-03
error_is_estimate: false
observed_order: 0.4901
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0743
strong_rel_err_se: 6.497e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 2.330e-03
invariant_worst_headroom: 0.6326
reference_outcome: validated
mean_rel_err: 4.810e-04
variance_rel_err: 5.447e-03
functional_name: hinge
functional_rel_tol: 0.0600
functional_rel_error: 3.967e-03
functional_bias_rel: 0.0000
functional_se_rel: 3.967e-03
functional_limited_by: sampling
accuracy_seeds: 16
accuracy_seed_median_rel_error: 4.508e-03
accuracy_seed_median_se_rel: 7.607e-04
accuracy_refined_num_paths: 1000000
accuracy_refined_rel_error: 2.201e-04
accuracy_refined_se_rel: 5.118e-03
order_check: unresolved
mc_se_rel: 5.112e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 868976a202d657bd9d40c880d0963280759d8118d7fbff230f27de6f016da9e0
solve_time_s: 2.2610
wall_time_s: 51.6700
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Certified: false. The 9 is the ceiling this spec allows every plan, not a deficiency in this solver. `dynkin_ok` is `unavailable` because the spec records a deliberate gap: the declared `(X, Tau)` state is not Markov without the hidden regime `J`, so no generator can be built (`drift_expression` is prose). The analytic rubric's 10 row requires a Dynkin verdict. Nothing the solver can change moves this.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated; the moment ODE agrees per the spec's own note, `surrogate_ok` is `unavailable` because the closed form already served)
- mean_rel_err:            X 4.81e-04 +/- 2.0 x 8.18e-04 (se_mean 8.43e-04 on 1.0305); Tau 4.07e-04 +/- 2.0 x 7.68e-04. Inside the 2% gate by more than 40x.
- variance_rel_err:        X 5.45e-03 +/- 2.0 x 5.08e-03 (se_var 9.08e-04 on 0.17864); Tau 1.37e-03 +/- 2.0 x 2.30e-03. Inside the 6% gate with 11x headroom (headroom 1.12 decades).
- mc_se_rel:               5.11e-03   resolved: true (CI half-width per component 1.02e-02 and 4.60e-03 against a bar of 0.03). The comparison decides, so this is not MC-inconclusive.
- functional_rel_error:    3.97e-03 against functional_rel_tol 6.00e-02  (bias 0.0 + sampling 3.97e-03 -> limited by sampling, binding functional hinge). Value 0.016098 at the graded call. The bias term is zero by construction, not by evidence: the hinge reads only the exact Tau, so the dt ladder is flat (`d21 = 0`, `at_roundoff`). It says nothing about how well the stepped X is integrated, and the moments carry that instead. Sampling is already 15x inside the gate. Accuracy seed study over 16 seeds: median graded error 4.51e-03 +/- 7.6e-04, p10 1.9e-03, p90 7.2e-03. Re-measured at 1e6 paths: 2.2e-04 +/- 5.1e-03.
- observed_order:          component X 0.490 +/- 0.013 (expected 0.5, one-sided below the declared floor). This is the right number for this spec: a regime switch inside a step caps Milstein at 0.5, so the plan correctly did not claim 1.0. The Tau component abstained (a pathwise difference of exactly zero), so the aggregate `orders_ok` reads `unresolved`.
- weak_order:              indeterminate, at the noise floor (all three test functions are `used: false`)
- dynkin:                  unavailable (generator not buildable from the prose `drift_expression`); not a failure and not a pass. Not replicated: more seeds cannot change an `unavailable`.
- terminal_law:            not declared (`verification.terminal_law` is null)
- shape:                   X skewness 1.461 +/- 0.019, excess kurtosis 4.533 +/- 0.202; Tau skewness -0.595 +/- 0.003, excess kurtosis -0.681 +/- 0.006
- constraints:             finite ok, x_positive ok, tau_in_range ok (all gates, drift 0.0). Non-gate: martingale ok (drift 4.8e-04 against bar 2.13e-03), estimator_stability ok (drift 2.33e-03 against bar 1.0e-02, worst headroom 0.63 decades)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Everything measurable passed and the generator check could not run, so the row is 9 and uncertified.

Other checks. `reported_moments_agree` is true (worst relative difference 2.7e-13, so `ddof=1` is right). `provenance_as_expected` is true. `strong_rel_err` is 0.0743 +/- 6.5e-04 with a reverse-triangle bound of 0.1035, and it is not gated because the spec declares no `strong_rel_err_max`. `cross_plan_agreement` is unavailable (no sibling entries). `undeclared_exact_sampling` is absent: the plan declared `exact_sampling_components: 1` and the declaration is correct, because Tau is built from exact switch times and never consumes `dW`. X is rightly not declared, and its measured order of 0.49 is the evidence the order study is exercising the Milstein leg.

Source check against SOLUTION.md. `solver.py` implements what the plan describes: an occupation-weighted Milstein step on M = 4 bridge substeps, `X * (1 + mu*h + sqrt(s2)*dws + 0.5*s2*(dws^2 - h))` with `s2` the exact substep-average variance rate. It uses the pre-step X, and the supplied `dW` is consumed exactly with `Nt = dW.shape[1]` and `dt = T/Nt`. The correction sign is right. The chain, shock and bridge streams are spawned children whose consumption depends only on `num_paths`. There is no state clip, and the `Tau` clip is a roundoff guard on a hard-gated range. The hinge averages the closed-form conditional price over the simulated Tau, so it is a genuine sample-based estimate with a reported SE. The two-count gate is satisfied (a real estimate that varies between counts). No `agent_cap` was applied.

### Feedback for solver
- No change is needed for the score. Every measurable gate passes with room to spare, and the 9 is the spec-wide ceiling (Dynkin recorded as a gap by the formulator), so nothing in `solver.py` can reach 10.
- Do not respond to `orders_ok: unresolved` by changing the scheme. It comes from the Tau abstention (an exact pathwise difference of zero), which your declaration of `exact_sampling_components: 1` correctly triggered. The X component measured 0.490 +/- 0.013 against the 0.5 floor.
- Be aware that `functional_bias_rel = 0` is structural. Your hinge cannot see X's discretization, so the only evidence that the Milstein substeps are right is the X moments, the order study and the raw diagnostic `hinge_raw`. That diagnostic is already in your `diagnostics` key, and it is the right place for it.
- Formulator note, not a solver defect: `verification.dynkin_note` already names J-free test functions (`phi = X^p exp(-c p (p-1)/2 Tau)`) whose generator needs no hidden regime. They are not routed to a declared `generator`, so the kernel could not use them. If a future kernel route consumes that note, this plan would be a candidate for a 10, and no solver change would be needed.

</review>
