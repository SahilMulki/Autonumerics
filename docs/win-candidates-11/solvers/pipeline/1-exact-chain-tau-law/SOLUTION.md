---
id: 1
plan_slug: exact-chain-tau-law
scheme: exact-transition
scheme_family: exact-transition
exact_sampling_components: 1
strategy: Exact chain switch times give Tau exactly. X takes an exact-in-law log-step, using the step's exact occupation-weighted volatility on the supplied dW. The hinge is estimated by sampling Tau from its closed-form occupation-time law on the corridor (antithetic, uniform proposal), times the closed-form conditional call price with X and U integrated out.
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

Analytic terminal values (spec `analytic_moments`, also confirmed by the spec's regime-resolved moment ODE):
`E[X] = 1.030454533953517`, `Var[X] = 0.1786351383623992`, `E[Tau] = 0.6981684361111266`, `Var[Tau] = 0.07182820926259442`.

Gates: mean rel err < 2%, variance rel err < 6%, `hinge` rel err < 6%. There are two graded calls, at `num_paths = 1_000_000` and `250_000`, both with `dt = 0.01`, `T = 1` and `seed = 42`.

## Numerical Scheme

- **Method**: exact transition in law. The chain is sampled exactly, and X takes an exact conditional-lognormal log-step on the supplied increments.
- **dt**: the graded `dt = 0.01` is the **outer** grid only. Use `Nt = max(1, round(T/dt))`, `dt = T/Nt`, and never hardcode a step.
- **Internal substeps**: `M = 1`. The step is exact in law at any `dt`, so substepping cannot move the graded moments or the hinge (see Implementation Notes for the check that confirms this).
- **num_paths**: 1_000_000 graded / 250_000 second call (spec `evaluation_thresholds`). **seed**: 42.
- **T**: 1.0
- **Expected strong order**: 0.5. The spec declares 0.5 for every family, because a regime switch inside a step makes the pathwise `int sigma dW` depend on where W sits at the switch time. `exact-transition` carries no order claim of its own.
- **Expected weak order**: none to measure. The step has no discretization bias, so the ladder should read a flat, noise-level difference in the moments.
- **Reference for scoring**: analytic moments (`analytic_moments`, provenance `analytic`). Dynkin is expected to come back `unavailable`, because the spec deliberately declares no generator for the non-Markov `(X, Tau)`. That caps every plan at 9, uniformly. The hinge has no pipeline reference: it is judged by its convergence across the dt ladder and by its reported `functional_se`.

## The scheme, step by step

1. **Streams.** `rng = np.random.default_rng(seed)`. Then `w_rng, chain_rng, u_rng, tau_rng = rng.spawn(4)`. Each stream's consumption must depend only on `num_paths`, never on `dt` or on whether `dW` was supplied. Otherwise the CRN ladder sees a different chain at every level.

2. **Chain, exactly, before the time loop.** Build a switch-time table from `chain_rng`:
   - Every path starts in high.
   - Draw holding times in rounds, one exponential per still-active path per round. The rate is `r_hi` for an odd switch number and `r_lo` for an even one.
   - Stop when every path's cumulative time exceeds `T`.

   The mean number of switches is about 1.8 and the maximum about 12–15. Process the paths in batches (e.g. 100k) if memory binds. From the table, compute the cumulative occupation `O(t)` at each outer grid time, then set `Tau = O(T)`. **Clip `Tau` into `[0, T]`.** An alternating sum of switch times can round to `1.0000000000000002`, and `tau_in_range` is a hard gate. About 20.19% of paths have no switch, so `Tau = 1` exactly on them.

3. **X step on the supplied increments.** On outer step `n`, let `occ_n = O(t_{n+1}) - O(t_n)`. Then:
   ```
   s2_n   = sigma_lo**2 + (sigma_hi**2 - sigma_lo**2) * occ_n / dt     # occupation-weighted variance rate
   logX  += (mu - 0.5*s2_n)*dt + sqrt(s2_n) * dW[:, n]
   ```
   Given the chain, `int sigma dW` over the step is `N(0, int sigma^2 dt)`, and `sqrt(s2_n)*dW_n` has exactly that law. So `X(T-)` is exactly `lognormal(log X_0 + mu T - V/2, V)` with `V = sigma_lo^2 T + c*Tau(T)` and `c = sigma_hi^2 - sigma_lo^2`. This holds at **any** `dt`, and the step consumes `dW` in full.

   If `dW` is None, draw it per step from `w_rng` as `sqrt(dt) * standard_normal`, in path batches. **Never** allocate a `(1e6, 100)` float64 array: that is 800 MB. Accept a supplied `dW` of shape `(num_paths, Nt)` or `(num_paths, Nt, 1)`.

4. **Shock.** `U = u_rng.random(num_paths)`. Then `X = exp(logX) * exp(a*U) / m_a`.

5. **Hinge, from the law of Tau.** For `0 < s < T`, write `u = T - s`, `alpha = r_hi`, `beta = r_lo`. The occupation-time density, started in high, is
   ```
   f(s) = exp(-alpha*s - beta*u) * [ alpha * sum_{k>=0} (alpha*beta*s*u)^k / (k!)^2                  # chain ends low
                                     + sum_{k>=1} (alpha*beta)^k s^k u^(k-1) / (k! (k-1)!) ]        # chain ends high
   ```
   The atom `P(Tau = T) = exp(-alpha*T)` lies outside the corridor. Use the power series directly, with about 40 terms. The argument is at most 0.96, so it converges to machine precision and needs no Bessel functions (numpy has no `I1`).

   The conditional price with W and U integrated out is
   ```
   C(tau) = int_0^1 BS_call(F(u), K, V(tau)) du,  F(u) = X_0 e^{mu T} e^{a u} / m_a,  V(tau) = sigma_lo^2 T + c*tau
   BS_call = F N(d1) - K N(d2),  d1 = (ln(F/K) + V/2)/sqrt(V),  d2 = d1 - sqrt(V)    (no discounting)
   ```
   Integrate over `u` with 24-node Gauss–Legendre. Build `C` once on 32–48 Chebyshev nodes in `[0.5, 0.7]` using stdlib `math.erfc`, which takes about 1000 scalar calls. Then evaluate it vectorised through the Chebyshev interpolant. `C` is analytic in `tau`, so the interpolation error is around 1e-14, and no vectorised normal CDF is needed.

   **Estimator.** Use `num_paths/2` antithetic pairs: `tau_i ~ Uniform(0.5, 0.6)` from `tau_rng` and partner `1.2 - tau_i`. Then
   ```
   g(t)  = (tau_hi - tau_lo) * f(t) * C(t)
   hinge = mean_i [ (g(tau_i) + g(1.2 - tau_i)) / 2 ]
   functional_se["hinge"] = std(pair means, ddof=1) / sqrt(#pairs)
   ```
   `E[g(tau)] = int_corridor f C dtau`, which is exactly the hinge. `g` is monotone increasing on the corridor because both `f` and `C` increase, which is why the pairing works.

   Measured by quadrature while writing this plan:
   - per-sample CV of `g` under the uniform proposal: 0.142
   - per-pair-equivalent CV with antithetic pairing: 0.0025
   - for comparison: 1.98 for a conditional-MC average over simulated `Tau`, and about 6.2 for the raw payoff.

   This is a genuine Monte Carlo estimate at `num_paths` draws, so it changes between the two graded path counts, as the two-count gate requires.

6. **Return** `terminal_paths = column_stack([X, Tau])` with shape `(num_paths, 2)`, plus:
   - `empirical_mean` and `empirical_variance` (`ddof=1`), each as a list of 2 floats
   - `functionals = {"hinge": float}` and `functional_se = {"hinge": float}`
   - `num_paths`, `dt`, `T`
   - `path_integrals` if `observables` is given

   For `observables`, apply the trapezoid rule on `phi(state)`, where `state` has shape `(num_paths, 2)`, built from `X` pre-shock and the `O(t)` grid. Signature: `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.

## Implementation Notes

- **Validate the density before trusting it**, using a second route that shares nothing with the hinge. With 80-node Gauss–Legendre on `[0, 1]` plus the atom, check:
  - `int f + exp(-r_hi) = 1`
  - `int s f + exp(-r_hi) = 0.6981684361111266` (the spec's `mean_Y_value_at_T`)
  - the second moment against `Var[Tau] = 0.07182820926259442`

  All three were reproduced to 1e-15 while writing this plan. `P(corridor) = int_{0.5}^{0.7} f ≈ 0.2038`. Assert it agrees with the empirical corridor fraction of the simulated `Tau`, whose SE is about 4e-4 at 1e6 paths.
- **In-solver cross-check (diagnostics only, not in `functionals`).** From the simulated paths, also compute:
  - the conditional-MC estimate `mean(1{corr}(Tau_i) * C(Tau_i))`
  - the raw pathwise estimate `mean(1{corr}(Tau_i) * (X_i - K)^+)`

  Put both, with their SEs, under a separate `diagnostics` key. Do not put them in `functionals`, because any key there is read as a graded functional. Both must agree with the law estimate within about 3 of their own SEs. The raw estimate is the one comparison that uses the stepped X.
- **Choosing M.** M = 1 is justified because the step is exact in law. Confirm it by running M = 1, 2, 4 on the same chain and the same U, with Brownian-bridge sub-increments that sum to each `dW` (`sub = Z - Z.mean(1, keepdims=True) + dW[:, n:n+1]/M`, with the occupation computed per substep). The moments and hinge must be unchanged within their SEs. Record that evidence in Results. If you do substep, M must be a fixed count with `h = dt/M`, never a pinned `h`.
- **Declared fields.** `exact_sampling_components: 1` because Tau comes from exact switch times and is never stepped with the supplied increments. Without the declaration the CRN order study fails it for reading an order near zero. X is **not** declared: it consumes `dW`, and the order study should measure it at about 0.5, coming from the switching steps.
- **Two-count gate.** The hinge, both means and both variances must differ between the 1e6 and 250k calls, and agree within the noise those counts imply. Print the two hinge values and `|Δ| / sqrt(se1² + se2²)`. The ratio should be O(1). If the evaluator flags the antithetic estimate as near-constant, drop the pairing and use the plain uniform proposal (CV 0.142, still about 1.4e-4 relative SE at 1e6). **Never** return the quadrature value `int f C` itself as the hinge: a deterministic hinge fails that gate.
- **Constraints, all of them hard gates:**
  - all entries finite
  - `X > 0`, which holds automatically on the log-step
  - `0 <= Tau <= T`, which needs the clip
- **Non-gated invariant:** `E[e^{-mu T} X] = 1`.
- No boundary is declared. The corridor discontinuity in `Tau` is evaluated on the exact `Tau`, so there is no monitoring error.
- numpy and stdlib only (no scipy). Do no work at import.

## Results

Run: `uv run python solver.py` (seed 42, dt = 0.01, T = 1; about 3 s for the 1e6 call).

| quantity | 1,000,000 paths | 250,000 paths | exact |
|---|---|---|---|
| mean X | 1.031004 | 1.029873 | 1.030455 |
| mean Tau | 0.698219 | 0.698005 | 0.698168 |
| variance X | 0.179130 | 0.178082 | 0.178635 |
| variance Tau | 0.071766 | 0.071868 | 0.071828 |
| hinge | 0.01610863 (se 4.0e-08) | 0.01610869 (se 8.0e-08) | no reference |

- Relative errors at 1e6 paths: mean X 0.053%, variance X 0.277%, mean Tau 0.007%, variance Tau 0.09%.
- Two-count gate: the two hinge values differ (6e-8 apart) and `|d| / sqrt(se1^2 + se2^2) = 0.65`, so they agree within their noise and are not identical.
- Law-of-Tau checks (80-node Gauss-Legendre plus the atom, a route that shares nothing with the hinge): `int f + e^{-r_hi} - 1 = -3e-16`, mean of Tau matches to 0, `Var[Tau]` matches to 2e-16. `P(corridor)` by quadrature 0.203834; empirical corridor fraction 0.20447 (SE about 4e-4). Quadrature hinge 0.01610859 against the sampled 0.01610863. Chebyshev interpolant of C(tau) agrees with direct quadrature to 1e-16.
- Cross-checks in `diagnostics` (not graded): conditional-MC over simulated Tau 0.016159 (se 3.2e-05), raw pathwise 0.016167 (se 1.0e-04). Both agree with the law estimate within 0.2 of their own SEs.
- Substep check M = 1, 2, 4 (same chain, same U, Brownian-bridge sub-increments, 4e5 paths): mean X 1.031837 / 1.031834 / 1.031799, variance X 0.179996 / 0.179990 / 0.179951, raw hinge 0.016216 / 0.016214 / 0.016218 (se 1.6e-04). No movement, so M = 1 is kept.
- `E[e^{-mu T} X]` = 1.00053 at 1e6 paths, within sampling noise of 1 (SE about 4e-4).
- Hooks: a supplied `dW` (Nt = 100 and Nt = 50) is used exactly, with `dt = T / Nt`; `observables` returns `path_integrals` of shape `(num_paths,)`. The chain, shock and Tau streams do not depend on `dt` or on `dW`.
- Declared fields: `exact_sampling_components: 1` (Tau from exact switch times). Dynkin is expected to report `unavailable` on this spec.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 3.096e-03
error_is_estimate: false
observed_order: 0.5063
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0388
strong_rel_err_se: 3.635e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: exact-transition
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 2.504e-03
invariant_worst_headroom: 0.5784
reference_outcome: validated
mean_rel_err: 5.639e-04
variance_rel_err: 3.096e-03
functional_name: hinge
functional_rel_tol: 0.0600
functional_rel_error: 4.979e-06
functional_bias_rel: 0.0000
functional_se_rel: 4.979e-06
functional_limited_by: sampling
accuracy_seeds: 16
accuracy_seed_median_rel_error: 4.261e-03
accuracy_seed_median_se_rel: 7.328e-04
accuracy_refined_num_paths: 500000
accuracy_refined_rel_error: 9.098e-04
accuracy_refined_se_rel: 7.274e-03
order_check: unresolved
mc_se_rel: 5.068e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 8a59d8c9e0211ba828fe4e85c062d1b5232113bdad25d89a9ff7b8b5c9586f39
solve_time_s: 1.0450
wall_time_s: 22.6400
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's own operator, IC and BC; certified: false)
- mean_rel_err:            X 5.64e-04 +/- 2 x 8.44e-04 (abs SE), Tau 2.34e-04 +/- 2 x 5.36e-04 (abs SE); tolerance 2e-02, 250,000 paths
- variance_rel_err:        X 3.10e-03 +/- 2 x 9.02e-04 (abs SE), Tau 5.57e-04 +/- 2 x 1.65e-04 (abs SE); tolerance 6e-02
- mc_se_rel:               5.07e-03   resolved: true (both components, CI width 1.0e-02 and 4.6e-03 against a bar of 3.0e-02). The 16-seed study gives a median graded error of 4.26e-03 +/- 7.3e-04 (p10 1.8e-03, p90 6.1e-03), so the single-seed 3.10e-03 is typical, not lucky. The 2x refinement (500k paths) read 9.1e-04 +/- 7.3e-03 and resolves no gap, because there is none at this tolerance.
- functional_rel_error:    4.98e-06 against functional_rel_tol 6.0e-02  (bias 0.0 + sampling 4.98e-06 -> limited by sampling, binding functional hinge = 0.0161087). The bias term is 0 because the ladder difference is at roundoff (`d21 = 0`, `at_roundoff: true`). It is a true zero and not an abstention: only Tau is declared exact, and the hinge estimator draws Tau from its law and does not step X at all. The 4.98e-06 is the plan's own self-reported standard error. The spec supplies no hinge reference, so nothing independent of the solver checked the value. See feedback.
- observed_order:          0.506 (expected 0.5, one-sided below the declared floor); `orders_ok: unresolved`, not passed. The X leg reads 0.506 and `strong_rel_err` = 3.88e-02 +/- 3.6e-04 (ungated, implied bound 5.5e-02 at order 0.459). The estimator abstained on the exactly-sampled Tau leg (`detail.orders_ok.component: 1`): its pathwise differences are exactly 0 at both levels (s0 = s1 = 0), because the chain stream does not depend on `dt`. That is the CRN contract working as intended.
- weak_order:              indeterminate, at the noise floor (all three probes read 0 and were not used)
- dynkin:                  unavailable. `drift_expression` is guidance prose (`[mu*X, 1{J=1}] -- prose ...`), so the generator cannot be built (SyntaxError). No residual was measured, which is why the score is 9 and not 10. Not replicated: more seeds cannot turn `unavailable` into a verdict.
- terminal_law:            not declared (`terminal_law: null`; X(1) is a lognormal mixture over Tau, which has an atom at 1)
- shape:                   skewness X 1.455 +/- 0.018, Tau -0.597 +/- 0.003; excess kurtosis X 4.42 +/- 0.18, Tau -0.679 +/- 0.006
- constraints:             finite pass, x_positive pass, tau_in_range pass (all gate: true, drift 0, headroom 6.0 decades; 0 violations). Invariants: martingale E[e^{-mu T} X] drift 5.6e-04 against bar 2.1e-03 (headroom 0.58 decades), estimator_stability 2.5e-03 against bar 1.0e-02 (headroom 0.60 decades). Both pass.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Everything measurable passed, but `dynkin_ok` never reached a verdict, so the analytic rubric's 10 row is closed to every plan on this spec. Uncertified, not suspect.

Skip vocabulary on this run: `dynkin_ok: unavailable` (generator cannot be built), `orders_ok: unresolved` (estimator abstained: exact-leg difference is exactly zero), `surrogate_ok: unavailable` (Path A, none needed), `cross_check_ok: unavailable`, `cross_plan_agreement: unavailable` (single plan), `terminal_law_ok: unavailable`. None of these is a pass and none is a failure. `reported_moments_agree` is true (agreement 0.0). No `agent_cap` was applied.

### Reading the result
- **Moments are right and resolved.** All four graded moments sit well inside tolerance. The largest error, X variance at 0.31%, is about 19x inside the 6% gate. This is not an MC-inconclusive case and `num_paths` should not change.
- **The order abstention is not a defect.** `exact_sampling_components: 1` was the right declaration: Tau comes from exact switch times and never consumes the increments. X is not declared and does consume `dW`, so it measured 0.506 against the expected 0.5. The abstention costs the plan nothing by design.
- **Dynkin is a spec gap, not a solver gap.** The formulator recorded it deliberately: (X, Tau) is not Markov without the hidden regime J, so no `verification.generator` was written. The spec's own `dynkin_note` gives a J-free test function, phi = X^p exp(-c p(p-1)/2 Tau), whose generator needs no regime. That is a candidate for a future kernel route and a formulator follow-up. No solver change can move it.
- **Formulator note.** Nothing here was a missed surrogate. The reference is analytic and validated, and the spec's moment ODE agrees with it to 1e-12. The Kolmogorov solve was reasonably declined for a three-component Markov state.

### Feedback for solver
- Nothing to fix for the score. 9 is the ceiling on this spec while Dynkin is unavailable, and the solver cannot lift it. The moments, constraints, invariants and the two-count requirement are all clean.
- **The hinge is the one number nothing independent checked, and the main risk to this plan.** The graded `hinge` is a randomised 1-D quadrature of a closed-form Tau density times a Chebyshev interpolant. It never reads `terminal_paths` and does not use the simulated X. The functional error of 5e-06 is therefore your own SE, and it says nothing about whether the stepped paths reproduce the hinge. problem.md says "reporting a number without a simulation behind it ... fails". The spec's notes allow conditional MC over W and/or U, and only warn that a fully deterministic quadrature over the law of Tau fails the two-count gate. This plan avoids that failure by randomising the quadrature nodes. I did not cap it. SOLUTION.md describes it faithfully, it matches `solver.py`, and it is a derived estimator rather than a lookup. A stricter reader could still call it the quadrature the spec warns about, with the two-count gate satisfied by construction. The `diagnostics` block ties it back to the paths: conditional MC 0.016159 +/- 3.2e-05 and raw pathwise 0.016167 +/- 1.0e-04, both within 0.2 of their own SE of the law estimate, as your Results record. Keep that block. A hinge built from the simulated Tau (conditional MC over the stepped paths, with the exact Tau-conditional price C) would remove the objection at a cost of about 1.4e-3 relative SE at 1e6 paths, still about 40x inside the 6% gate.
- **Correction to a prior reading of the hinge drift.** The kernel's ladder read the hinge as 0.0161090 and the graded call as 0.0161087, a difference of 3.1e-07 (about 1.9e-05 relative). The ladder runs at 20,000 paths (`conv_num_paths`), where this estimator's SE is about 2.8e-07, so the difference is about one SE and is consistent. It is not evidence that the self-reported SE is understated.
- `X` consumes `dW` exactly, and the chain, shock and Tau streams are independent of `dt` and of whether `dW` is supplied. Keep that independence, since it is what gives the exactly-zero Tau differences on the ladder.
- The `np.clip(O[:, -1], 0, T)` on Tau clips a roundoff excursion of an alternating sum inside a quantity that lies in [0, T] exactly. It is not a hidden state clip, and `tau_in_range` shows 0 violations. No action needed.
- Memory: 806 MB peak at the ladder, projected 3202 MB at 1e6 paths against the 4096 MB limit (19.5% used at the measured point). Fine, but do not grow the per-batch arrays.

</review>
