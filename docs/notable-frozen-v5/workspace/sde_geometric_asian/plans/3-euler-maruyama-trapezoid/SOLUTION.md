---
id: 3
plan_slug: euler-maruyama-trapezoid
scheme: euler-maruyama
scheme_family: euler-maruyama
strategy: Plain Euler–Maruyama on S at the contract dt, the path integral of ln S by the trapezoid rule on the grid nodes only, plain Monte Carlo estimators — the discretised baseline and cross-check.
---

## SDE Reference

    dS = r S dt + sigma S dW,     S(0) = X_0

| parameter | value |
|---|---|
| X_0 | 100.0 |
| r | 0.05 |
| sigma | 0.2 |
| K | 100.0 |
| T | 1.0 (T0 = 0) |

- drift f(S) = r S; diffusion g(S) = sigma S
- Graded functionals, from the same paths:
  - `call_price` = e^{-rT} E[(A - K)^+], A = exp((1/T) int_0^T ln S(t) dt)
  - `geo_average_variance` = Var[A], ddof=1
- Closed-form references (`problem_spec.json -> functional_reference`): call = 5.5468,
  Var[A] = 140.17 (ln A ~ N(ln X_0 + (r - sigma^2/2) T/2, sigma^2 T/3)).

## Numerical Scheme

- **Method**: Euler–Maruyama
  `S_{n+1} = S_n + r S_n dt + sigma S_n dW_n`
- **dt**: 0.04 (contract value; `Nt = max(1, round(T/dt))`, `dt = T/Nt`, so Nt = 25)
- **num_paths**: 400000 (graded), 100000 (second count)
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 1.0
- **Milstein correction**: not applied
- **Expected strong order**: 0.5
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic — closed-form functional values in `functional_reference`,
  plus analytic terminal moments of S(T) (`analytic_moments`, `verification.moment_ode`).

### Path integral of ln S

    I = sum_n 0.5 * (ln S_n + ln S_{n+1}) * dt,     A = exp(I / T)

Trapezoid rule on the nodes, no bridge term, so the plan draws **no randomness beyond dW** and the
functional is a deterministic function of the increments in every mode. Expected quadrature bias:
Var[ln A] short by sigma^2 dt^2/(12T) (~0.04% of s2_A). The EM step's own weak bias on ln S is
about -0.75 sigma^4 dt T in the log mean (~5e-5), roughly 0.03% of price. Both well inside the
1% / 3% gates. Never a left-Riemann sum — that is the several-percent error the problem warns of.

### Estimators

    P = e^{-rT} max(A - K, 0)
    call_price = mean(P);   functional_se["call_price"] = std(P, ddof=1)/sqrt(num_paths)
    geo_average_variance = np.var(A, ddof=1);  report an SE (delta-method or 20 batches)

## Implementation Notes

- Return `terminal_paths = S_N` shape `(num_paths,)`, `empirical_mean`, `empirical_variance`
  (ddof=1), `functionals`, `functional_se`, `num_paths`, `dt`, `T`.
- Support the kernel hooks: optional `dW` (shape `(num_paths, Nt)`, already scaled; take Nt from its
  shape, use exactly) and optional `observables` (trapezoid path integrals, `path_integrals`).
- Positivity: gated. A negative EM step needs dW < -(1 + r dt)/sigma ~ -5.01, i.e. ~25 sigma at
  dt = 0.04 — not reachable, but do not clip; `np.log(S)` is used in the quadrature and in the
  Dynkin test function `np.log(X)`, so assert/verify `S > 0` rather than masking it.
- Do not cache or hardcode; the 100000-path estimates must differ and agree within sampling noise.
- numpy + stdlib only; no work at import.

## Results

Run: `solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)` (Nt = 25, dt = 0.04).

| quantity | value | reference |
|---|---|---|
| empirical_mean of S(T) | 105.125757 | 105.1271 |
| empirical_variance of S(T) (ddof=1) | 448.264126 | 451.03 |
| call_price | 5.539498 (SE 0.012098) | 5.5468 (-0.13%) |
| geo_average_variance | 139.672441 (SE 0.325814) | 140.17 (-0.36%) |

Second count, `num_paths=100000`, same seed and dt: call_price 5.530073 (SE 0.024215),
geo_average_variance 139.169767 (SE 0.651953). The two counts differ and agree within sampling noise.

Hooks confirmed: explicit `dW` (Nt taken from its shape, dt = T/Nt) and `observables`
(`path_integrals`, shape `(num_paths,)`) both work. `functional_se` is returned for both functionals
(call: std/sqrt(n); variance: delta-method sqrt((m4 - s^4)/n)).

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 8
certified: false
provenance: analytic
estimated_rel_error: 6.130e-03
error_is_estimate: false
observed_order: 0.4907
observed_order_se: 4.981e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0110
strong_rel_err_se: 2.834e-05
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 1.287e-03
invariant_worst_headroom: 1.5695
reference_outcome: validated
mean_rel_err: 1.287e-05
variance_rel_err: 6.130e-03
functional_name: call_price
functional_rel_tol: 0.0100
functional_rel_error: 2.192e-03
functional_bias_rel: 8.087e-06
functional_se_rel: 2.184e-03
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 0.0613
moment_bias_actionable: false
order_check: true
mc_se_rel: 2.551e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 0483be498578ad91a380c8ac543316eb9668d7faf10303fb9ec8f39aaa693886
solve_time_s: 0.3280
wall_time_s: 30.3800
cost_source: cpu
</metrics>

<review score=8>

**Score: 8/10**

### Numerical Accuracy
- provenance:              analytic  (analytic_moments, validated; the moment ODE agrees)
- mean_rel_err:            1.29e-05 +/- 2.0 x 3.2e-04 (se 0.0335 on a mean of 105.13), tolerance 0.05 -- passes, MC-resolved
- variance_rel_err:        6.13e-03 +/- 2.0 x 2.5e-03 (se 1.143 on 451.03), tolerance 0.10 -- passes, MC-resolved
- mc_se_rel:               2.55e-03   resolved: true (CI width 5.07e-03 against a 0.05 bar). Nothing here is MC-inconclusive.
- functional_rel_error:    2.19e-03 against functional_rel_tol 1.00e-02  (bias 8.1e-06 + sampling 2.18e-03 -> limited by sampling, binding functional call_price). The second gated functional, geo_average_variance, is `clean` with a ladder error of 4.9e-04 against 3e-02. Both gates hold with wide headroom. The plan's own values are 5.5395 (SE 0.0121) against 5.5468 and 139.67 (SE 0.326) against 140.17.
- observed_order:          0.4907 +/- 0.0050 (expected 0.5, one-sided below the declared floor). Median over replicates 0.4746. orders_ok is true: the order is within noise of the claimed EM rate and the solver consumes `dW` as supplied. Weak order read 0.59, which is below the declared 1.0, but it is not scored on and a weak-order estimate is noisy by nature.
- weak_order:              0.59 (x: 0.42, x^2: 0.76; tanh excluded at the noise floor). Not scored on.
- dynkin:                  not run. The moments check failed, which caps the score, so the kernel's cost rule skipped the generator check. It cannot lift the score from here.
- terminal_law:            **FAILED.** KS D = 0.002083 against a critical value of 0.001449 (parametric bootstrap, standardized, 400000 paths), 1.44x the critical value.
- shape:                   skewness 0.5845 +/- 0.0052 against 0.6143 (5.7 sigma short), excess kurtosis 0.603 +/- 0.021 against 0.678 (3.5 sigma short). Both are shape-only and ungraded individually.
- constraints:             positivity true (drift -0.0), finite true, martingale true (drift 1.29e-03 against a bar of 7.7e-02), estimator_stability true (2.7e-04 against 1e-02). Worst headroom 1.57 decades. No gate violation.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric -- the variance passes; the terminal-law shape test did not (KS D = 0.00208 against 0.00145, 1.44x the critical value). The shape test is a *distributional* check and says nothing about pathwise accuracy. The certification ceiling would have allowed 10 (Tier A). `certified` is false because `moments_ok` is false.

Reading this score. Both graded functionals are well inside their gates, and so are the mean and variance. The only thing that fails is the terminal-law shape of S(T). That is the Euler-Maruyama step's own distributional error at dt = 0.04. The terminal skewness and kurtosis are a few percent short of the lognormal values, and the large-sample KS test detects it at 400000 paths. The moment-bias diagnostic agrees. The variance bias is real (the extrapolated 453.85 differs from the graded 451.07 by 16.7 se), but at 6.1% of the variance tolerance it is not actionable on its own. So the 8 does not come from a numerical-accuracy shortfall on the graded quantities. It comes from the scheme choice. Plan 3 was framed as the discretised baseline, and the score is the price of that framing on this spec.

### Feedback for solver
- **Headline: swap the S-step from Euler-Maruyama to the log-Euler step and keep everything else.** `problem_spec.json -> implementation_notes` lists it explicitly: "log-Euler (exact in log, consumes dW, strong error zero)". The update is `logS += (R - 0.5*SIGMA**2)*dt + SIGMA*dW[:, n]`, with `S = exp(logS)`. For GBM the terminal law is then exactly lognormal at every `dt`, so the KS test, skewness and kurtosis stop failing. It still consumes the supplied `dW` and takes `Nt` from its shape, so the CRN order study stays valid. It is still a stepped scheme at the contract `dt`, so the "direct sampling is out of scope" rule is respected. The score should then move to 9 or 10, since only the shape test is holding it at 8. A re-run will show whether the Dynkin check then reaches a verdict.
- If you keep EM deliberately as the pool's cross-check, say so in SOLUTION.md. As written, the shape failure is not a defect in your code. `solver.py` implements exactly what SOLUTION.md describes (EM, trapezoid on ln S nodes, no clipping, `ddof=1`, `dt = T/Nt`, `dW` used as supplied), so I applied no cap. The 8 is the honest ceiling for plain EM here.
- The trapezoid-on-nodes quadrature is correct and is not the problem. The functional ladder reads a call-price observed order of 2.82 and a variance order of 1.40, both with clean difference ratios. If you want the variance-of-A bias smaller still, the Brownian-bridge term `SIGMA*xi*sqrt(dt**3/12)` is the remaining option, but it draws randomness beyond `dW` and would need `exact_sampling_components` handling. It is not needed to clear any gate.
- No change is needed for the order check. The band is reported as one-sided below the declared floor, so only a shortfall counts, and the observed 0.4907 +/- 0.005 sits inside the band (half-width 0.4) around the 0.5 floor.
- Nothing about path count: `functional_limited_by` is `sampling` at 2.2e-03 of a 1.0e-02 gate, `resolved` is true, and the `dt` bias is 8.1e-06. More paths would not move the score, because the failing check is a shape test on a bias that is independent of `M`.

</review>
