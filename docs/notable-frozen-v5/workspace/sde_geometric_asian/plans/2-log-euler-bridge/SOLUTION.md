---
id: 2
plan_slug: log-euler-bridge
scheme: log-euler
scheme_family: exact-transition
strategy: Step ln S with the log-Euler update at the contract dt (the exact lognormal transition, driven by the supplied increments), integrate ln S by the trapezoid rule plus the conditional Brownian-bridge term, and estimate both functionals by plain Monte Carlo.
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

- drift f(S) = r S; diffusion g(S) = sigma S; dg/dS = sigma
- Graded functionals, from the same paths:
  - `call_price` = e^{-rT} E[(A - K)^+], A = exp((1/T) int_0^T ln S(t) dt)
  - `geo_average_variance` = Var[A], ddof=1
- Closed-form references (`problem_spec.json -> functional_reference`): ln A ~ N(mu_A, s2_A),
  mu_A = ln X_0 + (r - sigma^2/2) T/2, s2_A = sigma^2 T/3. call = 5.5468, Var[A] = 140.17.
- Terminal law (`verification.terminal_law`): lognormal, log-mean ln X_0 + (r - sigma^2/2) T,
  log-variance sigma^2 T.

## Numerical Scheme

- **Method**: log-Euler, i.e. Euler–Maruyama on Y = ln S (Itô: dY = (r - sigma^2/2) dt + sigma dW),
  stepped at every grid node:

      Y_{n+1} = Y_n + (r - 0.5 sigma^2) dt + sigma dW_n,     S_n = exp(Y_n)

  Because Y has constant coefficients, this step is the exact conditional law of S over each step.
  It is a **discretised time-stepping scheme on the given grid** — it advances the state step by
  step at dt and **consumes the Brownian increments dW_n** — which is what the contract requires.
  It does not draw S(T) or ln A from their terminal laws.
- **dt**: 0.04 (contract value; `Nt = max(1, round(T/dt))`, `dt = T/Nt`, so Nt = 25)
- **num_paths**: 400000 (graded), 100000 (second count)
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 1.0
- **Milstein correction**: n/a (additive noise in Y; Milstein coincides with this step)
- **Expected strong order**: none — the step integrates the SDE exactly on the supplied increments,
  so CRN differences across the dt ladder collapse to roundoff and the kernel is expected to report
  the order as `"unresolved"` / excused (exact integration), at no cost. `exact_sampling_components`
  is **deliberately not declared**: the step consumes the supplied dW, so it is not exact *sampling*
  and the declaration would hide nothing true.
- **Expected weak order**: none (no weak bias in the state; exact at every dt)
- **Reference for scoring**: analytic — closed-form functional values in `functional_reference`
  (call 5.5468, Var[A] 140.17), plus analytic terminal moments of S(T) (`analytic_moments`,
  `verification.moment_ode`).

### Path integral of ln S

Because the state is already in log, the integral is natural:

    I = sum_n [ 0.5 * (Y_n + Y_{n+1}) * dt  +  sigma * sqrt(dt**3 / 12) * xi_n ]
    A = exp(I / T)

The trapezoid term is the node quadrature; the bridge term `sigma * sqrt(dt^3/12) * xi_n` is the
conditional deviation of `int_{t_n}^{t_{n+1}} sigma W dt` from its trapezoid value given the
endpoints. With both, ln A is drawn from **exactly** N(mu_A, s2_A) up to Monte Carlo error: zero
discretisation error in the graded functionals at the contract dt.

- `xi_n ~ N(0,1)` is **fresh randomness**, independent of dW. Draw it from the same
  `default_rng(seed)` **after** the dW block, so the dW sequence is untouched.
- **When the evaluator supplies `dW`**, draw no randomness of your own: omit the bridge term (the
  trapezoid alone, Var[ln A] shortfall sigma^2 dt^2/(12T) ~ 0.04%, well inside the 3% gate). This
  touches only A, never the state.
- Never a left-Riemann sum.

### Estimators

    P = e^{-rT} max(A - K, 0)
    call_price = mean(P);   functional_se["call_price"] = std(P, ddof=1)/sqrt(num_paths)
    geo_average_variance = np.var(A, ddof=1);  report an SE (delta-method or 20 batches)

No variance reduction in this plan; at 400000 paths the price SE is ~0.2% and the Var[A] SE
~0.24%, both well inside their gates.

## Implementation Notes

- Return `terminal_paths = exp(Y_N)` shape `(num_paths,)`, `empirical_mean`, `empirical_variance`
  (ddof=1), `functionals`, `functional_se`, `num_paths`, `dt`, `T`.
- Support the kernel hooks: optional `dW` (shape `(num_paths, Nt)`, already scaled by sqrt(dt); take
  Nt from its shape, use it exactly) and optional `observables` (trapezoid path integrals of
  phi(S_n), returned as `path_integrals`; evaluate phi on S = exp(Y), not on Y).
- Positivity is automatic (S = exp(Y)); finiteness gated. Discounted S(T) martingale invariant = 100.
- The contract forbids sampling S(T) or ln A directly: do not shortcut to `Y_T = Y_0 + ... +
  sigma sqrt(T) Z` or to a direct N(mu_A, s2_A) draw. Build Y step by step from the dW grid. State
  this scheme honestly in the Results section as log-Euler.
- Memory: 400000 x 25 float64 is 80 MB per block (dW, xi); acceptable.
- Do not cache or hardcode; the 100000-path estimates must differ and agree within sampling noise.
- numpy + stdlib only; no work at import.

## Results

Scheme as run: **log-Euler** (Euler-Maruyama on Y = ln S, stepped at every node of the 25-step grid at
dt = 0.04 and driven by the Brownian increments dW_n), ln S integrated by the trapezoid rule plus the
conditional Brownian-bridge term (fresh xi_n drawn after the dW block, normal runs only). S(T) and
ln A are never drawn from their terminal laws. Run: `solve_sde(400000, 0.04, 1.0, seed=42)`.

| quantity | estimate | MC s.e. | closed form |
|---|---|---|---|
| empirical_mean of S(T) | 105.130042 | - | 105.1271 |
| empirical_variance of S(T) (ddof=1) | 450.501809 | - | 451.03 |
| call_price (400000 paths) | 5.541046 | 0.012183 | 5.5468 |
| geo_average_variance (400000 paths) | 140.2444 | 0.3304 | 140.17 |
| call_price (100000 paths) | 5.532746 | - | 5.5468 |
| geo_average_variance (100000 paths) | 139.7331 | - | 140.17 |

The two path counts give different estimates that agree within sampling noise. The `dW` hook (Nt and
dt taken from `dW.shape[1]`, no own randomness, bridge term omitted) and the `observables` hook
(trapezoid integrals of phi(S_n), phi evaluated on S = exp(Y)) both run.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 1.168e-03
error_is_estimate: false
observed_order_se: 3.614e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
design_order: 0.5000
scheme_family: exact-transition
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 2.789e-03
invariant_worst_headroom: 1.4439
reference_outcome: validated
mean_rel_err: 2.789e-05
variance_rel_err: 1.168e-03
functional_name: call_price
functional_rel_tol: 0.0100
functional_rel_error: 2.206e-03
functional_bias_rel: 7.629e-06
functional_se_rel: 2.199e-03
functional_limited_by: sampling
moment_bias_binding: mean
moment_bias_frac_tol: 4.443e-13
moment_bias_actionable: false
order_check: unresolved
mc_se_rel: 2.582e-03
resolved: true
dynkin_z: 0.3312
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 943de93b2a70c4be1b6d099dbb912ba106cf0f96602836aff4b84655c8f353a4
solve_time_s: 0.3140
wall_time_s: 39.0700
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's own operator, IC and BC; the graded functionals' closed forms are in `functional_reference`)
- mean_rel_err:            2.79e-05 +/- 2.0 x 3.36e-02 absolute se (105.1300 against 105.1271; tol 5%)
- variance_rel_err:        1.17e-03 +/- 2.0 x 1.163 absolute se (450.50 against 451.03; tol 10%)
- mc_se_rel:               2.58e-03   resolved: true (CI width rel 5.16e-03 against bar 5.0e-02)
- functional_rel_error:    2.21e-03 against functional_rel_tol 1.00e-02  (bias 7.63e-06 + sampling 2.20e-03 -> limited by sampling, binding functional call_price). Reported values: call_price 5.5410 +/- 0.0122 (closed form 5.5468), geo_average_variance 140.24 +/- 0.330 (closed form 140.17). The functional ladder (100000 paths, dt 0.04/0.02/0.01) read both as clean, with observed orders 2.69 and 2.27.
- observed_order:          not measured. `orders_ok: "unresolved"`, abstained: both pathwise differences are at the roundoff scale (2.61e-13 against a floor of 1.05e-10), so the scheme integrates this problem exactly. Expected 0.5, one-sided band.
- weak_order:              indeterminate, at the noise floor (all three test functions flagged "at the noise floor, or not shrinking")
- dynkin:                  ok. z = 0.33, 0.26 and 0.18 on X, X**2 and log X, against a family-wise bar of 2.43. Not replicated: |z - bar| = 2.10 is outside the 0.7 margin, so this plan was not marginal and one seed settled it.
- terminal_law:            ok. KS 9.16e-04 against critical 1.449e-03, standardized.
- shape:                   skewness 0.6117 +/- 0.0053 (reference 0.6143), excess kurtosis 0.6675 +/- 0.0228 (reference 0.6784). Both are inside 2 se, and neither is graded.
- constraints:             positivity true, finite true, martingale true (drift 2.79e-03, headroom 1.44 decades), estimator_stability true (headroom 1.57 decades). No `neg_fraction` to report, since S = exp(Y).
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments, the estimates are MC-resolved, and Dynkin returned a verdict. The order study reported "unresolved" and is not counted against the plan either way.

Skip vocabulary: `surrogate_ok` and `cross_plan_agreement` are `unavailable`. On Path A the analytic moments are the reference, so no surrogate route was needed, and there is no sibling plan to compare against. `cross_check_ok` is `unavailable` because the spec declares no relation. The accuracy seed study was `not_run` because `accuracy_seeds` is 0. `provenance_as_expected` is true.

### Feedback for solver
- **Headline: the kernel emitted `summary.undeclared_exact_sampling` and it does not apply to this solver.** The kernel's text is: "the plan declares scheme_family 'exact-transition', whose step generates its own randomness rather than consuming the supplied Brownian increments, and the strong order reads non-finite". The test for `exact_sampling_components` is non-consumption, not exactness. I checked `solver.py` for that test. The step `Y = Y_prev + drift_y + SIGMA * dW[:, n]` consumes the supplied `dW`, and `Nt = dW.shape[1]` is taken from it. The near-zero or non-finite order is therefore not a defect hidden by a missing declaration. It is the roundoff abstention: log-Euler integrates GBM exactly on the supplied increments, so the CRN differences are 2.6e-13. **Do not add `exact_sampling_components`.** Declaring it on a component that does consume `dW` would hide a real defect if one appeared later.
- The real mismatch is the label. `scheme_family: exact-transition` describes a family whose step draws its own randomness, and this step does not. The score is 10 either way and the order check abstained at no cost. But the label is what triggered the warning, and the order band depends on it. A family label that matches a `dW`-consuming Euler-type step on ln S would be more accurate. This is a declaration fix and needs no code change.
- The graded run's bridge term does draw its own randomness (`xi`, after the `dW` block), and that is a different thing from the state step. It touches only `A`, never `S`. In `dW`-supplied mode the bridge is omitted, so the functional ladder (bias 7.63e-06) measures the trapezoid-only quadrature. That is the 0.04% variance shortfall you documented, and it is far inside the 3% gate. The graded-run quantities are exact in law, so there is nothing to change.
- Nothing needs fixing. `reported_moments_agree` is true with a relative difference of exactly 0.0, so `ddof=1` is correct. The remaining error is sampling only: `functional_se_rel` 2.20e-03 against a bias of 7.6e-06. If you wanted more headroom, only variance reduction or paths would move it, and both are well inside the 1% gate already.

</review>
