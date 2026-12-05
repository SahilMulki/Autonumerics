---
id: 1
plan_slug: ito-taylor-15-antithetic
scheme: ito-taylor-1.5
scheme_family: other
strategy: Step S with the strong-order-1.5 / weak-order-2 Ito-Taylor scheme (every multiple integral expressible through dW for scalar GBM), average ln S with the trapezoidal rule, and use antithetic pairs to cut the payoff standard error.
---

## SDE Reference

    dS = r S dt + sigma S dW,     S(0) = X_0 = 100,     t in [0, T], T = 1

- r = 0.05, sigma = 0.2, K = 100
- drift f(S) = r*S; diffusion g(S) = sigma*S; g'(S) = sigma
- Path functional: A = exp( (1/T) * int_0^T ln S(t) dt )
- Graded functionals (both from the same paths):
  - `call_price` = e^{-rT} * mean( (A - K)^+ )             gate: rel_tol 1%
  - `geo_average_variance` = var(A, ddof=1)                  gate: rel_tol 3%
- Also return `terminal_paths` (S(T), shape (num_paths,)), `empirical_mean`, `empirical_variance` (ddof=1).
- Terminal-moment check (pipeline only): E[S_T] = X_0 e^{rT}, Var[S_T] = X_0^2 e^{2rT}(e^{sigma^2 T} - 1).

## Numerical Scheme

- **Method**: Ito-Taylor strong order 1.5 (Kloeden-Platen sec. 10.4), stepped in S (the state as posed), not in ln S.
  For scalar GBM the coefficients are linear, so every mixed multiple integral collapses onto dW:
  I_(0,1) + I_(1,0) = dt*dW exactly, and I_(1,1,1) = (dW^3 - 3 dt dW)/6. The step is therefore

      S_{n+1} = S_n * ( 1 + r dt + sigma dW
                        + 0.5 sigma^2 (dW^2 - dt)            # Milstein term
                        + r sigma dt dW                       # mixed integrals I_(0,1)+I_(1,0)
                        + 0.5 r^2 dt^2                        # I_(0,0)
                        + sigma^3/6 (dW^3 - 3 dt dW) )        # I_(1,1,1)

  using the supplied dW only — no auxiliary randomness.
- **dt**: use the `dt` passed in (graded at 0.04, Nt = 25): `Nt = max(1, round(T/dt))`, `dt = T/Nt`.
- **num_paths**: 400000 (graded); called again at 100000.
- **seed**: 42, via `np.random.default_rng(seed)`.
- **T**: 1.0
- **Milstein correction**: contained in the step above as 0.5*sigma^2*S_n*(dW^2 - dt).
- **Expected strong order**: 1.5
- **Expected weak order**: 2.0
- **Reference for scoring**: analytic moments for S(T) (`analytic_moments`, backed by the exactly closing `verification.moment_ode`); the two graded functionals are graded by the kernel's dt-ladder bias plus sampling error (the spec records a closed-form Kemna-Vorst reference under `verification.functional_reference`, evaluator documentation only, no spec field machine-reads it).

## Implementation Notes

- **Discretised stepping is required by the contract.** Do not sample the lognormal law of S or of A, and do not step ln S (the spec names that as the forbidden exact transformation). The step above is a polynomial in dW evaluated on S; do not replace the bracket with `np.exp(...)`. That is why there is no exact-transition plan here, and why no component is declared in `exact_sampling_components`: S consumes the supplied increments and nothing else.
- **Averaging rule (the binding accuracy issue).** Accumulate `int ln S dt` with the trapezoidal rule over the grid points S_0..S_Nt: `lnA = (0.5*ln S_0 + sum_{k=1}^{Nt-1} ln S_k + 0.5*ln S_Nt) / Nt`. A left-Riemann sum shrinks Var[ln A] by ~6% and fails the 3% gate by itself (measured below). Trapezoid leaves only the Brownian-bridge conditional variance per step, sigma^2 dt^3/12 per step, total relative error on Var[A] of about -0.04% — do not add bridge randomness for it; it is two orders below the gate and extra draws would decorrelate the CRN ladder.
- **Pre-solve bias estimate** (plan-creator, exact cumulant quadrature over the iid step factor, plus a 2M-path CRN comparison against an exact lognormal step at dt = 0.04, trapezoidal average): this scheme's Var[A] bias is -0.041% (identical to the exact-step trapezoid floor) and its call-price bias vs the exact step is 0.000% at the MC resolution. Discretisation bias is negligible against both gates; the error budget is sampling noise.
- **Antithetic variates (variance reduction).** When `dW` is NOT supplied: draw `Z = rng.standard_normal((num_paths//2, Nt))`, build `dW = sqrt(dt) * concatenate([Z, -Z])` (handle odd num_paths by drawing one extra row and truncating), and run every path through the same step. Report `functional_se` for `call_price` from the **pair means**: `se = std(0.5*(p_i + p_i'), ddof=1) / sqrt(num_paths//2)`. `geo_average_variance` is still `np.var(A, ddof=1)` over all paths. When `dW` IS supplied (CRN ladder), use it exactly as given, take `Nt = dW.shape[1]`, and draw no randomness of your own; report the plain `std/sqrt(M)` SE there.
- **Two path counts.** The harness calls at 400000 and 100000 with the same seed; the estimates will differ naturally. Never cache or hardcode a value; never substitute the Kemna-Vorst closed form for the estimate.
- **Positivity.** The step factor is positive for any realistic dW at dt = 0.04 (`1 + sigma dW + ...` would need |Z| > ~20). Do not clip; take `np.log(S)` directly. The `finite` and `positivity` constraints are gated.
- **Observables hook.** Accept `observables={name: phi}` and accumulate the trapezoidal path integral of each phi(S) as in the manual template (Dynkin test functions: X, X**2, tanh((X-100)/20)).
- Return `functionals = {"call_price": ..., "geo_average_variance": ...}` and `functional_se = {"call_price": ..., "geo_average_variance": ...}` (for the variance a delta-method or batch-means SE is fine).

## Results

`solver.py` implements the Ito-Taylor 1.5 step in S (bracket exactly as above, `dW` consumed
directly, no auxiliary randomness), trapezoidal average of ln S, antithetic pairs when `dW is None`,
`observables` trapezoid path integrals, and `functionals` / `functional_se` (pair-mean SEs under
antithetic; influence-function SE for Var[A]). Run: `uv run python .../solver.py` (seed 42, dt = 0.04, Nt = 25).

| num_paths | empirical_mean (S_T) | empirical_variance (S_T) | call_price (+/- SE) | geo_average_variance (+/- SE) |
|---|---|---|---|---|
| 400000 | 105.126490 | 450.790806 | 5.543612 +/- 0.008462 | 140.00788 +/- 0.45082 |
| 100000 | 105.109829 | 447.144315 | 5.524454 +/- 0.016853 | 138.92898 +/- 0.89927 |

Exact S_T moments: mean 105.1271, variance 451.0288. Documentation-only Kemna-Vorst values: price
5.546819, Var[A] 140.1705; both runs are within about 0.4 SE (400k) and 1.3 SE (100k) of them. Both
hooks confirmed: explicit `dW` (dt taken from `dW.shape[1]`) and `observables` (`path_integrals` shape
`(num_paths,)`).

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 5.277e-04
error_is_estimate: false
observed_order: 1.4686
observed_order_se: 4.746e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 1.111e-05
strong_rel_err_se: 3.065e-08
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 1.525e-03
invariant_worst_headroom: 0.8166
reference_outcome: validated
mean_rel_err: 5.892e-06
variance_rel_err: 5.277e-04
functional_name: call_price
functional_rel_tol: 0.0100
functional_rel_error: 1.534e-03
functional_bias_rel: 7.566e-06
functional_se_rel: 1.526e-03
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 7.289e-05
moment_bias_actionable: false
order_check: true
mc_se_rel: 2.579e-03
resolved: true
dynkin_z: 0.4972
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: c7c2c390b1bc7b986514d86808018e00360cf02e7db6f6760bef9aeb2c8bc540
solve_time_s: 0.4090
wall_time_s: 12.1000
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, reference_outcome validated, Tier A, bound by the rubric: every checked moment is within tolerance of the exact moments and the estimates are MC-resolved)
- mean_rel_err:            5.89e-06 +/- 2.0 x 3.19e-04 (se of the mean 0.0336 on 105.126; exact 105.1271)
- variance_rel_err:        5.28e-04 +/- 2.0 x 2.58e-03 (se of the variance 1.162 on 450.79; exact 451.029), against a 10% tolerance
- mc_se_rel:               2.58e-03   resolved: true (CI width 5.15e-03 against the 0.05 bar, at 400000 paths)
- functional_rel_error:    1.53e-03 against functional_rel_tol 1.0e-02  (bias 7.6e-06 + sampling 1.53e-03 -> limited by sampling, binding functional call_price). The gated geo_average_variance is also clean: ladder error 1.5e-05 against its 3e-02 tolerance. Graded values: call_price 5.543612 +/- 0.008462, geo_average_variance 140.00788 +/- 0.45082
- observed_order:          1.469 +/- 0.005 (declared floor 0.5, plan design order 1.5, one-sided band). The order is above the floor, which is flagged (`strong_order_above_band`) and not charged. It agrees with the plan's claimed Ito-Taylor 1.5 scheme
- weak_order:              2.02, read off the X**2 test only (w0 3.59e-03, w1 8.85e-04, se 2.6e-04); the X and tanh tests are at the noise floor and were not used, so this is a single-function estimate. It is above the spec's 1.0 and consistent with the plan's declared weak order 2; `weak_order_out_of_band` is reported and never scored on
- dynkin:                  ok. z = 0.26 / 0.33 / 0.50 on X, X**2, tanh((X-100)/20) against the family-wise bar 2.43. Not replicated: |z - bar| = 1.93 is outside the 0.7 margin, so one seed settled it and the plan was not marginal. The extrapolation order on tanh is measured at 2.04. On the two polynomial functions the finer residual difference is inside its own MC noise, so the order was assumed to be 1.
- terminal_law:            unavailable (not declared by the spec; its `terminal_law_note` says why)
- shape:                   skewness 0.6108 +/- 0.0053, excess kurtosis 0.6595 +/- 0.0223
- constraints:             finite true, positivity true (no negative paths, no clip in solver.py), martingale true (drift 5.9e-04 against bar 7.75e-02, 2.12 decades of headroom), estimator_stability true (drift 1.53e-03 against bar 1.0e-02, 0.82 decades, the worst invariant headroom)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved

Skip vocabulary on this run: `surrogate_ok: unavailable` (not needed, the closed form was validated and is the reference), `cross_plan_agreement: unavailable` (a single plan was evaluated), `cross_check_ok: unavailable` (the spec declares no ordering statement), `terminal_law_ok` and `cross_moment_ok: unavailable` (not declared), and the accuracy seed study was `not_run` (accuracy_seeds is 0). None of these is a pass or a failure.

What the 10 does and does not establish. The Dynkin identity is built from the spec's own drift and diffusion, so a drift mis-transcribed from `problem.md` would fool it; the spec's R1 to R4 ledger entries map those parameters verbatim. `solver.py` was read against `SOLUTION.md`: the step (dW^2, dW^3 and the dt*dW coefficients, `c_dt` and `c_cross`) matches the Ito-Taylor 1.5 bracket in the plan, `dW` is consumed directly with `Nt = dW.shape[1]`, there is no auxiliary randomness, and the measured strong order of 1.47 is what that scheme should read. No cap applies.

### Feedback for solver
- None

</review>
