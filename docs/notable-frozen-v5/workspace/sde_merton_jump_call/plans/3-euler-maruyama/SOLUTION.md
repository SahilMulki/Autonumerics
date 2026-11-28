---
id: 3
plan_slug: euler-maruyama
scheme: euler-maruyama
scheme_family: euler-maruyama
strategy: Plain Euler-Maruyama on the compensated GBM diffusion part, with dt-independent multiplicative compound-Poisson jumps applied at the end of the step they fall in, and a plain Monte Carlo call price. This is the baseline discretised cross-check.
---

## SDE Reference

Scalar Ito SDE with multiplicative compound-Poisson jumps (Merton 1976):

    dX(t) = (r - lam*kappa) * X(t-) dt + sigma * X(t-) dW(t) + X(t-) dJ(t),   X(0) = X_0

- `J(t) = sum_{i=1}^{N(t)} (Y_i - 1)`, where `N` is a Poisson process of intensity `lam`, `Y_i = exp(Z_i)`
  and `Z_i ~ N(m, delta^2)` iid, independent of `W` and `N`. At a jump time tau, `X(tau) = Y * X(tau-)`.
- `kappa = E[Y] - 1 = exp(m + delta^2/2) - 1` (derived, not given).
- The diffusion-part coefficients are `drift f(X) = (r - lam*kappa)*X` and `diffusion g(X) = sigma*X`. The jump term
  comes on top of these.

| parameter | value |
|---|---|
| X_0 | 100.0 |
| r | 0.05 |
| sigma | 0.15 |
| lam (the problem's lambda) | 0.1 |
| m | -0.90 |
| delta | 0.45 |
| kappa | -0.550109023493067 |
| mu_c = r - lam*kappa | 0.1050109023493067 |
| K (strike) | 100.0 |
| T | 0.25 |

Graded quantity: `call_price = exp(-r*T) * E[(X_T - K)^+]`, gated at 1% relative.

Exact supporting moments at T (Tier A): `E[X_T] = X_0 exp(rT) = 101.25784515406345`, and
`Var[X_T] = 147.94671758296317`.

## Numerical Scheme

- **Method**: Euler-Maruyama for the diffusion part. Jumps are applied multiplicatively.
- **Per-step update**:

      A_n     = 1 + mu_c*dt + sigma*dW_n
      X_{n+1} = X_n * A_n * prod_{jumps i in step n} Y_i

- **dt**: 0.01. Use the `dt` passed in: `Nt = max(1, round(T/dt))`, then `dt = T/Nt`, which gives Nt = 25 at the graded call.
- **num_paths**: 400000 (graded). A second graded call uses 100000 with the same dt, T and seed.
- **seed**: 42
- **T**: 0.25
- **Milstein correction**: none (EM).
- **Expected strong order**: 0.5
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (mean `X_0 e^{rT}` and the closed-form variance, both checked against
  `verification.moment_ode`) as supporting Tier-A evidence. The graded `call_price` is gated through
  `evaluation_thresholds.functionals.call_price`, and its documented reference is the Merton Poisson-weighted
  Black-Scholes series in `verification.functional_reference`. Use that value only as a sanity check and never
  hard-code it. Dynkin uses `verification.generator`, a moment-equivalent local generator, on `X` and `X**2`.

## Implementation Notes

- **RNG layout (required for the order study).** Use `rng = np.random.default_rng(seed)` and `rng_w, rng_j = rng.spawn(2)`.
  The Brownian increments come from `rng_w` (`dW = sqrt(dt) * rng_w.standard_normal((num_paths, Nt))`) and all jump
  randomness from `rng_j`. Supplying `dW` then removes only the Brownian draws and leaves the jump stream unchanged.
- **Draw the jumps independently of dt.** Per path, draw `N ~ Poisson(lam*T)`, then `N` jump times uniform on `[0, T]`
  and `N` log-sizes `Z ~ N(m, delta^2)`, all from `rng_j`. Vectorise with `N = rng_j.poisson(lam*T, num_paths)`,
  `tot = N.sum()`, `times = rng_j.uniform(0, T, tot)`, `Z = rng_j.normal(m, delta, tot)` and
  `pid = np.repeat(np.arange(num_paths), N)`. Then map each time to its step with
  `k = np.minimum((times/dt).astype(int), Nt-1)`. Done this way, the jump path is identical at dt, dt/2 and dt/4.
  A per-step Poisson draw would change the jump path with dt and make the strong-order study read about 0 on a
  correct scheme.
- **Apply jumps sparsely.** There are about 10,000 jumps over 400k paths. Sort by step index and apply
  `X[pid_k] *= exp(Z_k)` after step `k`, or use `np.add.at` into a `(num_paths, Nt)` log-jump array. The continuous
  dynamics is linear, so multiplying by `Y` commutes with the step and the jump's position inside the step does not
  change `X_T`. The step index still matters for the `observables` path integrals.
- **Do not double-count the compensator.** The drift is already compensated: `(r - lam*kappa)*X` with `kappa < 0`.
  If the compensator is added again or dropped, the martingale invariant `E[X_T] = 101.2578` misses by about 1.4%.
- **Positivity**: an EM factor `A_n` goes negative only if `sigma*dW < -(1 + mu_c*dt)`, which is a 66-standard-deviation
  event at dt = 0.01. A guard is not needed, but `constraints.positivity` is gated, so do not clip silently. If a
  negative state ever appears, report it.
- **`dW` hook**: when `dW` is given, use it exactly, take `Nt = dW.shape[1]`, `dt = T/Nt` and `num_paths = dW.shape[0]`,
  and draw no Brownian randomness of your own. Still draw the jumps from `rng_j`.
- **`observables` hook**: accumulate `int_0^T phi(X_s) ds` by the trapezoid rule per step. Take the end-of-step value
  after any jumps in that step. Dynkin runs on `phi in {X, X**2}` against the moment-equivalent generator. If it fails
  on `phi = X` by about 100 s.e. on a correct solver, that is the R36 kernel gap described in the spec, not a solver
  defect.
- **Price estimator**: plain Monte Carlo, `P = exp(-r*T) * max(X_T - K, 0)`, `call_price = mean(P)` and
  `functional_se = {"call_price": std(P, ddof=1)/sqrt(M)}`. The relative s.e. is about 0.2% at 400k and 0.4% at 100k,
  against the 1% gate. The spec's own 2M-path EM cross-check at dt = 0.01 sits 0.6 s.e. from the reference, so EM's
  weak bias at this step is well inside the gate.
- **Kink**: the payoff is non-differentiable at the money (`X_0 = K`). The weak order stays near 1 because of the GBM
  smoothing, but the ladder's bias estimate for the price will be noisier than for the moments.
- **Two path counts**: the 400k and 100k calls must give different `call_price` values that agree within their implied
  noise. Never return a constant.
- **No exact sampling.** `problem.md` requires a discretised time-stepping scheme. This plan steps with EM and declares
  no `exact_sampling_components`. The state consumes every supplied `dW`, and the jump draws are additional auxiliary
  randomness.
- Return `terminal_paths` (shape `(num_paths,)`), `empirical_mean`, `empirical_variance` (`ddof=1`),
  `functionals = {"call_price": ...}` and `functional_se`. Python stdlib and numpy only, with no work at import.

## Results

Run: `uv run python solver.py` (dt = 0.01, T = 0.25, seed = 42, Nt = 25).

| num_paths | empirical_mean | empirical_variance | call_price | functional_se |
|---|---|---|---|---|
| 400000 | 101.253469 | 147.104085 | 4.375796 | 0.008662 |
| 100000 | 101.239885 | 146.228821 | 4.359678 | 0.017336 |

Exact: mean 101.257845 (rel err 4.3e-5), variance 147.946718 (rel err 5.7e-3 at 400k). Reference call price
4.391246: rel err 3.5e-3 at 400k (1.8 s.e.) and 7.1e-3 at 100k (1.8 s.e.), both inside the 1% gate. The two
counts differ and agree within noise. Minimum terminal state is positive (2.78), so no positivity violation.
The `dW` and `observables` hooks were exercised and work. Jumps are drawn from a separate spawned stream and
are identical across dt.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 5.70e-03
error_is_estimate: false
observed_order: 0.4925
observed_order_se: 4.92e-03
order_floor: 0.5
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 1.54e-03
strong_rel_err_se: 3.87e-06
strong_rel_err_component: 0
design_order: 0.5
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
functionals_ok: true
dynkin_ok: true
dynkin_z: 0.679
dynkin_bar: 2.278
dynkin_seeds: 1
dynkin_replicated: false
invariant_max_drift: 4.38e-03
invariant_worst_headroom: 1.03
reference_outcome: validated
mean_rel_err: 4.32e-05
variance_rel_err: 5.70e-03
functional_name: call_price
functional_rel_tol: 1.0e-02
functional_rel_error: 2.12e-03
functional_bias_rel: 1.38e-04
functional_se_rel: 1.98e-03
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 0.0114
moment_bias_actionable: false
order_check: true
mc_se_rel: 6.79e-03
resolved: true
ci_mult: 2.0
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 99e42c80c705e755e56d48051092385cfbaec4577ca50e4ba48de0630fe0438f
solve_time_s: 0.246
wall_time_s: 9.15
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated, Tier A)
- mean_rel_err:            4.32e-05 +/- 2.0 x 0.0192 abs (se 0.0192 on a mean of 101.25; family-wise multiplier 2.43), pass
- variance_rel_err:        5.70e-03 +/- 2.0 x 0.998 abs (se_variance 0.998 on a variance of 147.1; family-wise multiplier 2.43), pass
- mc_se_rel:               6.79e-03   resolved: true (CI width 0.0135 against bar 0.05)
- functional_rel_error:    2.12e-03 against functional_rel_tol 1.0e-02  (bias 1.38e-04 + sampling 1.98e-03 -> limited by sampling, binding functional call_price). Ladder clean, observed order 0.96, ladder value 4.4015, graded value 4.3758.
- observed_order:          0.4925 +/- 0.0049 (expected 0.5, one-sided below the declared floor). Median-based order 0.477.
- weak_order:              0.62 (x: 0.56, x^2: 0.68); in band, not scored on.
- dynkin:                  ok. z = 0.679 and 0.675 on X and X^2 against bar 2.28 (family-wise); extrapolation orders 0.67 and 0.75 measured. dynkin_replicated: false, so the plan was not marginal (|z - bar| = 1.6, outside the 0.7 margin) and one seed settled it.
- terminal_law:            not declared. 
- shape:                   skewness -3.07 +/- 0.011, excess kurtosis 16.42 +/- 0.085
- constraints:             finite pass, positivity pass (gates), martingale pass (drift 4.4e-03 against bar 4.66e-02), estimator_stability pass
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every moment is within tolerance of the exact moments, MC-resolved, and the Dynkin check reached a clean verdict.

### Feedback for solver
- None. The prior Dynkin `unavailable` came from a spec defect (test functions broadcasting to (M,M)), now fixed, not from solver.py, which is unchanged.
- What the Dynkin pass does not establish: the generator is built from the spec's own drift, diffusion and moment-equivalent jump terms, so a transcription error shared by spec and solver would pass it.

</review>
