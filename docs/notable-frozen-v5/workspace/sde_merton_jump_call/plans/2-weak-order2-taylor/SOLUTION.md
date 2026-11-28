---
id: 2
plan_slug: weak-order2-taylor
scheme: simplified-weak-order-2-taylor
scheme_family: other
strategy: The Kloeden-Platen simplified order-2.0 weak Taylor scheme (Milstein plus the mixed dW*dt and dt^2 terms, using only the supplied dW) on the compensated GBM diffusion part, with dt-independent multiplicative compound-Poisson jumps, and a plain Monte Carlo price estimate.
---

## SDE Reference

Scalar Ito SDE with multiplicative compound-Poisson jumps (Merton 1976):

    dX(t) = (r - lam*kappa) * X(t-) dt + sigma * X(t-) dW(t) + X(t-) dJ(t),   X(0) = X_0

- `J(t) = sum_{i=1}^{N(t)} (Y_i - 1)`, where `N` is a Poisson process of intensity `lam`, `Y_i = exp(Z_i)`
  and `Z_i ~ N(m, delta^2)` iid, independent of `W` and `N`. At a jump time tau, `X(tau) = Y * X(tau-)`.
- `kappa = E[Y] - 1 = exp(m + delta^2/2) - 1` (derived, not given).
- The diffusion-part coefficients are `a(X) = mu_c*X` with `mu_c = r - lam*kappa`, and `b(X) = sigma*X`. Their
  derivatives are `a' = mu_c`, `b' = sigma` and `a'' = b'' = 0`.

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

- **Method**: the simplified order-2.0 weak Taylor scheme (Kloeden and Platen, Section 14.2) for the diffusion part.
  Jumps are applied multiplicatively. The general form is

      Y_{n+1} = Y_n + a dt + b dW + 0.5 b b' (dW^2 - dt)
                + 0.5 (a' b + a b' + 0.5 b^2 b'') dW dt + 0.5 (a a' + 0.5 a'' b^2) dt^2

  For `a = mu_c X` and `b = sigma X`, this reduces to the per-step growth factor

      A_n     = 1 + mu_c*dt + sigma*dW_n + 0.5*sigma**2*(dW_n**2 - dt)
                  + mu_c*sigma*dW_n*dt + 0.5*mu_c**2*dt**2
      X_{n+1} = X_n * A_n * prod_{jumps i in step n} Y_i

  The double integral `Delta Z = int int dW ds` is replaced by `0.5 * dW * dt`, its conditional mean given `dW`. So the
  scheme consumes **only** the supplied `dW` and draws no auxiliary Gaussian. That substitution is what makes it the
  *simplified* weak-2 scheme: weak order 2 and strong order 1.
- **Positivity**: `A_n` is a quadratic in `dW_n` with discriminant `sigma^2 (sigma^2 dt - 1) < 0`, so `A_n > 0` for
  every `dW_n`. Positivity holds exactly.
- **dt**: 0.01. Use the `dt` passed in: `Nt = max(1, round(T/dt))`, then `dt = T/Nt`, which gives Nt = 25 at the graded call.
- **num_paths**: 400000 (graded). A second graded call uses 100000 with the same dt, T and seed.
- **seed**: 42
- **T**: 0.25
- **Milstein correction** (contained in the scheme): `0.5 * sigma**2 * X_n * (dW**2 - dt)`, using `X_n`.
- **Expected strong order**: 1.0. The extra terms are O(dt^{3/2}) locally and do not change the pathwise rate of the
  Milstein core.
- **Expected weak order**: 2.0 for smooth functionals. The call payoff has a kink at K, but the lognormal smoothing of
  the diffusion part generally preserves the rate in practice. Report what the ladder measures.
- **scheme_family**: `other`, declared honestly. This is not plain Milstein, so the kernel applies the one-sided band
  across the spec's declared strong orders (0.5 and 1.0). A measured strong order near 1.0 is expected.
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
- **Do not double-count the compensator.** The drift is already compensated: `mu_c = r - lam*kappa = 0.10501` with
  `kappa < 0`. If the compensator is added again or dropped, the martingale invariant `E[X_T] = 101.2578` misses by
  about 1.4%. Note that `E[A_n] = 1 + mu_c dt + 0.5 mu_c^2 dt^2`, a second-order match to `exp(mu_c dt)`. That match
  is the scheme's improvement on the mean.
- **Write the extra terms with the start-of-step state.** Every term in `A_n` multiplies `X_n`. The most likely bugs
  are a wrong coefficient on `dW*dt` (it is `mu_c*sigma`, the sum of the two halves `0.5 a'b + 0.5 a b'`) and omitting
  the `0.5 mu_c^2 dt^2` term. Either one leaves strong order 1.0 intact and silently drops the weak order to 1.
- **`dW` hook**: when `dW` is given, use it exactly, take `Nt = dW.shape[1]`, `dt = T/Nt` and `num_paths = dW.shape[0]`,
  and draw no Brownian randomness of your own. Still draw the jumps from `rng_j`.
- **`observables` hook**: accumulate `int_0^T phi(X_s) ds` by the trapezoid rule per step. Take the end-of-step value
  after any jumps in that step. Dynkin runs on `phi in {X, X**2}` against the moment-equivalent generator. If it fails
  on `phi = X` by about 100 s.e. on a correct solver, that is the R36 kernel gap described in the spec, not a solver
  defect.
- **Price estimator**: plain Monte Carlo, `P = exp(-r*T) * max(X_T - K, 0)`, `call_price = mean(P)` and
  `functional_se = {"call_price": std(P, ddof=1)/sqrt(M)}`. The relative s.e. is about 0.2% at 400k and 0.4% at 100k,
  against the 1% gate.
- **Two path counts**: the 400k and 100k calls must give different `call_price` values that agree within their implied
  noise. Never return a constant.
- **No exact sampling.** `problem.md` requires a discretised time-stepping scheme and excludes sampling the per-step
  lognormal or the terminal Poisson-lognormal mixture directly. So this plan steps the diffusion with a Taylor scheme
  and declares no `exact_sampling_components`. The state consumes every supplied `dW`. The jump draws are additional
  auxiliary randomness.
- Return `terminal_paths` (shape `(num_paths,)`), `empirical_mean`, `empirical_variance` (`ddof=1`),
  `functionals = {"call_price": ...}` and `functional_se`. Python stdlib and numpy only, with no work at import.

## Results

Run of `solver.py` (dt=0.01, T=0.25, seed=42):

| num_paths | empirical_mean | empirical_variance | call_price | functional_se |
|---|---|---|---|---|
| 400000 | 101.254844 | 147.234950 | 4.377774 | 0.008682 |
| 100000 | 101.241292 | 146.362675 | 4.361672 | 0.017376 |

Exact: mean 101.257845, variance 147.946718, call_price 4.391246 (Merton series, sanity check only).
Mean error 0.003%, variance error 0.5%, call_price error 0.31% (about 1.6 s.e.). The `dW` and `observables` hooks both run.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 4.81e-03
error_is_estimate: false
observed_order: 0.973
observed_order_se: 5.10e-03
order_floor: 0.50
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 9.18e-06
strong_rel_err_se: 2.60e-08
strong_rel_err_component: 0
design_order: 0.5
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 3.00e-03
invariant_worst_headroom: 1.19
reference_outcome: validated
mean_rel_err: 2.96e-05
variance_rel_err: 4.81e-03
functional_name: call_price
functional_rel_tol: 1.0e-02
functional_rel_error: 1.98e-03
functional_bias_rel: 1.76e-07
functional_se_rel: 1.98e-03
functional_limited_by: sampling
moment_bias_actionable: false
order_check: true
mc_se_rel: 6.78e-03
resolved: true
dynkin_ok: true
dynkin_z: 0.655
dynkin_bar: 2.278
dynkin_seeds: 1
dynkin_replicated: false
ci_mult: 2.0
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: d1ce0b2ed094efc8ed7f2186d891f5cb855a190eff9581ac0d08152e382c8ead
solve_time_s: 0.344
wall_time_s: 8.7
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's own generator; certified: true, Tier A)
- mean_rel_err:            2.96e-05 +/- 2.0 x 0.0192 (se of the mean; 101.2548 vs 101.2578), resolved
- variance_rel_err:        4.81e-03 +/- 2.0 x 0.998 (se of the variance; 147.235 vs 147.947), tolerance 10%
- mc_se_rel:               6.78e-03   resolved: true
- functional_rel_error:    1.98e-03 against functional_rel_tol 1.0e-02  (bias 1.76e-07 + sampling 1.98e-03 -> limited by sampling, binding functional call_price). Value 4.3778 at the graded 400k paths.
- observed_order:          0.973 +/- 0.0051 (expected 0.5 from the spec; one-sided band, so the overshoot is flagged and not failed). Median-based order 0.935.
- weak_order:              indeterminate, at the noise floor (x, x2 and tanh differences within noise or not shrinking)
- dynkin:                  ok. z = 0.655 against bar 2.278 on both per-component test functions (X, X**2), 3 levels. Not replicated: |z - bar| = 1.62 is outside the 0.7 margin, so one seed settled it and the plan was not marginal. The residual order could not be read (finer difference inside its noise), so an assumed order 1 extrapolation was used.
- terminal_law:            not declared
- shape:                   skewness -3.06 +/- 0.011, excess kurtosis 16.39 +/- 0.085
- constraints:             finite true, positivity true (gates); martingale true (drift 3.0e-03 against bar 4.66e-02, headroom 1.19); estimator_stability true
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every moment is within tolerance of the exact moments, MC-resolved, and the Dynkin check now reached a verdict.

### Feedback for solver
- None. The previous 9 came entirely from Dynkin being `unavailable`, which was a spec defect (test functions broadcasting to (M,M) in the kernel), now fixed. It was not a solver issue, and solver.py is unchanged.
- Caveat to keep in REPORT.md: the Dynkin check builds the generator from the spec's own moment-equivalent drift and diffusion, so it would not catch a mis-transcribed jump law beyond those two moments. The weak order 2 claim is not evidenced, since the weak ladder is at the noise floor.

</review>
