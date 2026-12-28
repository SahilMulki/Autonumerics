---
id: 3
plan_slug: euler-maruyama-pathwise-cv
scheme: euler-maruyama
scheme_family: euler-maruyama
exact_sampling_components: 1
strategy: Integrate X by Euler-Maruyama on the given grid, draw C from its exact shock law, and estimate the hinge directly from each path's simulated trigger and payoff, with no conditional formula, under a linear control variate on the independent drivers with exact means; this is the formula-free cross-check of the hinge.
---

## SDE Reference

Scalar GBM with five fixed-date, mean-one multiplicative shocks, carried as a two-component
state in the **graded coordinates (log X, C)**:

    dX = mu X dt + sigma X dW,   X(0) = 1,   t in [0, T], T = 1
    X(t_k+) = X(t_k-) * Y_k,     C(t_k+) = C(t_k-) + log Y_k,   C(0) = 0
    t_1..t_5 = 0.2, 0.4, 0.6, 0.8, 1.0   (shock 5 lands AT maturity and must be applied)
    Y_k = exp(a_k Z_k) / E[exp(a_k Z_k)],   log Y_k = a_k Z_k - kappa_k

so `log X(1) = (mu - sigma^2/2) T + sigma W(1) + C(1)` exactly.

| parameter | value |
|---|---|
| mu, sigma | 0.03, 0.20 |
| X_0, C_0 | 1.0, 0.0 |
| a_1..a_5 | 0.25, 0.50, 2.40, 1.05, 0.49 |
| lam (Poisson mean of Z_2) | 2.6 |
| K, cstar | 1.15, 1.20 |

Shock laws (Z_1..Z_5 mutually independent and independent of W, drawn once per path before the
path starts):

- `Z_1`: discrete on j = 0..23, `P(Z_1 = j) = w_j / 384`, `w_j = 3 + (j**3 % 29)` =
  3, 4, 11, 30, 9, 12, 16, 27, 22, 7, 17, 29, 20, 25, 21, 14, 10, 15, 6, 18, 28, 13, 8, 19.
  `E Z_1 = 11.9921875`, `E Z_1^2 = 183.356770833333`.
- `Z_2 ~ Poisson(2.6)`, unbounded support.
- `Z_3 = U_1 + U_2 + U_3` (Irwin-Hall n = 3), `U_i ~ Uniform(0,1)`; mean 1.5, var 0.25.
- `Z_4 ~ N(0, 1)`.
- `Z_5 = U_4 ~ Uniform(0,1)`.

Log-MGF normalisers `kappa_k = log E[exp(a_k Z_k)]` (closed form, from `shocks.laws`):

| k | expression | value |
|---|---|---|
| 1 | `log(sum_j w_j exp(a_1 j) / 384)` | 4.065654957489 |
| 2 | `lam*(exp(a_2) - 1)` | 1.686675303820 |
| 3 | `3*log((exp(a_3) - 1)/a_3)` | 4.288293936371 |
| 4 | `a_4**2 / 2` | 0.551250000000 |
| 5 | `log((exp(a_5) - 1)/a_5)` | 0.254984225941 |
| sum `K_tot` | | 10.846858423621 |

Graded quantities:

- `terminal_paths`: shape `(num_paths, 2)`, columns **(log X(1), C(1))** — column 0 is the LOG of
  X(1). (The contract's "(X, Y)" label is generic; the problem body fixes the columns.)
- `empirical_mean`, `empirical_variance` (ddof=1): lists of 2 floats.
- Exact terminal moments: `E[log X(1)] = -2.693811548621`, `Var[log X(1)] = 5.724021445719`,
  `E[C(1)] = -2.703811548621`, `Var[C(1)] = 5.684021445719`. Gates: variance rel. error < 6%,
  mean rel. error < 2%.
- `functionals["hinge"] = E[ 1{C(1) >= cstar} (X(1) - K)^+ ]`, gated at 12% relative.
  Reference (documentation only, never return it): `0.6948367`; trigger probability ~5.2%.

Graded calls: `solve_sde(num_paths=1000000, dt=0.01, T=1, seed=42)` and again with
`num_paths=250000`. Both reported values of every quantity must **differ** and agree within the
sampling noise the two counts imply — a constant fails. Signature to implement (pipeline form,
the extra hooks default to None):

    def solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None) -> dict

`Nt = max(1, round(T/dt)); dt = T/Nt`. numpy + standard library only (no scipy).

## Numerical Scheme

- **Method**: Euler-Maruyama on X, `X_{n+1} = X_n (1 + mu h + sigma dW_n)`, with the shocks applied
  multiplicatively at their dates and C accumulating `log Y_k`.
- **dt**: the graded `dt` (0.01) is the outer grid; this plan does not choose it.
- **Internal substeps**: **fixed `M = 1`** (`h = dt`). EM's bias on GBM at `h = 0.01` is ~5e-6 on
  the mean of `log X` and ~2e-5 on its variance, far below the 2% and 6% gates and below the
  hinge's ~0.7% sampling error. **Confirm** by running `M = 1, 2, 4` at the same seed and
  recording the four moments and the hinge in Results. Keep `M = 1` if nothing moves by more
  than ~1/10 of its gate or SE. If you raise `M`, keep it a fixed count (`h = dt/M`) and never pin
  `h`.
- **num_paths**: 250000 (`evaluation_thresholds.num_paths`); graded call also at 1000000.
- **seed**: 42
- **T**: 1.0
- **Expected strong order**: 0.5 (multiplicative noise, so EM is order one-half; the spec's
  `expected_strong_order`), measured on column 0. Column C does not consume `dW` and is declared in
  `exact_sampling_components`. Its CRN differences are exactly zero, because the shocks are drawn
  identically at every level.
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`analytic_moments`, exact at T = 1) for both
  columns; Dynkin on the continuous generator, with test functions of `log X - C` only; and the
  hinge gated at 12% against the harness reference.

## Implementation Notes

### Stepping

- Step the shock-free factor in log space: `logXt += log(1 + mu*h + sigma*dw)`, then
  `log X = logXt + C`. The factor is negative only if `dw < -(1 + mu h)/sigma`, a ~50-standard-
  deviation event at `h = 0.01`. Still guard it with `np.maximum(factor, 1e-300)`, count the
  clips (expect 0) and report the count. The gated `finite` constraint requires both columns
  finite.
- **When `dW` is None** (the graded calls): draw increments `sqrt(h)*rng.standard_normal(N)` one
  step at a time. Never materialise `(1e6, Nt)`.
- **When `dW` is supplied** (the CRN ladder): use its columns exactly. If `M > 1`, split each
  column with a Brownian bridge:
  `Zs = sqrt(h)*rng.standard_normal((N, M)); sub = Zs - Zs.mean(axis=1, keepdims=True) + dW[:, n:n+1]/M`.
- Keep `W1 = sum of all increments` (W(1)) for the control variate.

### RNG, shock dates, observables

1. `rng = np.random.default_rng(seed)`. Draw the shocks **first, in this fixed order, independent
   of dt, M and whether `dW` is supplied**: `Z_1` (inverse-CDF on the cumulative weights via
   `searchsorted` on `rng.random(N)`), `Z_2 = rng.poisson(2.6, N)`, `U = rng.random((N, 3))`,
   `Z_4 = rng.standard_normal(N)`, `U_4 = rng.random(N)`. Then draw the Brownian normals.
2. Apply shock k at the end of the first outer step whose end time reaches `t_k`, i.e. after outer
   step `n` with `(n+1)*dt >= t_k - 1e-12`, for any `Nt`. Shock 5 lands at the final grid point
   and **must** be applied.
3. `observables`: at each outer grid point, evaluate `phi` on the **(N, 2) array (log X, C)** and
   accumulate with the trapezoid rule. The declared test functions depend on `log X - C` only,
   which the shocks leave unchanged.

### The hinge estimator: pathwise, no conditional formula

Per path: `payoff = (C(1) >= 1.20) * max(exp(log X(1)) - 1.15, 0)`, using this path's own simulated
EM value and its own sampled trigger. The trigger fires on ~5.2% of paths and those paths carry
almost all the value, so the naive per-path relative standard deviation is ~11. This plan takes no
analytic step beyond the normalisers `kappa_k`, so it checks the hinge independently of any
conditional-expectation algebra.

**Linear control variate on the independent drivers.** Every control has an exact mean:

| control | exact mean |
|---|---|
| `W1`, `W1**2` | 0, 1 |
| `Z_1`, `Z_1**2` | 11.9921875, 183.356770833333 |
| `Z_2`, `Z_2**2` | 2.6, 9.36 |
| `Z_3`, `(Z_3 - 1.5)**2` | 1.5, 0.25 |
| `Z_4`, `Z_4**2` | 0, 1 |
| `U_4`, `(U_4 - 0.5)**2` | 0.5, 1/12 |
| `Y_k = exp(a_k Z_k - kappa_k)`, k = 1..5 | 1 each |
| `prod_k Y_k * exp(sigma W1 - sigma^2/2)` | 1 (independence) |

Centre each control by its exact mean, fit the coefficients by least squares on the sample, and
report the adjusted mean with `functional_se["hinge"] = std(adjusted, ddof=1)/sqrt(N)`. The
exponential controls are heavy-tailed. Keep one only if it lowers the measured SE, and fix the
control set once rather than re-choosing it per seed. Measured on 1e5 paths: relative SE at 1e6
of about **0.92-1.1% raw and about 0.70% with the controls**, against a 12% gate. At 250k paths,
expect about twice that.

### Two-count check

The 1e6 and 250k estimates are independent-size Monte Carlo estimates. They will differ, at the
~1-2% level, and should agree within `~2*sqrt(se_1e6^2 + se_250k^2)`. Print both values and the
ratio of their difference to that combined SE in `__main__`.

### Output

`terminal_paths` (N, 2) float64 = (log X(1), C(1)); `empirical_mean`, `empirical_variance`
(ddof=1) as lists; `functionals = {"hinge": ...}`; `functional_se = {"hinge": ...}`;
`num_paths`, `dt`, `T`; `path_integrals` when `observables` is given. The reference
`0.6948367` is for sanity only: never return it. Keep `solve_sde` importable, with no work at
module load.

## Results

Run: `uv run python workspace/sde_shock_cascade_call/plans/3-euler-maruyama-pathwise-cv/solver.py`
(seed 42, dt 0.01, T 1, M = 1). Columns are (log X(1), C(1)). Exact: mean (-2.693812, -2.703812),
variance (5.724021, 5.684021).

| num_paths | mean (log X, C) | variance (log X, C) | mean rel err | var rel err | hinge | SE (CV) | raw hinge / raw SE |
|---|---|---|---|---|---|---|---|
| 1,000,000 | -2.693348, -2.703697 | 5.727731, 5.688446 | 1.7e-4, 4.2e-5 | 6.5e-4, 7.8e-4 | 0.694564 | 0.000400 | 0.700096 / 0.009680 |
| 250,000 | -2.693915, -2.704035 | 5.751541, 5.709717 | 3.9e-5, 8.3e-5 | 4.8e-3, 4.5e-3 | 0.694536 | 0.000800 | 0.709158 / 0.017498 |

- Hinge reference 0.6948367 (documentation only): the 1e6 estimate is 0.04% off, the 250k estimate
  0.04% off, against a 12% gate.
- Two-count check: difference 2.8e-5, combined SE 8.9e-4, ratio 0.03 (the values differ and agree
  within the noise). Trigger fraction 5.25% / 5.35%. Clipped EM factors: 0 in every run.
- The control set (12 moment controls, 5 `Y_k`, and the product control) cuts the hinge SE about
  24x against the raw per-path estimator. Honesty check over 12 other seeds at 250k: seed-to-seed sd
  8.6e-4 against a reported SE of 8.0e-4, and the seed mean sits 0.47 SE from the reference.
- Substep check (common dW, 200k paths, M = 1 / 2 / 4): log X mean -2.693610 / -2.693611 / -2.693608,
  log X variance 5.716884 / 5.716882 / 5.716850, hinge 0.695422 / 0.695467 / 0.695429 with SE
  8.9e-4. Nothing moves beyond a small fraction of its gate or SE, so M = 1 is kept.
- Hooks: an explicit `dW` gives `dt = 0.01` from its shape; `observables` returns `(num_paths,)`
  path integrals (evaluated on the (log X, C) state).

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 4.808e-03
error_is_estimate: false
observed_order: 0.5019
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 1.814e-03
strong_rel_err_se: 4.363e-06
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
invariants_not_reported: ['unit_mean_shocks']
reference_outcome: validated
mean_rel_err: 8.274e-05
variance_rel_err: 4.808e-03
functional_name: hinge
functional_rel_tol: 0.1200
functional_rel_error: 1.189e-03
functional_bias_rel: 3.778e-05
functional_se_rel: 1.152e-03
functional_limited_by: sampling
accuracy_seeds: 16
accuracy_seed_median_rel_error: 2.891e-03
accuracy_seed_median_se_rel: 5.521e-04
accuracy_refined_num_paths: 500000
accuracy_refined_rel_error: 2.176e-03
accuracy_refined_se_rel: 3.779e-03
order_check: unresolved
mc_se_rel: 2.673e-03
resolved: true
dynkin_z: 1.7046
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: d0866885cedad20a1bfee4ea54f171f80e0af0883c09aad7cc705f421d6daa07
solve_time_s: 0.5250
wall_time_s: 68.2100
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, reference_outcome validated; `moment_ode` also declared and closes exactly)
- mean_rel_err:            col 0 3.9e-05, col 1 8.3e-05 against tol 2e-2 (se 4.80e-03 / 4.78e-03 at 250k paths; 2 x se = 9.6e-03, so the mean is inside noise, not a measured bias)
- variance_rel_err:        col 0 4.81e-03, col 1 4.52e-03 against tol 6e-2 (se 1.54e-02 / 1.52e-02 absolute, 2 x se about 5.4e-03 relative)
- mc_se_rel:               2.67e-03   resolved: true (ci_width_rel 5.37e-03 on both components against a bar of 0.03)
- functional_rel_error:    1.19e-03 against functional_rel_tol 0.12 (bias 3.78e-05 + sampling 1.152e-03 -> limited by sampling, binding functional hinge). The hinge at the graded 250k call is 0.694536 against the documented 0.6948367. This is the ladder-based measurement and not an answer-key comparison.
- observed_order:          0.5019 +/- 0.0049 on component 0 (expected 0.5, one-sided below the declared floor). Component 1 (C) is declared in `exact_sampling_components`, so its CRN differences are exactly zero and the order check abstained there (`orders_ok: "unresolved"`).
- weak_order:              indeterminate, at the noise floor (all three observables read w0, w1 within noise: 1.5e-06 / 7.2e-06 on x)
- dynkin:                  ok, z = 1.70, -0.05 and 1.68 on the three test functions against a family-wise bar of 2.43. Not replicated: |z - bar| = 0.72 is outside the 0.7 margin, so one seed settled it and this plan was not marginal.
- terminal_law:            not declared (spec `terminal_law: null`; the mixture has no per-component law the KS tier can read)
- shape:                   skewness 0.050 +/- 0.004, excess kurtosis -0.217 +/- 0.008 (spec records -0.22)
- constraints:             finite: pass (drift 0.0, 6 decades of headroom); unit_mean_shocks: not_reported (declared non-gate, deliberately unchecked in the spec)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved; the order study reported "unresolved" and is not counted against the plan either way

Skip vocabulary, stated plainly. `orders_ok: "unresolved"` is the estimator abstaining on the C leg: the plan declared `exact_sampling_components: 1` and its pathwise difference there is exactly zero. This is a property of the estimator and of a correctly declared exact leg, not a solver defect, and it costs the plan nothing. It is not a pass either, so the strong-order evidence rests on column 0 alone, where the EM order is measured cleanly at 0.502. `cross_plan_agreement` and `cross_check_ok` are `unavailable`: no sibling evidence was supplied and the spec declares no ordering between functionals. `surrogate_ok` is `unavailable` because Path A takes the closed form and does not need a surrogate. `provenance_as_expected` holds.

The 10 is earned on the independent route (analytic moments) plus a clean Dynkin verdict, with the three generator test functions all in the log X minus C coordinate, which the shocks leave invariant. Dynkin does not exercise the five shocks, so their correctness rests on the exact C moments, the finite constraint and the hinge. All three of those pass.

Two-count check, which the kernel does not itself score (R42 in the ledger): the plan's own printed 1e6 / 250k hinges are 0.694564 / 0.694536, difference 2.8e-05 against a combined se of 8.9e-04. The two values differ, so they are not a constant, and they agree well inside the noise.

Accuracy seed study (16 seeds, median rule): median variance error 2.89e-03 +/- 5.5e-04, p10 7.6e-04, p90 5.1e-03. The refine run at 500k paths reads 2.18e-03 +/- 3.78e-03, which does not separate from the graded 4.81e-03 +/- 5.35e-03. That is why `accuracy_refine.resolved` is false, and it is not a defect. All of these errors sit about an order of magnitude inside the 6e-2 gate.

Measured dt bias: `moment_bias.real` is false for both moments, and the hinge ladder bias is 3.8e-05 against a 0.12 gate. The plan's own M = 1 / 2 / 4 substep check agrees with that.

### Feedback for solver
- None. Score 10, certified.
- Observation only, not a requested change: `functional_limited_by` is `sampling`, with 1.15e-03 of sampling against 3.8e-05 of bias, so the graded hinge is not `dt`-limited and nothing about the step would improve it. The hinge standard error is already about 100x inside the gate.
</review>
