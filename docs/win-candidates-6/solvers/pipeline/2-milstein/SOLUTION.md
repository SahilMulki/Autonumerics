---
id: 2
plan_slug: milstein
scheme: milstein
scheme_family: milstein
strategy: Scalar-noise Milstein on X with M = 4 Brownian-bridge substeps per graded step, exact accumulation of V, and the hinge taken as the plain pathwise average of (X(1) - K)^+ over the simulated X. This is the discretised cross-check: its hinge depends on the X scheme.
---

## SDE Reference

Scalar Ito SDE with a per-path random, piecewise-constant volatility, plus its integrated variance as
a second state component:

    dX = mu X dt + sigma(t) X dW,      X(0) = X_0 = 1
    dV = sigma(t)^2 dt,                V(0) = V_0 = 0,        t in [0, T], T = 1

- `mu = 0.03`, `K = 1.8` (hinge strike)
- `sigma(t) = sigma_base + sigma_amp * theta_k` on the k-th quarter `[(k-1)T/4, kT/4)`, k = 1..4,
  with `sigma_base = 0.10`, `sigma_amp = 0.50`, so every sigma lies in [0.10, 0.60].
- `theta_1..theta_4` i.i.d. per path, drawn once before the path starts, independent of W, with
  density `f(theta) = 10 theta (1 - theta^2)^4` and CDF `F(theta) = 1 - (1 - theta^2)^5` on (0, 1).
  Inverse-CDF sampling: `theta = sqrt(1 - (1 - U)**0.2)`, `U ~ Uniform(0, 1)`.
- One Brownian channel. Diffusion `g(X, t) = sigma(t) X`, `dg/dX = sigma(t)`. V has no diffusion.
- State columns of `terminal_paths`: `(X, V)`.

Exact terminal moments (closed form, validated against the moment ODE in the spec):

| quantity | value at T = 1 |
|---|---|
| mean X(1) | 1.030454533953517 |
| var X(1) | 0.09877792215835589 |
| mean V(1) | 0.08860750360750361 |
| var V(1) | 0.000681530445464428 |

Quantity of interest: `hinge = E[(X(1) - K)^+]`, `K = 1.8`. Reference (the spec's
`verification.functional_references`): `0.0054655075565672`. Gate: 8% relative.

Gates from `problem.md`: variance relative error < 6%, mean relative error < 2%, hinge within 8%.
Graded call: `solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)`, then again at `num_paths=100000`;
the two hinge values must **differ** and agree within their sampling noise.

## Numerical Scheme

- **Method**: Milstein (one Brownian channel, so no Levy area is needed even though the state is 2-D;
  the spec marks `milstein_eligible: true`). Per substep of length `h` with increment `dB` and the
  current-quarter volatility `s`:

      X <- X + mu X h + s X dB + 0.5 s^2 X (dB^2 - h)
      V <- V + s^2 h

- **dt**: the graded `dt` (0.01) is the outer grid only; `Nt = max(1, round(T/dt))`, `dt = T/Nt`.
  With supplied `dW` take `Nt = dW.shape[1]`, `dt = T/Nt`.
- **Internal substeps**: fixed **M = 4** per graded step, `h = dt / M`. Use a fixed count, not a cap
  on h: a fixed M keeps the order ladder alive.
- **num_paths**: 400000 (graded); seed 42.
- **T**: 1.0
- **Milstein correction**: `0.5 * sigma(t)^2 * X_n * (dB^2 - h)` on X only. V gets none (zero
  diffusion). Evaluate it at the substep's **left** state `X_n`.
- **Expected strong order**: 1.0 (the spec declares `expected_strong_order_milstein: 1.0`)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (closed form, validated against the moment ODE);
  `functional_references.hinge = 0.0054655075565672` for the hinge. Generator evidence is
  structurally unavailable (`verification.generator` is null: (X, V) is not Markov, because sigma(t)
  is a hidden per-path variable), so Dynkin reports unavailable and the expected ceiling is **9,
  uncertified**. The strong-order study is this plan's distinguishing evidence: a Milstein plan
  measuring about 0.5 has a broken correction term.

## Implementation Notes

**Randomness and the CRN ladder.** Split the seed into independent streams, e.g.
`theta_rng, bm_rng, bridge_rng = np.random.default_rng(seed).spawn(3)`. Draw the `(num_paths, 4)`
thetas from `theta_rng` **first and unconditionally**, so they do not depend on `dt` or on whether
`dW` was supplied. If theta changed between the verifier's `dt`, `dt/2`, `dt/4` calls, the paths
would carry different volatilities and the strong order would read about 0. When `dW` is None, draw
`dW = sqrt(dt) * bm_rng.standard_normal((num_paths, Nt))`. When `dW` is supplied, use it exactly.

**Substeps that consume the supplied increment exactly (Brownian bridge).** For outer step n, draw
`Z = sqrt(h) * bridge_rng.standard_normal((num_paths, M))` and set

    sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n+1] / M      # rows sum to dW[:, n]

This is the exact conditional law of the M sub-increments given their sum. The terminal X of the
exact process depends only on the per-quarter sums of the increments, and those are fixed by `dW`.
So every ladder level approximates the same exact terminal value with O(h) pathwise error, and the
differences shrink at order 1 even though the bridge fill is fresh at each level. Generate `Z` one
outer step at a time (400k x 4 floats) rather than all at once.

**Do not declare `exact_sampling_components`.** Both components are driven by the supplied
increments (X) or by the ladder-invariant thetas (V, whose ladder differences are exactly zero and
excused automatically). There is nothing to excuse. Declaring it would hide a broken correction
term.

**Quarter boundaries.** At `dt = 0.01` the jumps at t = 1/4, 1/2, 3/4 fall on outer grid nodes (25
outer steps per quarter), and with fixed M they fall on substep nodes too, at every ladder level
(0.01, 0.005, 0.0025). Pick the quarter from the outer step's left endpoint,
`k = min(3, floor(4 * t_n / T + 1e-12))`. For a general `dt` where a step straddles a boundary, use
the exact integrated variance over the substep, `v = int sigma^2 ds`: `V += v`, and in the X update
use `s_eff = sqrt(v / h)`. Never use the left-endpoint sigma on a straddling step: that is an
O(sqrt(dt)) pathwise error.

**Choosing M (evidence).** Plan-creator scratch run, 200k paths, same thetas and same fine Brownian
path, Milstein vs the exact lognormal step at `h = 0.01 / M`:

| M | hinge bias | var X bias | rms pathwise error |
|---|---|---|---|
| 1 | -0.165% | -0.064% | 2.0e-4 |
| 2 | -0.081% | -0.032% | 1.0e-4 |
| 4 | **-0.040%** | **-0.016%** | 5.1e-5 |
| 8 | -0.021% | -0.008% | 2.5e-5 |
| 16 | -0.010% | -0.004% | 1.3e-5 |

The bias halves with M (first order, as expected). The crude hinge's sampling SE at 400k paths is
about 1.5% relative and the var X SE is about 0.3%. At M = 4 the hinge bias is about 1/40 of its
SE, and going to M = 8 moves the graded hinge by 0.02%, well inside the noise. So the graded
quantities have stopped moving at M = 4. Cost: 400 substeps of a few 400k-array operations, a few
seconds. The solver may raise M if the evaluator reports a bias-limited functional
(`functional_limited_by: bias`). It cannot change the graded `dt`.

**Hinge.** `hinge = mean(max(X(1) - K, 0))` over the simulated X column, and
`functional_se = std(payoff, ddof=1) / sqrt(n)` (about 1.5% relative, so about 5x inside the 8%
gate). Keep it a pathwise average of the simulated X. Do not substitute a Black-Scholes-given-V
formula: this plan's job in the pool is a hinge that depends on the X discretisation, so its
agreement with a plan using a different estimator is an independent check. The value is a
sample average, so it differs between the 400k and 100k calls, which satisfies the two-count
gate. Never return a deterministic quadrature value.

**Constraints.** X > 0 is guaranteed: Milstein's one-step map for GBM is
`X (1 + mu h + s dB + 0.5 s^2 (dB^2 - h))`, and the bracket is a quadratic in dB with negative
discriminant, so it is strictly positive. V(1) lies in [0.01, 0.36] on every path. Everything
must be finite. Output columns are exactly `(X, V)`.

**Output.** `terminal_paths` `(num_paths, 2)`; `empirical_mean` and `empirical_variance` (`ddof=1`)
as per-column lists; `functionals = {"hinge": float}`; `functional_se = {"hinge": float}`. Implement
the `observables` hook (trapezoid accumulation of `phi(state)` on the outer grid, where `state` is
the `(num_paths, 2)` array) and return `path_integrals` when it is given. Use numpy and the standard
library only, and do no work at import time.

**Invariants the evaluator checks (ungated, 4 s.e.).** `E[X^2 e^{-V}] = e^{2 mu T}`,
`E[e^{mu T - V}/X] = 1`, and for `Z = (log X - mu T + V/2)/sqrt(V)`, `E[Z] = 0` and `E[Z^2] = 1`. The
last one catches X and V driven by different theta draws, so both columns must come from the same
`s` array.

## Results

Run: `uv run python solver.py` (M = 4 Milstein substeps per graded step, dt = 0.01, seed 42, ~4 s).

| num_paths | mean X | var X | mean V | var V | hinge (se) |
|---|---|---|---|---|---|
| 400000 | 1.029964 | 0.099161 | 0.0885927 | 0.00068011 | 5.5347e-03 (8.5e-05) |
| 100000 | 1.027990 | 0.097455 | 0.0885404 | 0.00067704 | 5.2647e-03 (1.6e-04) |
| exact | 1.030455 | 0.098778 | 0.0886075 | 0.00068153 | 5.4655e-03 (ref) |

At 400000 paths: mean X rel err 0.05%, var X 0.39%, mean V 0.02%, var V 0.21%, hinge +1.3% (gate 8%).
The two hinge values differ and agree within their noise. The `dW` hook and `observables` hook both
work. Quick CRN check (20000 paths, supplied dW at 100/200/400 steps, vs finest): strong order 1.04.

## Evaluation

(See the metrics and review blocks below.)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 3.875e-03
error_is_estimate: false
observed_order: 1.0034
observed_order_se: 0.0123
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 6.146e-05
strong_rel_err_se: 4.623e-07
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 3.604e-03
invariant_worst_headroom: 0.3964
reference_outcome: validated
mean_rel_err: 4.759e-04
variance_rel_err: 3.875e-03
functional_name: hinge
functional_rel_tol: 0.0800
functional_rel_error: 0.0155
functional_bias_rel: 6.057e-05
functional_se_rel: 0.0154
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 2.540e-03
moment_bias_actionable: false
accuracy_seeds: 16
accuracy_seed_median_rel_error: 2.431e-03
accuracy_seed_median_se_rel: 7.816e-04
accuracy_refined_num_paths: 800000
accuracy_refined_rel_error: 1.902e-03
accuracy_refined_se_rel: 4.740e-03
order_check: true
mc_se_rel: 3.398e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: a46cdca37eb9cedb8aabb5da8541b953393ae1b0d7ef9b4d1376a1f0500d7841
solve_time_s: 3.7610
wall_time_s: 108.3300
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Every measurable check passed. The score is 9 and not 10 because the Dynkin generator check could not run. That comes from the problem, not from this solver. Details are under "Feedback for solver".

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's moment ODE; `reference_outcome: validated`)
- mean_rel_err:            4.76e-04 +/- 2.0 x 5.0e-04 (X, se 4.98e-04 absolute on a mean of 1.030); V component 1.67e-04 against a 2% tolerance. Both are far inside the 2% gate.
- variance_rel_err:        3.88e-03 +/- 2.0 x 3.4e-04 absolute (X, se 3.37e-04 on a variance of 0.0992); V component 2.09e-03. The gate is 6%.
- mc_se_rel:               3.40e-03   resolved: true  (CI half-widths 0.68% for X and 0.46% for V, against a 3% bar, at 400000 paths). The comparison is decisive and not MC-inconclusive.
- functional_rel_error:    1.55e-02 against functional_rel_tol 8.0e-02  (bias 6.06e-05 + sampling 1.54e-02 -> limited by sampling, binding functional hinge). The error is carried by the sampling term alone, and the dt bias is 0.004% of the tolerance. The graded-seed hinge is 5.535e-03 +/- 8.5e-05 against the reference 5.4655e-03, a +1.3% deviation. The 16-seed study gives a median graded variance error of 2.43e-03 +/- 7.8e-04, so the single-seed 3.9e-03 is typical. The 2x-path refinement (800000) read 1.9e-03 +/- 4.7e-03, which is consistent and unresolved; the refinement carries no verdict.
- observed_order:          1.0034 +/- 0.0123 (expected 1.0 from `expected_strong_order_milstein`; order_band: one-sided below the declared floor). The median-based estimate is 0.991. This is a real first-order Milstein reading on component X. Component V is integrated exactly, with ladder differences at roundoff (8e-16 against a floor of 8.9e-14), so its order abstained (`orders_ok: "unresolved"`). That is a property of the estimator and not a defect. The kernel excuses it and binds the verdict to X.
- strong error:            6.15e-05 +/- 4.6e-07 relative at dt0; the reverse-triangle bound is 8.66e-05. No `strong_rel_err_max` is declared, so this is informational.
- weak_order:              1.09 (x2 test fn 0.90, tanh 1.29; the plain `x` test function is at the noise floor and excluded). Reported, never scored on.
- dynkin:                  not run, `unavailable`. See below. This is why the plan is 9 and not 10.
- terminal_law:            not declared (`terminal_law_ok: unavailable`). The spec says neither marginal is a standard family.
- shape:                   X(1): skewness 1.053 +/- 0.014, excess kurtosis 2.619 +/- 0.164. V(1): skewness 0.437 +/- 0.004, excess kurtosis 0.098 +/- 0.011. These are context only, and no shape gate applies.
- constraints:             finite, shape, X_positive and V_range (all gated): pass, with drift 0 and 6 decades of headroom, so `neg_fraction` is 0. The martingale invariants (4 s.e.) pass at max drift 3.6e-03 against a bar of 8.98e-03 (worst headroom 0.40 decades). The estimator_stability batch scatter is 1.97e-03 against a bar of 1.0e-02. `gate_violation: false`, `invariants_ok: true`.
- cross-moment / reported moments: `reported_moments_agree: true` (relative difference 0.0, so `ddof=1` is used correctly).
- moment bias:             the Richardson variance extrapolation reads a real but tiny dt bias, 1.5e-04 relative, which is 0.25% of the 6% tolerance. It is not actionable. The mean bias is 4.9e-07.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. The rubric gives 9 when all of the 10-row conditions hold but `dynkin_ok` never reached a verdict. The certification tier is A, which allows up to 10, so the rubric is the binding limit. `certified: false`.

### Why Dynkin is unavailable
`detail.dynkin_ok.reason` says the generator could not be built. `drift_expression` is guidance prose, and `verification.generator` is deliberately null in the spec. The pair (X, V) is not Markov, because sigma(t) is a hidden per-path draw that is not a function of (X, V, t), so any evaluable generator would belong to a different SDE. `generator_note` in the spec states this and predicts the ceiling of 9, uncertified, on every correct plan. The kernel result matches that prediction (`provenance_as_expected: true`). This is a property of the problem and not of this solver. It does not count against this plan, and no solver change can lift it. The generator-implied identities are covered by the ungated martingale invariants, which pass here. The Dynkin check was `unavailable` in this run, and `dynkin_replicated: false` because more seeds cannot change a non-verdict. I found no undeclared surrogate. The reference route was `analytic_moments`, validated against the moment ODE, so nothing was missed on the formulator side.

### Feedback for solver
- No defect found. The Milstein correction `0.5*s^2*X*(dB^2 - h)` is applied at the left state with the right sign, and the measured strong order of 1.003 +/- 0.012 confirms it. A broken correction would read about 0.5.
- The Brownian-bridge sub-stepping consumes the supplied `dW` exactly, and the thetas come from a stream that does not depend on `dt` or `dW`, so the CRN ladder is clean. `exact_sampling_components` is correctly not declared: X is stepped with the supplied increments, so declaring it would hide a defect.
- The hinge is limited by sampling (1.54%), not bias, and it sits at about 1/5 of the 8% gate. More `dt` refinement would not help it, since the bias is 6e-05. If a tighter hinge were wanted, the lever is variance reduction (for example conditioning on V), but this plan's job in the pool is the discretised cross-check, so leaving it as a plain pathwise average is the right design.
- The 9 is capped by the generator being unavailable. The solver should not try to change anything in response, because the cap cannot be moved from the solver side.
- Source scan: no `state_clip` warning is relevant (X is multiplicative, with no clipping statement after the update).

</review>
