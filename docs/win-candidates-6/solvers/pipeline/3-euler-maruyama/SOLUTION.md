---
id: 3
plan_slug: euler-maruyama
scheme: euler-maruyama
scheme_family: euler-maruyama
strategy: Euler-Maruyama on X with M = 16 Brownian-bridge substeps per graded step, exact accumulation of V, and the hinge taken as the plain pathwise average of (X(1) - K)^+. This is the baseline control, with the slowest strong order and the largest step bias in the pool.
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
- One Brownian channel. Drift `[mu X, sigma(t)^2]`, diffusion `[sigma(t) X, 0]`.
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

- **Method**: Euler-Maruyama. Per substep of length `h` with increment `dB` and current-quarter
  volatility `s`:

      X <- X + mu X h + s X dB
      V <- V + s^2 h

- **dt**: the graded `dt` (0.01) is the outer grid only; `Nt = max(1, round(T/dt))`, `dt = T/Nt`.
  With supplied `dW` take `Nt = dW.shape[1]`, `dt = T/Nt`.
- **Internal substeps**: fixed **M = 16** per graded step, `h = dt / M`. Use a fixed count, not a cap
  on h: a fixed M keeps the order ladder alive.
- **num_paths**: 400000 (graded); seed 42.
- **T**: 1.0
- **Milstein correction**: not applicable.
- **Expected strong order**: 0.5 (the spec's `expected_strong_order`; multiplicative noise)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (closed form, validated against the moment ODE);
  `functional_references.hinge = 0.0054655075565672` for the hinge. Generator evidence is
  structurally unavailable (`verification.generator` is null: (X, V) is not Markov, because sigma(t)
  is a hidden per-path variable), so Dynkin reports unavailable and the expected ceiling is **9,
  uncertified**.

## Implementation Notes

**Randomness and the CRN ladder.** Split the seed into independent streams, e.g.
`theta_rng, bm_rng, bridge_rng = np.random.default_rng(seed).spawn(3)`. Draw the `(num_paths, 4)`
thetas from `theta_rng` **first and unconditionally**, so they do not depend on `dt` or on whether
`dW` was supplied. If theta changed between the verifier's `dt`, `dt/2`, `dt/4` calls, the strong
order would read about 0 and the order study would fail the plan. When `dW` is None, draw
`dW = sqrt(dt) * bm_rng.standard_normal((num_paths, Nt))`. When `dW` is supplied, use it exactly.

**Substeps that consume the supplied increment exactly (Brownian bridge).** For outer step n, draw
`Z = sqrt(h) * bridge_rng.standard_normal((num_paths, M))` and set

    sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n+1] / M      # rows sum to dW[:, n]

This is the exact conditional law of the sub-increments given their sum. Generate it one outer step
at a time (400k x 16 floats, about 51 MB), not as one `(num_paths, Nt*M)` block.

**Do not declare `exact_sampling_components`.** X is stepped with the supplied increments. V's only
randomness is the ladder-invariant theta, so its ladder differences are exactly zero and are
excused automatically.

**Quarter boundaries.** At `dt = 0.01` the jumps at t = 1/4, 1/2, 3/4 fall on outer grid nodes (25
outer steps per quarter), and with fixed M they fall on substep nodes too, at every ladder level.
Pick the quarter from the outer step's left endpoint, `k = min(3, floor(4 * t_n / T + 1e-12))`. For
a general `dt` where a step straddles a boundary, use the exact integrated variance over the
substep, `v = int sigma^2 ds`: `V += v`, and in the X update use `s_eff = sqrt(v / h)`.

**Choosing M (evidence).** Plan-creator scratch run, 200k paths, same thetas and same fine Brownian
path, EM vs the exact lognormal step at `h = 0.01 / M`:

| M | hinge bias (se) | var X bias | rms pathwise error |
|---|---|---|---|
| 1 | -1.65% (0.10%) | -0.14% | 7.9e-3 |
| 2 | -0.76% (0.07%) | -0.05% | 5.6e-3 |
| 4 | -0.39% (0.05%) | -0.04% | 4.0e-3 |
| 8 | -0.25% (0.04%) | -0.02% | 2.8e-3 |
| **16** | **-0.14% (0.03%)** | **-0.014%** | 2.0e-3 |

At M = 1, EM's hinge bias (-1.65%) is larger than the crude hinge's own sampling SE at 400k paths
(about 1.5%). The formulator saw this too: EM at dt = 0.01 measured -1.6% and -3.4% on two seeds.
At M = 16 the bias is about 1/10 of the SE, and doubling again would move the graded hinge by
about 0.07%, well inside the noise. So M = 16 is where the graded quantities stop moving relative
to their gate and their SE. The rms pathwise error falls as sqrt(h), which is the order-0.5
signature the ladder will measure. Cost: 1600 substeps over 400k paths, roughly 5-15 s. The solver
may raise M if the evaluator reports `functional_limited_by: bias`. It cannot change the graded
`dt`.

**Hinge.** `hinge = mean(max(X(1) - K, 0))` over the simulated X column, and
`functional_se = std(payoff, ddof=1) / sqrt(n)` (about 1.5% relative). Keep it a pathwise average of
the simulated X. That way this plan's hinge depends on the X discretisation, and it is not
replaced by a closed-form-given-V formula. As a sample average it differs between the 400k and
100k calls, which satisfies the two-count gate. Never return a deterministic quadrature value.

**Constraints.** X > 0: an EM step crosses zero only if `s dB < -(1 + mu h)`, which at s = 0.6 and
h = 6.25e-4 is a roughly 67-sigma increment, so it is not a practical concern. Still verify
`np.all(X > 0)` in the self-test. V(1) lies in [0.01, 0.36] on every path. Everything must be
finite. Output columns are exactly `(X, V)`.

**Output.** `terminal_paths` `(num_paths, 2)`; `empirical_mean` and `empirical_variance` (`ddof=1`)
as per-column lists; `functionals = {"hinge": float}`; `functional_se = {"hinge": float}`. Implement
the `observables` hook (trapezoid accumulation of `phi(state)` on the outer grid, where `state` is
the `(num_paths, 2)` array) and return `path_integrals` when it is given. Use numpy and the standard
library only, and do no work at import time.

**Invariants the evaluator checks (ungated, 4 s.e.).** `E[X^2 e^{-V}] = e^{2 mu T}`,
`E[e^{mu T - V}/X] = 1`, and for `Z = (log X - mu T + V/2)/sqrt(V)`, `E[Z] = 0` and `E[Z^2] = 1`.
EM's step bias shows up first in the third and fourth of these, so watch their z values. Both
columns must come from the same `s` array.

## Results

Run: `solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)`, M = 16 Brownian-bridge substeps, about 9.7 s.

| quantity | empirical | exact | rel. error |
|---|---|---|---|
| mean X(1) | 1.029964 | 1.030455 | 0.05% |
| var X(1) | 0.0991706 | 0.0987779 | 0.40% |
| mean V(1) | 0.0885927 | 0.0886075 | 0.02% |
| var V(1) | 0.00068011 | 0.00068153 | 0.21% |

- hinge = 0.0055313 (se 8.5e-05, about 1.5% relative) vs reference 0.0054655: +1.2% relative, gate 8%.
- Second call at `num_paths=100000`: hinge = 0.0052630, differs from the 400k value (as the two-count gate requires).
- Constraints: X > 0 on every path, all finite, V(1) in [0.0182, 0.2528] inside [0.01, 0.36].
- Invariants (z, 4 s.e. bar): E[X^2 e^{-V-2mu}] -0.52, E[e^{mu-V}/X] +1.70, E[Z] -1.59, E[Z^2] +1.74.
- Hooks: explicit `dW` (including a non-nested Nt = 7 grid that exercises the quarter-straddle exact-variance branch) and `observables` (trapezoid on the outer grid, state passed as the (num_paths, 2) array) both run.
- Generator evidence unavailable by construction, so the expected ceiling is 9, uncertified.

## Evaluation

Kernel run `cli.py evaluate` on the analytic path (Path A), full record in `evaluation.json`.

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 3.976e-03
error_is_estimate: false
observed_order: 0.4810
observed_order_se: 0.0116
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 3.918e-03
strong_rel_err_se: 2.704e-05
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 3.907e-03
invariant_worst_headroom: 0.3615
reference_outcome: validated
mean_rel_err: 4.760e-04
variance_rel_err: 3.976e-03
functional_name: hinge
functional_rel_tol: 0.0800
functional_rel_error: 0.0155
functional_bias_rel: 7.767e-05
functional_se_rel: 0.0154
functional_limited_by: sampling
accuracy_seeds: 16
accuracy_seed_median_rel_error: 2.387e-03
accuracy_seed_median_se_rel: 7.739e-04
accuracy_refined_num_paths: 800000
accuracy_refined_rel_error: 1.902e-03
accuracy_refined_se_rel: 4.738e-03
order_check: true
mc_se_rel: 3.396e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: abe3b332e73cf949dd56ba7fba9a6ba26fceec156fa4ac00a3b7dc09b7bae14b
solve_time_s: 10.5170
wall_time_s: 211.0900
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Uncertified (`certified: false`), bound by the rubric's "generator check never reached a verdict" row. This is not a solver defect: the spec declares no generator on purpose (see below), so no plan on this problem can be certified.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, reference_outcome `validated`; the spec's moment ODE agrees to 1e-10 / 3e-8)
- mean_rel_err:            X 4.76e-04 +/- 2.0 x 4.98e-04 (se, abs), V 1.67e-04 +/- 2.0 x 4.12e-05 (se, abs); tolerance 2e-02; family-wise multiplier 2.53 over 4 tests
- variance_rel_err:        X 3.98e-03 +/- 2.0 x 3.37e-04 (se, abs), V 2.09e-03 +/- 2.0 x 1.56e-06 (se, abs); tolerance 6e-02. Both well inside the gate, roughly 15x for X
- mc_se_rel:               3.40e-03 at 400000 paths   resolved: true (per-component CI widths 6.8e-03 for X and 4.6e-03 for V against a bar of 3.0e-02)
- functional_rel_error:    1.55e-02 against functional_rel_tol 8.0e-02  (bias 7.77e-05 + sampling 1.54e-02 -> limited by sampling, binding functional hinge). Hinge = 0.005531 against the 0.0054655 reference (+1.2%, inside the 8% gate with about 5x to spare)
- observed_order:          0.481 +/- 0.012 (expected 0.5, one-sided below the declared floor; median-based 0.465). The reading sits 0.02 under 0.5 but well inside the 0.4 band, so `orders_ok: true`. Component 0 (X) only; component 1 (V) abstained as `unresolved` because its ladder differences are at roundoff (2e-16 against a floor of 8.9e-14), meaning V is integrated exactly. That is a property of the estimator, not a defect, and it costs the plan nothing
- weak_order:              indeterminate, at the noise floor (all three test functions x, x^2, tanh read `at the noise floor, or not shrinking`; Richardson shifts for both mean and variance are within noise, `stable: true`)
- dynkin:                  unavailable. `detail.dynkin_ok.reason`: the generator cannot be built because `drift_expression` is guidance prose, not an evaluable expression in X. The spec's `generator_note` declares this deliberately (the pair (X, V) is not Markov because sigma(t) is a hidden per-path variable). Not a failure and not a pass; one seed, no replication possible on an `unavailable`
- terminal_law:            not declared (`terminal_law_ok: unavailable`); no KS test ran
- shape:                   X skewness 1.0525 +/- 0.0137, excess kurtosis 2.614 +/- 0.163 (heavy right tail, as expected of a lognormal variance mixture); V skewness 0.4367 +/- 0.0039, excess kurtosis 0.098 +/- 0.011
- constraints:             finite pass, shape pass, X_positive pass (neg_fraction 0), V_range pass (all 6.0 decades of headroom); martingale invariant bundle pass with max drift 3.91e-03 against a bar of 8.98e-03 (headroom 0.36 decades, the worst of the set), estimator_stability pass (1.97e-03 against 1e-02). No gate violation, no state-clip warning raised
- accuracy seed study:     16 seeds, median variance error 2.39e-03 (se 7.74e-04), p10 4.7e-04, p90 4.87e-03, worst single seed 1.04e-02. All far under the 6% gate. The graded-seed value (3.98e-03) is a typical draw, not a lucky one
- reported moments:        the solver's own `empirical_mean` / `empirical_variance` agree with the kernel's recomputation to 3.6e-14, so the `ddof=1` is right
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment passed, the MC is resolved and the constraints hold, but the generator check never reached a verdict. Per the 9 row, that is uncertified, not suspect

### Reading the numbers
- **Why 9 and not 10 is not the solver's.** `dynkin_ok` is `unavailable` on a structural ground the formulator documented, and the 10 row requires `dynkin_ok is True`. Every other row is clean. No change to `solver.py` can move it.
- **Formulator question (reported, not a defect against this plan).** The reference route is fine, since a validated closed form was available and was used. The Dynkin gap is genuine: the generator is only a function of (X, V) once sigma is conditioned on. An augmented state (X, V, sigma_1..sigma_4, with the quarter index folded into t) would be Markov with a time-dependent generator and could be declared. The formulator chose not to, and its reasons are written down, so I report this as a possible improvement to the spec, not an error.
- **Order reading.** 0.481 +/- 0.012 is the expected Euler-Maruyama strong order of 0.5 for multiplicative noise, to within the finite-step bias. The Brownian-bridge substeps (M = 16) consume the supplied `dW` exactly, so the ladder measures the scheme and the plan correctly declined `exact_sampling_components`. The graded step's dt bias is negligible: functional bias 7.8e-05 relative, mean bias 4.0e-05 and variance bias 4.4e-05 relative, each under 0.3% of its own tolerance. `moment_bias.actionable: false`.
- **Sampling is the whole hinge error.** The 1.54e-02 relative sampling term from a pathwise hinge average at 400k paths is 5x inside the 8% gate. It is the only reason the plan does not sit at the very top of its band (quality index 0.487, headroom 1.40 decades). The 2x refinement to 800000 paths read 1.90e-03 +/- 4.74e-03 for the variance error, which is consistent with the graded value within noise and so does not resolve a difference.
- **Two-count gate.** The solver's own self-test reports 0.005263 at 100000 paths against 0.005531 at 400000, so the values differ as `problem.md` requires. The kernel does not run this call itself (requirement R29/R30 are `ambiguous` in the ledger).

### Feedback for solver
- None required for correctness; nothing in `solver.py` limits the score. The 9 is the ceiling for this problem (Dynkin cannot be built from a non-Markov pair), and the plan reaches it with everything else passing.
- Optional, not scored: this plan keeps the hinge as a plain pathwise average, so the hinge's sampling error (1.54e-02 relative) is the largest single term. If the pool wants a lower-variance hinge, the conditional-on-V estimator `X_0 e^{mu T} N(d1) - K N(d2)` averaged over the simulated V paths removes the X-leg noise and still differs between the 400k and 100k calls, so it passes the two-count gate. That would change this plan's identity from the "baseline control" it is declared as, and the spec's note already assigns that technique to a sibling plan, so I would leave it.
- Optional, not scored: the solve takes 10.5 s CPU at M = 16 and memory peaks at 695 MB graded, 1354 MB on the ladder (33% of the budget). No action needed.

</review>
