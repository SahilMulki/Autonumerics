---
id: 1
plan_slug: exact-lognormal-conditional-cv
scheme: exact-transition
scheme_family: exact-transition
strategy: Exact lognormal step for X (consumes the supplied dW, so it carries no discretization error at any dt), V accumulated exactly from the four sampled volatilities, and the hinge estimated by conditional Monte Carlo on V (Black-Scholes given V), with a degree-6 polynomial-in-V control variate whose expectations are exact rationals.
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
  Inverse-CDF sampling: `theta = sqrt(1 - (1 - U)**0.2)`, `U ~ Uniform(0, 1)` (`theta^2 ~ Beta(1, 5)`).
- Exact theta moments: `E[theta^m] = 3840 / ((m+2)(m+4)(m+6)(m+8)(m+10))`
  (`E[theta] = 256/693`, `E[theta^2] = 1/6`, `E[theta^3] = 256/3003`, `E[theta^4] = 1/21`).
- One Brownian channel; noise is multiplicative on X only. V has no diffusion.
- State columns of `terminal_paths`: `(X, V)`.

Exact terminal moments (closed form, validated against the moment ODE in the spec):

| quantity | value at T = 1 |
|---|---|
| mean X(1) | 1.030454533953517 (`X_0 e^{mu T}`) |
| var X(1) | 0.09877792215835589 |
| mean V(1) | 0.08860750360750361 |
| var V(1) | 0.000681530445464428 |

Quantity of interest: `hinge = E[(X(1) - K)^+]`, `K = 1.8`. Reference (computed by the harness
independently of any simulation; listed in the spec's `verification.functional_references`):
`0.0054655075565672`. Gate: 8% relative.

Gates from `problem.md`: variance relative error < 6%, mean relative error < 2%, hinge within 8%.
Graded call: `solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)`, then again at `num_paths=100000`
(same dt, T, seed); the two hinge values must **differ** and agree within their sampling noise.

## Numerical Scheme

- **Method**: exact transition. Given sigma on a step, X is a GBM with constant volatility over that
  step, so
  `X_{n+1} = X_n * exp((mu - 0.5*s_n^2) h + s_n dW_n)` is the exact conditional law **driven by the
  supplied increment** `dW_n`. V is accumulated exactly: `V_{n+1} = V_n + s_n^2 h`.
- **dt**: the graded `dt` (0.01) is the outer grid only; `Nt = max(1, round(T/dt))`, `dt = T/Nt`.
  With supplied `dW` take `Nt = dW.shape[1]`, `dt = T/Nt`.
- **Internal substeps**: `M = 1` per graded step (see Implementation Notes — the step is exact, so
  substepping changes nothing beyond roundoff).
- **num_paths**: 400000 (graded); seed 42.
- **T**: 1.0
- **Milstein correction**: not applicable (exact step).
- **Expected strong order**: none claimed — the scheme has no discretization error. The CRN ladder
  differences on X sit at roundoff and V is identical across ladder levels, so the order study is
  expected to report `unresolved` / abstain, which costs nothing.
- **Expected weak order**: not applicable (exact in distribution at every dt).
- **Hinge estimator**: conditional Monte Carlo on V + polynomial control variate (below).
- **Reference for scoring**: analytic moments (closed form, validated against the moment ODE) for
  the four terminal moments; `functional_references.hinge = 0.0054655075565672` for the hinge.
  Generator evidence is structurally unavailable (`verification.generator` is null because (X, V) is
  not Markov: sigma(t) is a hidden per-path variable), so Dynkin will report unavailable and the
  expected ceiling is **9, uncertified**, for every correct plan. Four ungated martingale invariants
  (4 s.e.) are the generator-implied checks the evaluator does run; an exact step should put all four
  near z = 0.

## Implementation Notes

**Randomness and the CRN ladder.** Split the seed into independent streams, e.g.
`theta_rng, bm_rng = np.random.default_rng(seed).spawn(2)`. Draw the `(num_paths, 4)` thetas from
`theta_rng` **first and unconditionally**, so they do not depend on `dt` or on whether `dW` was
supplied. The verifier calls `solve_sde` at `dt`, `dt/2`, `dt/4` with supplied increments and compares
paths pathwise; if theta changed between those calls the order study would read ~0 and fail a correct
scheme. When `dW` is None, draw `dW = sqrt(dt) * bm_rng.standard_normal((num_paths, Nt))`. When `dW`
is supplied, use it exactly and draw no Brownian randomness of your own.

**`exact_sampling_components`: deliberately not declared.** The test is non-consumption. X is
stepped with the supplied increments (the spec says this in as many words: the log step "consumes
the supplied dW, so do NOT declare exact_sampling_components for it"). V consumes no increments,
but its only randomness is theta, which is held fixed across ladder levels, so its ladder
differences are exactly zero. The kernel excuses that automatically; it is not the decorrelation
the field exists to excuse. The hinge does not read X (see below), but the X column of
`terminal_paths` is still stepped with `dW`, so X must not be declared either.

**Quarter boundaries.** At `dt = 0.01` (and at the ladder steps 0.005 and 0.0025) the jumps at
t = 1/4, 1/2, 3/4 fall on grid nodes (25/50/100 steps per quarter), so each step sees one sigma: use
the quarter containing the step's left endpoint, `k = min(3, floor(4 * t_n / T + 1e-12))`. For a
general `dt` where a step straddles a boundary, use the exact integrated variance over the step:
`v_n = int_{t_n}^{t_{n+1}} sigma^2 ds`, then `V += v_n` and
`X *= exp(mu h - 0.5 v_n + sqrt(v_n / h) * dW_n)`. That keeps the step exact. Do not use the
left-endpoint sigma on a straddling step: that is an O(sqrt(dt)) pathwise error.

**Internal step: `M = 1`.** The step above is the exact conditional law given the increment, so its
terminal value depends only on the per-step sums of `dW`, and splitting a step into M bridge
substeps reproduces the same X to roundoff. Refining M changes nothing, so there is nothing to
refine. (The fixed-M rule exists to keep the order ladder alive for discretised schemes; here the
ladder is expected to abstain at roundoff either way.)

**Hinge: conditional Monte Carlo on V (rule 0b).** Given the four volatilities,
`log X(1) ~ N(log X_0 + mu T - V/2, V)` exactly, with `V = V(1) = (T/4) * sum_k s_k^2`. So

    C(V) = E[(X(1) - K)^+ | V] = X_0 e^{mu T} N(d1) - K N(d2),
    d1 = (log(X_0/K) + mu T + V/2) / sqrt(V),   d2 = d1 - sqrt(V).

Average `C(V_i)` over the simulated `V_i`. This removes the X-leg sampling noise **entirely**. It
does not reduce it: the crude payoff average has about 1.5% relative SE at 400k paths, and
conditional MC alone has about 0.12%. `N(z) = 0.5 * math.erfc(-z / sqrt(2))`, vectorised with
`np.frompyfunc(...)` or `np.vectorize` and then cast to float. numpy has no erf, and the erfc form
avoids cancellation in the tail (d1, d2 range from about -1.5 to -6 here). 400k evaluations take a
fraction of a second. Use the same `V` that is written to the V column; on aligned grids it equals
`(T/4) sum s_k^2` to roundoff.

**Control variate on the conditional estimator.** `C(V)` is a smooth function of V on
[0.01, 0.36], and every moment of V is an **exact rational** in the theta moments. So regress on
powers of V:

- Per-quarter variable `q = (T/4) (sigma_base + sigma_amp theta)^2`:
  `E[q^j] = (T/4)^j * sum_{i=0}^{2j} C(2j, i) sigma_base^(2j-i) sigma_amp^i E[theta^i]`.
- V is the sum of 4 i.i.d. copies of q, so build `E[V^p]` by four binomial convolutions of the
  moment sequence (`E[(A+B)^p] = sum_j C(p,j) E[A^j] E[B^(p-j)]`). Use `fractions.Fraction` from the
  standard library to keep it exact. Sanity check: `E[V] = 0.08860750360750361` and
  `Var V = 0.000681530445464428`, matching the spec's `mean_Y_value_at_T` / `variance_Y_value_at_T`.
- Conditioning: use the scaled variable `u = (V - E[V]) / 0.1`, with `E[u^p]` from `E[V^j]` by the
  binomial expansion. Controls are `Z_p = u^p - E[u^p]`, p = 1..P.
- Estimator: least-squares `beta` of `c = C(V)` on the column-centred `Z`, then
  `hinge = mean(c - Z @ beta)`, `functional_se = std(c - Z @ beta, ddof=P+1) / sqrt(n)`.
  In-sample beta carries an O(1/n) bias, and the measurements below did not resolve it.
- **Use P = 6.** Measured (plan-creator scratch run, numpy, with exact rational E[V^p]) at
  400k paths, seeds 42/7/123, and at 100k paths, same seeds:

  | estimator | relative SE (400k) | relative error vs 0.0054655075565672 (6 runs) |
  |---|---|---|
  | crude payoff average | 1.5e-2 | — |
  | conditional MC, C(V) only | 1.2e-3 | -5.7e-4 to -2.3e-3 |
  | + CV, P = 3 | 4e-6 | |z| <= 1.9 |
  | + CV, P = 6 | 9e-7 | +6.9e-7, +1.1e-6, +5.4e-7 (400k); +6.6e-7, +1.3e-7, -3.8e-7 (100k); |z| <= 1.2 |
  | + CV, P = 8 | 5e-8 | |z| up to 2.1 — slight miscalibration; do not go past 6 without re-checking |

  So P = 6 is about 1300x below conditional MC alone in SE and about 17000x below the crude
  average, with a calibrated error bar. Before settling on P, check that the P = 5, 6, 7 estimates
  agree within their SEs at two seeds.
- Optional extra rung, only if the solver measures a gain: integrate out theta_4 per path by
  32-node Gauss-Legendre against its density, i.e. `E[C(V) | theta_1..3]`, which is still a sample
  average over theta_1..3. Then apply the same CV in `V3 = (T/4) sum_{k<=3} s_k^2`, whose moments
  are the 3-fold convolution. Scratch measurement: about 2.6x lower SE than the P = 6 CV, for 32x
  the C(V) evaluations (about 13M, a few seconds).

**Two-count gate (problem.md).** The harness calls again at `num_paths = 100000` and requires the
hinge (and each moment) to **differ** between the calls and agree within sampling noise. Both
estimators above are sample averages over the simulated theta draws, so they change with the sample.
At P = 6 the two counts differ by about 1e-6 relative (about 5e-9 absolute), which is distinct in
float64 and well inside the implied noise. **Never** replace the estimate with a deterministic
quadrature over the theta law, or with a control variate whose expectation is the hinge itself
(for example a first-order ANOVA control computed by 3-D quadrature). The first is a constant
and fails. The second is a quadrature answer with jitter: "a number without a simulation behind
it". The control variates here have expectations that are moments of V, and none of them is the
hinge.

**Constraints.** All X > 0 (the exponential step guarantees it). V(1) lies in [0.01, 0.36] on every
path automatically. Everything must be finite. Output columns are exactly `(X, V)`.

**Output.** `terminal_paths` `(num_paths, 2)`; `empirical_mean` and `empirical_variance`
(`ddof=1`) as per-column lists; `functionals = {"hinge": float}`; also report
`functional_se = {"hinge": float}` (the regression residual SE above) so the variance reduction is
visible to the kernel. Implement the `observables` hook (trapezoid accumulation of `phi(state)` on
the outer grid, where `state` is the `(num_paths, 2)` array) and return `path_integrals` when it is
given. Use numpy and the standard library only, and do no work at import time.

**Expected scoring.** The terminal moments are sampling-limited (var X relative SE about 3e-3 at
400k, mean X about 5e-4, all far inside 6% / 2%). The hinge is about 1e-6 relative, about four
decades inside its 8% gate. With Dynkin structurally unavailable, expect 9, uncertified.

## Results

`solver.py` run (`uv run python .../solver.py`, numpy + stdlib only), seed 42, dt = 0.01, T = 1:

| num_paths | mean (X, V) | variance (X, V) | hinge | functional_se | hinge rel. error vs 0.0054655075565672 |
|---|---|---|---|---|---|
| 400000 | 1.0299652, 0.08859267 | 0.0991764, 6.80107e-4 | 5.4655085295e-03 | 5.46e-09 | +1.8e-07 (z = +0.18) |
| 100000 | 1.0279906, 0.08854036 | 0.0974699, 6.77038e-4 | 5.4654949171e-03 | 8.45e-09 | -2.3e-06 (z = -1.50) |

Exact moments: mean X 1.0304545, mean V 0.0886075, var X 0.0987779, var V 6.81530e-4. At 400k paths
the relative errors are mean X 4.8e-4, mean V 6.2e-4, var X 4.0e-3, var V 2.0e-3, all far inside the
2% / 6% gates. The hinge is about 7 decades inside its 8% gate; the crude payoff average at the same
paths (5.537e-03) is 1.3% off. The hinge differs between the 400k and 100k calls (about 1.4e-5 relative)
and each is a sample average over simulated V, so the two-count gate is satisfied.

Hook checks: the supplied-`dW` path takes `dt = T / dW.shape[1]`; the `observables` hook returns
`(num_paths,)` path integrals; CRN consistency (same `theta`, one Brownian path at dt and dt/4) gives
max |dX| = 1.9e-14 and |dV| = 1.6e-15, i.e. roundoff, as expected for an exact step.
Control-variate degree check at seed 7, 400k paths: P = 5 / 6 / 7 give 5.4655058e-03 / 5.4655061e-03 /
5.4655080e-03 (se 1.2e-8 / 4.6e-9 / 1.2e-9). P = 6 is kept; P = 7 already sits 3.6 se from the reference,
the miscalibration the plan warned about. Run time 1.2 s at 400k paths.

## Evaluation


<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 4.034e-03
error_is_estimate: false
observed_order_se: 0.0113
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
design_order: 0.5000
scheme_family: exact-transition
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 3.754e-03
invariant_worst_headroom: 0.3788
reference_outcome: validated
mean_rel_err: 4.749e-04
variance_rel_err: 4.034e-03
functional_name: hinge
functional_rel_tol: 0.0800
functional_rel_error: 9.986e-07
functional_bias_rel: 0.0000
functional_se_rel: 9.986e-07
functional_limited_by: sampling
accuracy_seeds: 16
accuracy_seed_median_rel_error: 2.352e-03
accuracy_seed_median_se_rel: 7.740e-04
accuracy_refined_num_paths: 1200000
accuracy_refined_rel_error: 3.078e-03
accuracy_refined_se_rel: 3.861e-03
order_check: unresolved
mc_se_rel: 3.398e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 1abc8fe38db34c63b694b56784e5b7dfc67761fbedb8eadb44253abbb3c0084c
solve_time_s: 1.4110
wall_time_s: 41.8500
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Headline flag: the kernel set `summary.undeclared_exact_sampling` (verbatim text under "Reading the kernel's flags" below). I checked `solver.py` and the row does not apply: X is stepped with the supplied `dW`, so the declaration is not to be added. The score is unaffected either way.

Certified: false. Bound by the rubric's Dynkin row: every measurable check passed, and the generator check is `unavailable`, so the plan sits at 9, uncertified, not suspect. `agent_cap`: none. `SOLUTION.md` describes an exact log step driven by the supplied `dW`, conditional MC on V and a degree-6 polynomial control variate, and `solver.py` implements exactly that, so no cap applies.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's moment ODE; `surrogate_ok` unavailable because it is not needed on Path A)
- mean_rel_err:            4.7e-04 +/- 2.0 x 4.8e-04 (both components, worst shown; mean X 1.029965 against 1.030455), tolerance 2%
- variance_rel_err:        4.0e-03 +/- 2.0 x 3.4e-03 (var X 0.099176 against 0.098778), tolerance 6%. Var V reads -2.1e-03 +/- 2.0 x 2.3e-03 (6.8011e-04 against 6.8153e-04)
- mc_se_rel:               3.4e-03   resolved: true
- accuracy seed study:     16 seeds, median graded error 2.35e-03 +/- 7.7e-04 (p10 4.9e-04, p90 5.0e-03). Refined at 3x paths (1.2M): 3.08e-03 +/- 3.86e-03, so the refinement does not separate from the graded run. The moment error is sampling noise, not bias.
- functional_rel_error:    9.99e-07 against functional_rel_tol 0.08  (bias 0.0 + sampling 9.99e-07 -> limited by sampling, binding functional hinge). The error is the solver's own reported SE. The bias term is 0.0 because the ladder reads the hinge at roundoff: the step is exact, so it is a measured zero, not an abstention. Kernel value 5.465508530e-03 against the spec's `functional_references.hinge` 5.4655075566e-03 is +1.8e-07 relative, which is 0.18 of the plan's reported SE of 5.5e-09 (my own arithmetic; the kernel does not compare to `functional_references`). The hinge is about 7 decades inside its 8% gate. The 100k-path call (not run by the kernel) is reported in the plan's own Results as differing from the 400k value, so the two-count gate is satisfied.
- observed_order:          not measured: `orders_ok: "unresolved"`, `order_check: unresolved` (expected 0.5, `order_band` one-sided). The abstention reason is `detail.orders_ok.abstained`: both pathwise differences sit at the roundoff scale of the terminal values (1.03e-15 and 2.31e-15, against a floor of 1.03e-12), so the scheme integrates this problem exactly and the ratio would measure arithmetic. This is a property of the estimator on an exact step and not a solver defect. It costs the plan nothing.
- weak_order:              indeterminate: at the noise floor (w0 = w1 = 0.0 on x, x2 and tanh)
- dynkin:                  `unavailable`, not run. The generator cannot be built because `drift_expression` is prose (SyntaxError on evaluation). That is by design, since `verification.generator` is null: sigma(t) is a hidden per-path variable, so (X, V) is not Markov. This is a property of the problem. It is not this solver's defect, and a 10 needs a Dynkin verdict. A Dynkin *pass* would have lifted this to 10.
- terminal_law:            not declared (`terminal_law_ok` unavailable)
- shape:                   skewness 1.053 +/- 0.014, excess kurtosis 2.62 +/- 0.16 (X component; reported for context only)
- constraints:             finite pass (0.0), shape pass (0.0), X_positive pass (neg_fraction 0), V_range pass (0.0), all four gates clean. Non-gate invariants: martingale drift 3.75e-03 against a bar of 8.98e-03 (headroom 0.38 decades), estimator_stability 1.97e-03 against 1.0e-02 (headroom 0.71 decades). All pass, and the worst headroom is a sampling excursion, not a defect.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Everything measurable passed, and the generator check could not reach a verdict. Exact terminal moments cannot, on their own, show the paths came from this SDE. Uncertified, not suspect.

### Reading the kernel's flags
- `summary.undeclared_exact_sampling` is present. Verbatim: "the plan declares scheme_family 'exact-transition', whose step generates its own randomness rather than consuming the supplied Brownian increments, and the strong order reads non-finite -- the reading the CRN ladder gives in exactly that case. The test for `exact_sampling_components` is **non-consumption, not exactness**: if this component draws its own normals or uniforms each step, declare its index in SOLUTION.md's frontmatter as `exact_sampling_components: <i>, <j>` and the order study will abstain on it instead of failing it. ... If instead this component *was* stepped with the supplied increments, the near-zero order is a real defect and declaring it would hide it: fix the solver."
  I checked the solver, and **this flag does not apply here. Do not add the declaration.** `solve_sde` steps X with `np.exp(MU*dt - 0.5*v_n + sig_eff*dW[:, n])`, so it consumes the supplied increments and takes `Nt = dW.shape[1]`. Theta is drawn first, from its own stream, independent of `dt` and `dW`. The plan's own CRN check gives max |dX| = 1.9e-14 between dt = 0.01 and dt = 0.0025 on one Brownian path, which is roundoff. The ladder read "non-finite" because both differences are roundoff, which is the exactness abstention above and not the decorrelation the declaration exists to excuse. Declaring a component you actually stepped with the supplied increments buys nothing and forfeits the check. The plan's frontmatter reasoning (non-consumption, not exactness, so do not declare) is correct. The score is unaffected either way: `orders_ok: unresolved` is not scored on. This looks like the kernel's heuristic firing on an exact step that does consume `dW`. I am flagging it for the conductor and not asking the solver to act.
- `functional_limited_by: sampling` with `functional_bias_rel` 0.0 is a measured zero (ladder at roundoff), not the abstention case. No path or dt change is useful: the hinge is 7 decades inside its gate.
- `dynkin_replicated: false`: the outcome was `unavailable`, not a verdict, which more seeds cannot change.
- Formulator: no defect found. `analytic_moments` was validated, a surrogate was not needed, and the spec states the non-Markov reason for the missing generator in `generator_note`. The 9 ceiling is structural for every correct plan on this problem.

### Feedback for solver
- No change is needed for the score. The 9 is the structural ceiling, since Dynkin is unavailable on this non-Markov problem. Nothing in `solver.py` can raise it to 10.
- Do **not** add `exact_sampling_components` to the frontmatter in response to `undeclared_exact_sampling`. X consumes `dW` (verified: CRN difference 1.9e-14), so the near-zero order is the exactness abstention and the declaration would only forfeit the check.
- Optional, no score effect: the in-sample control-variate beta carries an O(1/n) bias, and your own P = 7 run sat 3.6 reported SE from the reference. The 8% hinge gate leaves about 7 decades of room, so P = 6 is safe. Keep it, and do not raise P.
- The moment errors (var X 4.0e-03 +/- 6.8e-03 at 2 SE) are sampling noise at 400k paths against a 6% gate. No action.

</review>
