---
id: 3
plan_slug: lamperti-backward-euler
scheme: lamperti-drift-implicit-trapezoidal
scheme_family: implicit
strategy: Lamperti-transform to Y = 2/(sigma*sqrt(X)) (additive noise, dY = b(Y) dt - dW) and step Y with the drift-implicit trapezoidal rule (theta = 1/2), weak order 2 on additive noise and positivity-preserving; refined from theta = 1 backward Euler after its variance bias measured 4.3x the tolerance.
---

## SDE Reference

Scalar Ito SDE on X > 0 (Ait-Sahalia short-rate model):

    dX = ( a_m1/X - a_0 + a_1*X - a_2*X**2 ) dt + sigma*X**1.5 dW,   X(0) = 1

| parameter | value |
|---|---|
| X_0 | 1.0 |
| a_m1 | 2.0 |
| a_0 | 3.0 |
| a_1 | 4.0 |
| a_2 | 7.0 |
| sigma | sqrt(2) = 1.4142135623730951 |
| T | 0.1 (T0 = 0) |

- drift `f(X) = a_m1/X - a_0 + a_1*X - a_2*X**2`
- diffusion `g(X) = sigma*X**1.5`, `g'(X) = 1.5*sigma*sqrt(X)`
- noise: multiplicative, scalar; `stiff: true`; `milstein_eligible: true`
- graded quantities: `E[X(T)]` (rel. err < 1%) and `Var[X(T)]` (ddof=1, rel. err < 2%), plus the hard
  gate that every returned terminal state is finite and strictly positive.

## Numerical Scheme

- **Method**: Lamperti transform + drift-implicit trapezoidal (theta = 1/2) in the transformed coordinate (was theta = 1 backward Euler)
- **dt**: 0.02 (the contract step; `Nt = max(1, round(T/dt)) = 5`, `dt = T/Nt`)
- **num_paths**: 200000 at the graded call; the kernel's resolution study uses 700000 — take it from the argument
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 0.1
- **Milstein correction**: not applicable — additive noise in Y
- **Expected strong order**: 1.0 (additive noise; X = 4/(sigma^2 Y^2) smooth on Y > 0)
- **Expected weak order**: 2.0 (was 1.0 with backward Euler)
- **Reference for scoring**: Kolmogorov surrogate (`verification.kolmogorov`: Crank-Nicolson backward solve on
  [0.05, 10], payoffs x and x**2, reference E[X(T)] ~ 0.74887, Var[X(T)] ~ 0.049364), plus the Dynkin
  generator check on X, X**2, exp(-X). Provenance `surrogate`.

### The transform

    Y = 2 / (sigma * sqrt(X)),        X = 4 / (sigma**2 * Y**2),        Y_0 = 2/(sigma*sqrt(X_0)) = sqrt(2)

    dY = b(Y) dt - dW

    b(Y) = -c5*Y**5 + c3*Y**3 - c1*Y + cm1/Y
    c5  = a_m1 * sigma**4 / 32          (= 0.25)
    c3  = a_0  * sigma**2 / 8           (= 0.75)
    c1  = a_1 / 2                       (= 2.0)
    cm1 = 2*a_2/sigma**2 + 3/2          (= 8.5)

    b'(Y) = -5*c5*Y**4 + 3*c3*Y**2 - c1 - cm1/Y**2      (< 0 on (0, inf) at these parameters)

Compute the coefficients from the parameters. X -> 0 is Y -> +inf; X -> inf is Y -> 0+.

### The step

    Y_{n+1} = the root Y > 0 of   G(Y) = Y - (dt/2)*b(Y) - (Y_n + (dt/2)*b(Y_n) - dW_n) = 0

`G` is strictly increasing (G' = 1 - (dt/2)*b' >= 1) from -inf at 0+ to +inf, so the positive root is unique for
every real right-hand side — positivity of X is unconditional. Then `X_{n+1} = 4/(sigma**2*Y_{n+1}**2)`.

Root solve per path, vectorised: safeguarded Newton with bisection fallback, started at `max(R, Y_n, small)` (R the right-hand side); relative tolerance ~1e-13, fixed cap (~60), raise on non-convergence. Never clip.

## Implementation Notes

- **Required discretised scheme.** Steps at the supplied dt and consumes exactly `dW[:, n]` (entering with a
  minus sign in Y). Do **not** declare `exact_sampling_components` (spec R19; no exact terminal law exists).
- **Refine cycle (what changed).** The evaluator measured a dt bias of 4.30x the variance tolerance (mean 0.94x),
  pure bias (`resolved: true`, Richardson limit 0.049459 vs reference 0.049364). The sub-step carrying it is the
  **drift treatment** in the Y coordinate: backward Euler (theta = 1) is weak order 1, and since the noise in Y is
  additive there is no diffusion/Milstein sub-step to improve, so the floor of the *drift* rule is the whole
  bias. It is raised to the trapezoidal rule (theta = 1/2): explicit half `+ (dt/2) b(Y_n)` on the right-hand
  side, implicit half in the root solve with h = dt/2. Weak order 2; same unconditional positivity (G strictly
  increasing from -inf at 0+). `scheme_family` was `implicit` and stays `implicit` (the step is still a
  drift-implicit root solve, so the vocabulary entry is unchanged); only `scheme`/`strategy` were rewritten. No
  `exact_sampling_components`. Note this scheme is now the same as sibling plan 1 (`lamperti-trapezoidal`); the
  control role of this plan no longer exists.
- **Why this plan is in the pool.** It is the established positivity-preserving scheme for this model (backward
  Euler on the Lamperti-transformed equation; strong convergence proved by Szpruch, Mao, Higham and Pan), and it
  isolates the effect of the drift treatment: same transform as a theta = 1/2 rule, weak order 1 instead of 2.
- **Expected accuracy at the contract step** — plan-creator's scratch probe (1M paths, seed 1, against the
  Kolmogorov reference):

  | Nt | mean err | var err |
  |---|---|---|
  | 5 (contract) | +0.98% | -9.04% |
  | 10 | +0.52% | -4.93% |
  | 20 | +0.24% | -2.73% |

  First-order bias in both moments; at Nt = 5 the variance is ~4.5x outside the 2% gate and the mean is at the
  edge of the 1% gate. **This plan is expected to miss the variance gate at the contract dt**; it is the control.
  Do not change dt (the contract fixes it) and do not add ad hoc corrections; report the result as measured.
- **Hooks.** Accept `dW` (shape `(num_paths, Nt)`, scaled by sqrt(dt); take Nt from its shape, draw no
  randomness) and `observables` (trapezoid path integral of phi evaluated on X).
- **Return** X as `terminal_paths`, `empirical_mean`, `empirical_variance` (ddof=1). Assert finiteness and
  strict positivity before returning as a defect detector, never as a clamp.
- No variance reduction: moments are graded, not a payoff, and the binding error is dt bias.

## Results

Run: `solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)` (Nt = 5), Lamperti coordinate Y, drift-implicit
trapezoidal (theta = 1/2) step, safeguarded Newton/bisection root solve (bracketed, rtol 1e-13, raises on
non-convergence, no clipping).

| quantity | empirical | Kolmogorov reference | rel. err | gate | previous (theta = 1) |
|---|---|---|---|---|---|
| mean E[X(T)] | 0.748673 | 0.74887 | -0.03% | < 1% | +0.95% |
| variance Var[X(T)] (ddof=1) | 0.049573 | 0.049364 | +0.42% | < 2% | -8.5% |

Terminal states all finite and strictly positive (min 0.3212, max 4.405). The `dW` hook (Nt from
`dW.shape[1]`, no own randomness) and the `observables` hook both run. Not yet re-evaluated by the kernel.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: surrogate
estimated_rel_error: 5.379e-03
error_is_estimate: true
observed_order: 0.9879
observed_order_se: 0.0118
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0183
strong_rel_err_se: 1.198e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: implicit
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 8.693e-04
invariant_worst_headroom: 1.0608
mean_rel_err: 2.268e-04
variance_rel_err: 5.379e-03
moment_bias_binding: mean
moment_bias_frac_tol: 0.0381
moment_bias_actionable: false
order_check: true
mc_se_rel: 3.509e-03
resolved: true
dynkin_z: 1.0411
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: f783e9807e3f2eb2fde50893b1d77cf94c59bee4f39fba65bb066efb3c73b777
solve_time_s: 6.1060
wall_time_s: 59.0100
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**   (`certified: true`)

This review replaces an earlier one written against the theta = 1 backward-Euler solver, which scored 9 uncertified (variance 4.17x over its gate). The solver was since refined to the theta = 1/2 trapezoidal rule (solver sha256 `f783e980...`), and every number below is from that solver. Nothing in the old review carries over.

### Numerical Accuracy
- provenance:              surrogate  (reference route: kolmogorov; `moment_ode` attempted and does not close, `stationary_density` deliberately undeclared because T = 0.1 is transient). Tier A', trust guard passed.
- reference:               mean 0.7488676, variance 0.0493645 on [0.05, 10]. Truncation shift 1.3e-6 (mean) and 1.5e-6 (variance) against the geometric widening to [0.0133, 37.6], far inside the guard
- mean_rel_err:            0.0227% +/- 2.278 x 2.663e-4 absolute (~0.081% relative) against a 1% gate. PASS with ~44x margin
- variance_rel_err:        0.538% +/- 2.278 x 1.742e-4 absolute (~0.80% relative) against a 2% gate. PASS; the upper end of the interval (1.34%) is still inside the gate
- mc_se_rel:               3.509e-03   resolved: true (relative CI width 0.706% against the 1.0% bar, 700 000 paths)
- functional_rel_error:    not applicable. The spec declares no gated functional (`functionals_ok: unavailable`), so the moments are the accuracy claim
- bias split (moment space): `moment_bias_binding: mean`, bias 0.038% = 3.8% of the mean tolerance (graded 0.748667, extrapolated 0.748953, 2.2 s.e.). Variance bias 0.125% = 6.3% of its tolerance and within noise (0.49 s.e., `real: false`). `moment_bias_actionable: false`: neither moment carries a bias worth a refine instruction. The previous theta = 1 scheme carried 4.30x the variance tolerance, so the trapezoidal step removed essentially all of it
- observed_order:          strong 0.988 +/- 0.012 (median 1.007; spec floor 0.5, one-sided band; plan frontmatter says 1.0 for additive noise, and the measurement agrees). `strong_order_above_band: true`, flagged and not scored on
- weak_order:              indeterminate, at the noise floor. `x` and `x**2` differences are not shrinking beyond their noise and were not used; the only usable function, `tanh`, reads 0.24 (out of band), which is the noise floor of a second-order scheme being compared against a declared order 1. `weak_order_out_of_band` is reported, never scored on
- strong_rel_err:          1.83% +/- 0.012% (reverse-triangle bound 2.46%); the spec declares no `strong_rel_err_max`, so it is not gated
- dynkin:                  ok. z = -1.00 / -1.04 / +0.68 on X, X**2, exp(-X) against the family-wise bar 2.43. Single seed, `dynkin_replicated: false`: the plan was not marginal (|z - bar| = 1.39, outside the 0.7 margin), so one seed settled it. Extrapolation orders 0.94 (measured) / 1 (assumed, the X**2 finer difference was inside its own noise) / 1.69 (measured). This establishes that the paths satisfy the generator built from the spec's own drift and diffusion. It does not catch a drift mis-transcribed from `problem.md`
- terminal_law:            not declared
- shape:                   skewness 1.774 +/- 0.017, excess kurtosis 6.62 +/- 0.23 (matches the spec's stated ~1.75 / ~6.5 for the reference law; not scored on)
- constraints:             positivity PASS (gate; 0 negative terminal states, headroom 6 decades), finite PASS (gate), estimator_stability PASS (non-gate; drift 8.7e-4 against 1e-2, headroom 1.06 decades)
- reported_moments_agree:  true (relative difference 0, so `ddof=1` is correct and the solver's own arithmetic is clean)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. "a surrogate reference passed its trust guard and the moments match it". The certification ceiling was 10 (Tier A') and did not bind. Quality index 0.687, headroom 0.45 decades (the Monte Carlo ceiling at 700 000 paths, not a solver limit)

### Skip vocabulary
Nothing here is `not_run`, `unresolved` or `not_reported`. `functionals_ok`, `cross_check_ok`, `cross_plan_agreement` and `terminal_law_ok` are `unavailable` because the spec declares none of them (no gated functional, no cross-check statement, no terminal law) and no sibling metrics were available to compare against. The accuracy seed study did not run (`accuracy_seeds` is 0). None of these counts for or against the plan.

### What was checked in the source
`solver.py` implements what `SOLUTION.md`'s frontmatter and Numerical Scheme section claim: the Lamperti map Y = 2/(sigma sqrt X), an explicit half `Y + (dt/2) b(Y) - dW`, and an implicit half solved by a bracketed Newton/bisection root with h = dt/2. It consumes `dW[:, n]` exactly and takes `Nt = dW.shape[1]`, drawing no randomness when `dW` is supplied (the measured strong order of 0.988 confirms it). It has no `exact_sampling_components` declaration, which is correct because it is a discretisation (spec R19). There is no state clip: the two terminal assertions are detectors and raise rather than modify. No `state_clip` warning, no ledger warning, and no reason for an `agent_cap`. Scheme and source agree.

### Feedback for solver
- None on the numerics. The plan is certified at 10 with no gate close to its bar: mean 44x inside, variance 3.7x inside, Dynkin z 1.04 against 2.43, strong order 0.99 against a floor of 0.5.
- Documentation only, not scored: the Implementation Notes of `SOLUTION.md` still carry the theta = 1 era text. The "Expected accuracy at the contract step" table (+0.98% / -9.04%) and the sentence "This plan is expected to miss the variance gate ... it is the control" describe the scheme this plan no longer runs, and the Results section says "Not yet re-evaluated by the kernel". Tidy these so the file does not contradict its own frontmatter and the measured result above.

### For the conductor (not for the solver)
- **This plan is no longer a distinct scheme in the pool.** The refine cycle made it the same scheme as sibling plan 1 (`lamperti-trapezoidal`), as its own Implementation Notes record. Its CRN ladder will measure the same strong order as plan 1's, so under `verifylib/pool.py` the pool is effectively one scheme fewer than its plan count. Cross-plan agreement with plan 1 corroborates nothing independent here: same transform, same step, and the shared seed means shared noise.
- The previous review's note about `rubric_sde` scoring 9 for a plan that misses the moment gates does not apply to this run: `moments_ok` and `variance_ok` are both true and the surrogate row certified it. That upstream rubric observation (the "no surrogate" row not testing `moments_ok`) was made against the earlier theta = 1 run and is not re-tested by this one.
- No formulator defect. A surrogate was declared (`verification.kolmogorov`), was obtained, and passed its trust guard. The undeclared routes were handled correctly: the moment hierarchy does not close and the stationary law is not the terminal law at T = 0.1.

</review>
