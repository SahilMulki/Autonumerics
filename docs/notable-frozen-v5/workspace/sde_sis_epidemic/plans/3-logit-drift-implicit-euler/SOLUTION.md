---
id: 3
plan_slug: logit-drift-implicit-euler
scheme: drift-implicit-euler-logit
scheme_family: implicit
strategy: In the logit coordinate Y = log(I/(N-I)) (additive noise sigma*N dW), take one drift-implicit (backward) Euler step of the full drift per dt, solved by safeguarded Newton on a strictly monotone scalar equation, with no operator splitting.
---

## SDE Reference

Ito SDE (state I, written X in the spec):

    dI = I [ (beta N - mu - gamma) - beta I ] dt + sigma I (N - I) dW,     I(0) = 90,   t in [0, 0.5]

| parameter | value |
|---|---|
| X_0 = I(0) | 90.0 |
| N | 100.0 |
| beta | 0.5 |
| mu | 20.0 |
| gamma | 25.0 |
| sigma | 0.03 |
| T | 0.5 |

Derived: `a = beta*N - mu - gamma = 5`, endemic level `a/beta = 10`, `mu + gamma = 45`.

- drift `f(I) = I*(a - beta*I)`
- diffusion `g(I) = sigma*I*(N - I)`, `g'(I) = sigma*(N - 2I)`
- the exact process stays in the open interval (0, N); the harness gates every terminal state finite and in [0, N].

## Numerical Scheme

- **Method**: drift-implicit Euler (theta = 1) in the logit coordinate. By Ito, `Y = log(I/(N-I))` satisfies
  `dY = F(Y) dt + sigma N dW`, with
  `F(Y) = (a - beta I)(1 + e^Y) + 0.5 sigma^2 N^2 tanh(Y/2)`,  `I = N/(1 + e^{-Y})`
  (using `N/(N-I) = 1 + e^Y`). Per step of length h = dt, solve for Y1:
  `G(Y1) = Y1 - Y0 - h F(Y1) - sigma N dW_n = 0`.
- **Jacobian**: `F'(Y) = -(mu + gamma) e^Y + 0.25 sigma^2 N^2 sech^2(Y/2)`, so
  `G'(Y) = 1 + h (mu+gamma) e^Y - h * 2.25 sech^2(Y/2) >= 1 - 0.045 > 0`: G is strictly increasing,
  the root is unique for every dW, and Newton is well-posed.
- **dt**: 0.02 (contract step; `Nt = max(1, round(T/dt))`, `dt = T/Nt` -> 25 steps)
- **num_paths**: 100000 for development (spec `evaluation_thresholds.num_paths`); the graded call is `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)`
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 0.5
- **Milstein correction**: not applicable — noise is additive in Y.
- **Expected strong order**: 1.0 (additive noise in Y; drift-implicit Euler is strong order 1 there)
- **Expected weak order**: 1.0
- **Reference for scoring**: Kolmogorov solve (`verification.kolmogorov`), E[I(0.5)] = 6.60172, Var[I(0.5)] = 39.7989. Dynkin check on `X`, `X**2`, `tanh(X/10)` also available.

## Implementation Notes

- **Hooks (required by the evaluator)**: accept `dW=None` (pre-scaled increments, shape `(num_paths, Nt)`; when given take `Nt = dW.shape[1]`, `dt = T/Nt`, and draw no randomness of your own) and `observables=None` (trapezoidal path integral of each `phi(I)` over each step, evaluated in I). Every step consumes `dW[:, n]` once. Do not declare `exact_sampling_components`.
- **Newton, vectorised and safeguarded**: start from `Y1 = Y0 + sigma N dW_n` (the drift is what is stiff; the explicit drift guess overshoots by ~8 in Y on step 1, where `h F(Y0) = -7.9`). Iterate `Y1 <- Y1 - G/G'` on all paths at once, to `|G| < 1e-12` (absolute) or 50 iterations; because G is monotone, maintain a bracket `[lo, hi]` per path (update from the sign of G) and fall back to bisection where a Newton step leaves it. Report the maximum iteration count and the max residual in Results.
- **Overflow**: evaluate `e^Y` only where needed; Y starts at log 9 = 2.2 and the drift pushes it down, but guard the Newton iterate with the bracket so no trial Y exceeds ~700. Compute `I = N/(1+exp(-Y))`, `N - I = N/(1+exp(Y))`; never subtract.
- **Domain**: Y finite implies I in (0, N); no clipping. Check finite and in-range at the end.
- **Stiffness**: in Y the logistic Jacobian is `-(mu+gamma) I/(N-I)` = -405 at I = 90 (|J| dt = 8.1). Backward Euler is L-stable, so it damps the transient rather than oscillating. Note that the trapezoidal/midpoint variant is **not** a safe substitute: on step 1 it lands at Y ~ -1.8 against an exact deterministic value near 0.04, an error that persists to T at roughly the 8% level in the mean.
- **Known risk — rank last**: backward Euler's first-order drift bias is the dominant error. Two prior runs of this design on this problem measured mean errors of +0.7% and -4.1% at dt = 0.02 (variance within 2% both times), so the mean can sit close to the 5% gate depending on implementation detail (e.g. whether the Ito correction is treated implicitly). Treat the Ito-correction term implicitly as written above, and in Results report the mean at dt = 0.02, 0.01 and 0.005 on a fixed seed so the bias trend is visible. This plan's value is as an independent, different-family cross-check (no splitting, no exact flow) on the other plans' moments.
- Vectorise over paths; loop only over the 25 steps. Return `terminal_paths` (shape `(num_paths,)`), `empirical_mean`, `empirical_variance` (ddof=1), plus `num_paths`, `dt`, `T`, and `path_integrals` when observables are passed. No work at import time.

## Results

Graded call `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)`:

- Empirical mean: 7.035091 (reference 6.60172, relative error +6.57%, outside the 5% gate)
- Empirical variance: 39.864185 (reference 39.7989, relative error +0.16%)
- All terminal states finite and inside [0, N]. Newton: max 8 iterations, max residual |G| = 1.0e-12 (no bisection fallback needed to converge).

Bias trend on fixed seed 42, 200000 paths:

| dt | mean | mean rel err | variance | var rel err |
|---|---|---|---|---|
| 0.02 | 7.03509 | +6.57% | 39.8642 | +0.16% |
| 0.01 | 6.81343 | +3.21% | 39.7351 | -0.16% |
| 0.005 | 6.70536 | +1.57% | 39.9307 | +0.33% |

The mean bias halves with dt (first-order, as the plan predicted); at the contract dt = 0.02 it exceeds the 5% mean gate. Variance passes at every dt. Both hooks (`dW`, `observables`) verified. No scheme change made: the plan fixes drift-implicit Euler with the Ito term treated implicitly.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 7
certified: false
provenance: surrogate
estimated_rel_error: 0.0650
error_is_estimate: true
observed_order: 0.9433
observed_order_se: 9.978e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0745
strong_rel_err_se: 4.759e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: implicit
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 2.576e-03
invariant_worst_headroom: 0.5891
mean_rel_err: 0.0650
variance_rel_err: 1.057e-03
moment_bias_binding: mean
moment_bias_frac_tol: 1.2607
moment_bias_actionable: true
order_check: true
mc_se_rel: 6.697e-03
resolved: true
dynkin_z: 12.7676
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 04d0e1c943a8192080867f663971f02f29f96cc66262b9ff8e83cb6f08c3eb94
solve_time_s: 0.6060
wall_time_s: 17.9500
cost_source: cpu
</metrics>

<review score=7>

**Score: 7/10**

### Numerical Accuracy
- provenance:              surrogate  (Kolmogorov solve, bounds [-5, 105], 1.5x widening shift 3.0e-07 / 1.6e-07, truncation guard passed; moment ODE attempted and does not close; stationary density not declared)
- mean_rel_err:            6.50e-02 +/- 2.0 x 1.996e-02 absolute se (mean 7.0311 vs reference 6.6017; tolerance 5.0e-02) -> FAIL, resolved
- variance_rel_err:        1.06e-03 +/- 2.0 x 0.2668 absolute se (variance 39.841 vs reference 39.799; tolerance 1.0e-01) -> pass
- mc_se_rel:               6.70e-03   resolved: true (CI width 1.34e-02 vs bar 5.0e-02). This is a real bias, not an MC-inconclusive result.
- functional_rel_error:    none declared (the spec has no gated functional)
- bias split:              graded-step mean bias 6.30e-02 relative = 1.26 x the 5% tolerance (extrapolated limit 6.624, 130.6 standard errors from the graded value). Variance bias 1.27e-03 (0.013 x tolerance, within noise). Binding moment: mean, actionable.
- observed_order:          0.943 +/- 0.010 (expected strong floor 0.5, one-sided; strong order above band flagged, not failed). Median-based 0.970.
- weak_order:              0.890 (x 0.923, x^2 0.890, tanh 0.832), in band, not scored on
- dynkin:                  unresolved (score capped at 7 by the rubric row; not a Dynkin failure). Single seed, not replicated, because "unresolved" is not a verdict and more seeds cannot change it.
- terminal_law:            not declared
- shape:                   skewness 1.492 +/- 0.011, excess kurtosis 2.485 +/- 0.065
- constraints:             finite pass, support pass, estimator_stability pass (drift 2.6e-03 vs bar 1e-02, headroom 0.59 decades)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: the Richardson-extrapolated moments are unstable, or Dynkin failed. certified: false.

Reading the cap. `moments_ok` is false on a resolved mean, so the plan is not certified. The moment is a real bias and the CI says so: the empirical mean is 0.43 above the reference and the standard error is 0.02. The kernel's own ladder confirms the cause as discretization. The graded-step mean sits 0.418 above the Richardson limit of 6.624, and the limit sits within 0.3% of the Kolmogorov reference, so the surrogate and the extrapolation agree on where the answer is.

Dynkin. `dynkin_ok` is "unresolved" on X and X**2. The extrapolated limit moves from -1.075 to -0.759 between the ladder's two windows (57 paired standard errors), so the four levels are not in one asymptotic regime and the extrapolation is unreliable. The residual shrinks at about 0.85 to 0.87 (a first-order scheme still pre-asymptotic), and the z values of -8.6 and -12.8 on X and X**2 are the extrapolation's own leftover, not evidence against the generator. tanh(X/10) passes cleanly (z = 0.28). Do not read z = 12.8 as the 3 row; it is the unresolved row and the property of a first-order bias that has not yet reached its asymptote, so it is a property of the problem at these dt, not a defect in the equation you integrated. The same first-order bias that fails the mean is what keeps Dynkin from resolving.

### Feedback for solver
- **The mean fails by the scheme's dt bias, and more paths will not help.** At the contract dt = 0.02 your mean is 7.031 against 6.602, +6.5% relative with a standard error of 0.3%, so this is not MC noise. The bias is the first-order drift-implicit Euler error on a stiff leg (|J| dt = 8.1 on step 1): the Richardson limit is 6.624 and the bias at dt = 0.02 is 0.418, which halves each time dt halves. Your SOLUTION.md predicted this ("rank last", +6.6% at dt = 0.02) and it came true.
- **Cause, in your own source.** `_implicit_step` takes a single backward-Euler step of the whole drift F(Y) in the logit coordinate. Backward Euler damps the stiff transient over-aggressively in the first steps (step 1 has h F(Y0) = -7.9), and the O(dt) local error there never washes out before T = 0.5. The noise sub-step is already additive in Y, so the noise is not where the bias comes from. The drift treatment is.
- **What to change, in order of payoff.** The dt is fixed at 0.02 by the contract, so the scheme has to carry less bias per step:
  1. Split the logistic part off and advance it by its exact flow, then treat only the bounded remainder `0.5 sigma^2 N^2 tanh(Y/2)` and the noise with a Heun or two-stage step. `sde_manual.md` rule 6 measured this exact composition on this problem: the mean bias at dt = 0.02 went from -0.98% (Milstein in I) to +0.054% (logit coordinate + Heun, Strang with exact logistic half-flows), an 18x reduction. Your plan has the logit coordinate but not the exact flow, which is what rule 6 says is missing.
  2. If you want to stay implicit, use a second-order implicit treatment (a theta-method with theta near 0.5 on the bounded Ito term only, keeping the stiff logistic part fully implicit or exact). Your note that trapezoid on the whole drift is unsafe is right: it fails because trapezoid is not L-stable on a stiff leg with |J| dt = 8.1, not because second order is wrong. Apply it to the bounded remainder only.
  3. Do not just lower dt: the contract call is fixed at dt = 0.02, so a smaller internal step would violate "use the dt you are given". Substepping inside each contract step is allowed only if every substep still consumes the supplied dW (split dW[:, n] into sub-increments deterministically, not by drawing your own).
- **Dynkin will probably resolve once the mean bias drops.** The residual-order ladder is pre-asymptotic because the leading error term is first order and large at dt = 0.02. Reducing the bias should bring the four-level extrapolation into a single regime, and with an unresolved Dynkin removed the plan moves from 7 to the 9-10 band.
- **No defect in the hooks.** The strong-order study consumed your `dW` (observed order 0.943 +/- 0.010, well above the 0.5 floor; the scheme_family: implicit declaration is correct and no `exact_sampling_components` is needed). Newton converged with max |G| = 1e-12, constraints are clean, and the reported moments agree with the kernel to 0.0 relative difference. Variance is within 0.11% of the reference.
- **Not a formulator defect.** The reference came from the declared Kolmogorov solve, which passed its truncation guard, so the surrogate is trustworthy here.
- Cross-plan note (corroboration only, stale, shared seed): the comparison with plan 1 on an earlier solver.py read a mean difference of 4.6%; it is stale and certifies nothing.

</review>
