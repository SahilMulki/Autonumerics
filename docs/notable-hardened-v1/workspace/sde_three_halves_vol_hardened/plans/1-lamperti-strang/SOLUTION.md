---
id: 1
plan_slug: lamperti-strang
scheme: lamperti-strang-splitting
scheme_family: other
strategy: Step the posed equation in its Lamperti coordinate Y = 1/sqrt(V) (constant additive noise), Strang-splitting the drift into its exact half-flows around an additive noise shift that consumes the supplied increments; positivity of V is structural.
---

## SDE Reference

Posed equation (Ito, scalar, multiplicative noise; the state is V, written X in the spec's evaluable expressions):

    dV = kappa * V * (theta - V) dt + epsilon * V**1.5 dW,     V(0) = X_0 = 0.15

| parameter | value |
|---|---|
| kappa | 22.84 |
| theta | 0.218 |
| epsilon | 8.56 |
| X_0 = V(0) | 0.15 |
| T0, T | 0.0, 0.1 |

- drift_expression: `kappa*X*(theta - X)`
- diffusion_expression: `epsilon*np.maximum(X, 0.0)**1.5`
- diffusion_derivative_expression: `1.5*epsilon*np.sqrt(np.maximum(X, 0.0))`
- Milstein correction in V (spec): `0.75 * epsilon**2 * V_n**2 * (dW**2 - dt)` — not used by this plan; listed for completeness.

**Ito transform used below (from `verification.functional_reference`).** U = 1/V is a CIR process driven by the *same* Brownian motion with the sign flipped:

    dU = a (b - U) dt - epsilon * sqrt(U) dW,     U(0) = 1/X_0 = 6.666...
    a = kappa*theta = 4.97912,  b = (kappa + epsilon**2)/(kappa*theta) = 19.3016
    Feller ratio 2ab/epsilon**2 = 2.62  (> 1: U stays strictly positive, so V = 1/U is finite and > 0)

**Lamperti coordinate of the posed equation.** Y = int dv / (epsilon v^{3/2}) is, up to the constant -2/epsilon, Y = 1/sqrt(V) = sqrt(U):

    dY = [ c / Y - (a/2) Y ] dt - (epsilon/2) dW,     c = (kappa + 0.75*epsilon**2)/2

(constant additive noise). The drift ODE dY/dt = c/Y - aY/2 has the exact flow
`Y(t)**2 = Y0**2 * exp(-a t) + (2c/a) * (1 - exp(-a t))`, with `2c/a = b - epsilon**2/(4a) = 15.623 > 0`.

**Contract.** `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`, called at `num_paths=200000, dt=0.025, T=0.1, seed=42` and again at `num_paths=50000` (same dt/T/seed). `Nt = max(1, round(T/dt)) = 4`, `dt = T/Nt`. Seed via `np.random.default_rng(seed)`; numpy + stdlib only; no module-level work. Return `terminal_paths` = **V(T)** (not U), `empirical_mean`, `empirical_variance` (ddof=1), and `functionals = {"inv_var_mean": mean(1/V_T), "inv_var_variance": var(1/V_T, ddof=1)}`.

**Graded quantity.** `inv_var_mean` within 5%, `inv_var_variance` within 10% of the reference. The formulator's documented exact values (closed-form CIR moments, `verification.functional_reference`, documentation only — never hardcode them): E[1/V_T] = 11.622786285052442, Var[1/V_T] = 45.23510647598556.

## Numerical Scheme

- **Method**: Lamperti transform of the posed V equation, then Strang splitting (sde_manual rule 6: transform, then split). One step of size h, written on U = Y**2 = 1/V:
  1. half drift flow (exact): `U <- U * eh + K * (1 - eh)`, with `eh = exp(-a*h/2)`, `K = 2c/a = b - epsilon**2/(4*a)`
  2. noise shift in Y (exact for the additive part): `U <- (sqrt(U) - 0.5*epsilon*dW_n)**2`
  3. half drift flow (exact): `U <- U * eh + K * (1 - eh)`
  then `V = 1/U` at the end.
- **dt**: 0.025 (the contract step; `Nt = 4`). Use the `dt` given — do not refine internally.
- **num_paths**: 200000 graded (and 50000 for the second call); `evaluation_thresholds.num_paths` = 50000
- **seed**: 42
- **T**: 0.1
- **Milstein correction**: not applicable — noise is additive in the Lamperti coordinate, so there is no correction term to get wrong.
- **Expected strong order**: 1.0 (Strang with exact drift flows and additive noise). Measured in the planning probe on U = 1/V with a CRN ladder N = 4..32: 0.98, 1.02, 1.01.
- **Expected weak order**: 1.0 declared (the spec's value); the composition is symmetric and in practice the moment bias at N = 4 is already at the MC floor.
- **Reference for scoring**: none from the kernel's surrogate tier — `moment_ode`, `kolmogorov`, `stationary_density` and `terminal_law` are all null in the spec. The kernel grades the two functionals by dt-ladder self-convergence (band 6–8), plus Dynkin with the spec's test functions `1/X`, `1/X**2`, `np.tanh(X)`. The closed-form 1/V moments in `verification.functional_reference` are documentation for the evaluator, not a kernel reference.

## Implementation Notes

- **Brownian increments.** Without `dW`: `rng = np.random.default_rng(seed)`, `dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))` in one path-major block. With `dW` supplied: use it exactly, `Nt = dW.shape[1]`, `dt = T/Nt`, draw no randomness of your own. The scheme consumes every increment deterministically, so **do not declare `exact_sampling_components`**.
- **Sign.** The posed noise is `+epsilon V**1.5 dW`; in U = 1/V and Y = 1/sqrt(V) it becomes `-epsilon sqrt(U) dW` and `-(epsilon/2) dW`. Step 2 must use `sqrt(U) - 0.5*epsilon*dW_n`. A sign flip would leave every moment unchanged in distribution, so no check would catch it — but the path would then be driven by -W instead of the supplied W, which is not the posed equation's solution path.
- **Positivity is structural, no guard needed.** Step 2 produces U >= 0 (a square) and step 3 adds `K(1-eh) = 15.623 * (1 - exp(-0.0622)) ≈ 0.94 > 0`, so U >= 0.94 and V = 1/U is finite and strictly positive on every path. Y going negative in step 2 is harmless: X = Y**2 and the drift flow is written on Y**2. Assert `np.all(U > 0)` before returning.
- **Planning probe (200000 paths, seed 42, N = 4):** E[1/V] rel err +0.10%, Var[1/V] rel err -0.29%; seed 7: -0.11% / -1.37%. Both are within the ~0.7% MC standard error of the variance; the one-step mean defect is O(h^3) (midpoint rule on the noise-induced `epsilon**2 h/4` drift).
- **`terminal_paths` is V, not U.** Report `empirical_mean`/`empirical_variance` of V (they are heavy-tailed — V has finite moments only below order 2.62 — and are not graded). The functionals are moments of U = 1/V.
- **functional_se**: report `inv_var_mean`: `std(U, ddof=1)/sqrt(M)`; `inv_var_variance`: `sqrt((mean((U-Ubar)**4) - s**4)/M)` with `s**2 = var(U, ddof=1)`.
- **Observables hook (Dynkin).** `observables` is `{name: phi}` with phi evaluated on the **state V** (the spec's `1/X` means 1/V). Accumulate `0.5*(phi(V_prev) + phi(V_new))*dt` per step, where V = 1/U at the start and end of each full step.
- **Strong-order study caveat.** The kernel's CRN ladder runs on `terminal_paths` = V, whose pathwise differences are dominated by the few paths with small U (V = 1/U heavy-tailed). In the planning probe the RMS strong error measured on V was erratic for every scheme tried, while on U it was a clean order 1. Expect `orders_ok: "unresolved"` (no penalty) rather than a clean number.
- **Variance reduction**: none. There is no payoff; the graded quantities are moments of 1/V whose MC standard errors (~0.3% mean, ~0.7% variance at 200000 paths) are already an order of magnitude inside the 5%/10% gates. An antithetic wrapper would also not survive the `dW` hook, which fixes every increment.
- **R19 (ambiguous in the ledger).** This is a time-stepping scheme at the given dt that consumes the Brownian increments; it never draws from the non-central chi-squared law. The coordinate it steps in is the Lamperti transform of the posed V equation itself, which is the standard reading of "step the equation" for multiplicative scalar noise.
- Stiffness (`stiff: true`): the stiff linear part `-a U` and the superlinear pieces of the V drift are integrated by their exact flows, so there is no step-size stability restriction.

## Results

Run: `uv run python .../1-lamperti-strang/solver.py` (dt = 0.025, T = 0.1, Nt = 4, seed 42). Both hooks (`dW`, `observables`) exercised and working; positivity of U (hence V) asserted on every call.

| num_paths | empirical_mean (V) | empirical_variance (V, ddof=1) | inv_var_mean (+/- se) | inv_var_variance (+/- se) |
|---|---|---|---|---|
| 200000 | 0.128990 | 0.012253 | 11.63393 +/- 0.01502 | 45.10392 +/- 0.19238 |
| 50000  | 0.128918 | 0.012209 | 11.64819 +/- 0.02997 | 44.91525 +/- 0.37447 |

Against the formulator's documented values (documentation only, not used by the solver): at 200000 paths E[1/V] is +0.096% and Var[1/V] is -0.290% off (gates 5% / 10%); at 50000 paths +0.219% / -0.707%. The two path counts give different estimates that agree within sampling noise. Moments of V itself are heavy-tailed (finite only below order 2.62) and are not graded.

**Refine cycle (V-variance bias, `moment_bias_frac_tol` 3.57): solver unchanged, scheme_family stays `other`.**
The bias sits in sub-step 3, the closing half drift flow `U <- U*eh + K*(1-eh)`. It forces `U >= K*(1-eh) = 0.94` at Nt = 4, so `V = 1/U <= 1.06`. The exact CIR U has mass arbitrarily close to 0 (Feller ratio 2.62), and V's variance lives in that tail. Measured against the exact non-central chi-squared law (scipy quadrature): exact Var(V) = 0.02532, E[V] = 0.13279. This scheme gives 0.01208 and 0.12900 at Nt = 4, then 0.0159 (Nt=8), 0.0188 (Nt=16) and 0.0225 (Nt=64), so the tail fills in only slowly with refinement. 1/V moments are unaffected: inv_var_mean and inv_var_variance sit at 11.62 and 45.0-45.25 at every Nt in that ladder, within 0.5% of the exact 11.6228 and 45.2351.
I tried the two orderings that remove the floor (2e6 paths, Nt = 4, a full-step flow replacing the two half-flows): flow-then-shift ends on a square, so U reaches 0 and V explodes (Var(V) ~ 7e15), and its inv_var_variance becomes 53.1 (+17%), which fails the graded 10% gate; shift-then-flow keeps a floor and moves inv_var_variance to 37.96 (-16%), also failing. Strang with exact half-flows is the only ordering of these three that holds the graded 1/V functionals, so the floor is the price of that. Var(V) also has infinite fourth moment of V, so its sample estimate is not a stable quantity in any case, and the contract fixes dt = 0.025. No change made.

**Retry cycle (`resolved: false`, `functional_limited_by: both`; moment-space V disagreement): solver unchanged.**
`num_paths` is fixed by the contract (200000 graded, 50000 second call; the kernel ladder's 20000 is the harness's), so only the dt bias was movable, and it is already 0.28% of a 10% gate. The one lever that gives V its upper tail is ending the step on the noise shift instead of a drift half-flow: split the additive Y-noise into two halves around one full exact drift flow (`Y -= eps/4 dW; flow(h); Y -= eps/4 dW`). Measured (scratchpad, Nt = 4, 2e6 paths): it removes the U >= 0.94 floor (min U 8.5e-6), but (a) inv_var_mean drops to 11.53-11.55 (-0.7 to -0.8%, vs -0.02% to +0.1% now) and inv_var_variance moves to 45.33-45.37 (+0.3%), so the graded functionals move; (b) the sample Var(V) becomes pure heavy-tail noise (31.98 at 200000 paths, 127.5 at 50000, 6995 at 2e6 seed 42, 0.21 at seed 7, against exact 0.0253), so it cannot agree with anything in V-moment space either; (c) the CRN strong error on V at N = 4 goes from 0.27-0.46 to 20-326 (on U it is unchanged at 0.026), which would wreck the order study the kernel runs on `terminal_paths`. Net: the truncation is not removable without trading it for a worse V-space estimate and moving the graded functionals, so nothing was changed. Sample Var(V) is an unstable statistic for any accurate scheme here (fourth moment of V is infinite), so a V-moment tolerance of 0.1 cannot be met by being right.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: manufactured_partial
estimated_rel_error: 2.285e-03
error_is_estimate: true
observed_order: 0.9035
observed_order_se: 0.0394
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.1110
strong_rel_err_se: 3.704e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
functional_name: inv_var_variance
functional_rel_tol: 0.1000
functional_rel_error: 0.0112
functional_bias_rel: 2.820e-03
functional_se_rel: 8.337e-03
functional_limited_by: both
moment_bias_binding: variance
moment_bias_frac_tol: 3.5668
moment_bias_actionable: true
order_check: true
mc_se_rel: 0.0191
resolved: false
dynkin_z: 0.3734
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: e154466d7a8da94e1804b8a5f96663f4a744759a259f7cb99ddffb9bb9ffc6d3
solve_time_s: 0.1020
wall_time_s: 1.4700
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Skip vocabulary used below: `unavailable` means the inputs do not exist (no reference, so no moment comparison could be made). `resolved: false` here is **not** the score-6 row. Its reason is "no reference variance to resolve against", not "error bars wider than the tolerance band". Nothing in this run is MC-inconclusive.

### Numerical Accuracy
- provenance:              manufactured_partial  (reference route: none. `surrogate_ok: unavailable`; attempted: moment_ode "no moment ODE, or it does not close exactly", kolmogorov "no kolmogorov.bounds declared", stationary_density "the spec does not declare the process ergodic". The spec declined all three on purpose, each with a stated reason.)
- mean_rel_err:            unavailable (`moments_ok: unavailable`, no reference to compare against). Reported mean of V = 0.12892 +/- 2 x 0.000494 at 50000 paths. This is not a graded quantity.
- variance_rel_err:        unavailable (same reason). Reported variance of V = 0.012209 +/- 2 x 0.000233 at 50000 paths. Not graded, and heavy-tailed (V has finite moments only below order 2.62).
- mc_se_rel:               0.0191 (variance of V, 50000 paths)   resolved: false, because no reference exists. It is not a finding about the solver.
- functional_rel_error:    0.0112 against functional_rel_tol 0.10 on `inv_var_variance` (bias 0.00282 + sampling 0.00834 -> limited by both, binding functional inv_var_variance). The kernel's ladder runs at 20000 paths. Both terms are small, so "both" is a label, not an action item: the total is about 11% of the gate. `inv_var_mean` is "clean" with ladder error 6.4e-06 against its 0.05 gate. Ladder functional orders are 2.63 (mean) and 0.485 (variance) against a floor of 0.25, both above it.
- observed_order:          0.9035 +/- 0.0394 (median-based 0.980). Expected strong order 0.5 (spec floor; the plan claims 1.0). Band: one-sided below the declared floor, so the overshoot is flagged (`strong_order_above_band: true`) and never scored. `orders_ok: true`. The reading is resolved, not abstained.
- weak_order:              1.74 on x, 1.15 on x^2, 2.28 on tanh. These are noise-level estimates (se 1.6e-4 on a shift of 2.4e-3 for x), so none is an order claim. `weak_order_out_of_band: false`. Reported, not scored.
- dynkin:                  ok. z = 0.373, -0.196, -0.035 on `1/X`, `1/X**2`, `tanh(X)` against a family-wise bar of 2.428. Single seed, `dynkin_replicated: false`, meaning the plan was not marginal (|z - bar| = 2.055, outside the 0.7 margin), so one seed settled it. The `1/X**2` test has little power: its finer residual difference is inside its own noise, the extrapolation order was assumed 1, and its se is 0.99 on a residual of -0.19.
- terminal_law:            not declared (spec `terminal_law: null`)
- shape:                   skewness 3.338 +/- 0.043, excess kurtosis 16.21 +/- 0.42 (of V, heavy right tail as expected for an inverse non-central chi-squared)
- constraints:             finite: pass (drift 0, headroom 6.0 decades); strict_positivity: pass (drift 0, headroom 6.0 decades). `neg_fraction` = 0, no negative value, `gate_violation: false`. No state clip in `solver.py`; positivity is structural (U >= K(1 - eh) > 0).
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. "no surrogate: the orders, Dynkin and the constraints all hold and the Richardson moments are stable across the ladder". The certification cap also reads 9: one circularity break (D1 against a validated operator), no Tier-B evidence. `certified: false` because no Tier-A reference exists. That is a property of the problem's evidence path, not of this solver. `headroom_fraction` is 1.0, so the plan sits at the top of the 8-9 band.

Context, not graded: the kernel has no field to take the spec's exact 1/V reference values (11.622786, 45.235106; recorded in `verification.functional_reference` as documentation only). The plan's own 50000-path functionals (11.64819, 44.91525) are +0.22% / -0.71% off those values, consistent with the kernel's ladder reading of 1.1%. This corroborates the grade and does not certify it. Cross-plan agreement is `unavailable`, not a finding: both recorded comparisons (against `2-quadratic-exponential-crn` and `3-trapezoidal-milstein`) are marked stale ("a solver.py changed since the comparison") and were not scored on. For information only, the stale record has this plan within z = 0.31 of the QE plan on `inv_var_variance` (44.92 vs 44.75) and 3.70 sigma above the Milstein plan (44.92 vs 42.96, bar 3.0). The Milstein side is the farther one from the documented 45.235 (-5.0% against this plan's -0.71%), so the gap is not evidence against this plan. On the formulator question: the surrogate was recoverable (1/V is CIR), the spec says so and why it could not be declared (the moment_ode would be compared against the moments of V), so this is a vocabulary gap rather than an unrecognised route.

What Dynkin does not establish: the generator is built from the spec's own V-drift and V-diffusion, so a drift mis-transcribed from `problem.md` would fool it. Here the check is stronger than usual, because the solver steps a hand-derived Lamperti coordinate and was tested against the spec's V-coefficients. I re-derived the transform by hand and it matches the code: dY = [(ab - eps^2/4)/(2Y) - aY/2] dt - (eps/2) dW, so K = (kappa + 0.75 eps^2)/a. The sign of the noise shift (`sqrt(U) - 0.5*eps*dW`) is correct, and no kernel check could detect a flip, because the law is symmetric.

### Feedback for solver
- No defect found and nothing to change for the score. 9 is the ceiling for a no-surrogate problem with one circularity break and not a shortfall of this plan.
- Your SOLUTION.md predicted `orders_ok: "unresolved"` on the heavy-tailed V. It did not abstain: the ladder returned 0.90 +/- 0.04 (median 0.98) against your claimed 1.0 on V's terminal paths, a real resolved confirmation of the Strang composition. You can drop that caveat. The kernel reads design_order 0.5 from the spec rather than your 1.0, so the overshoot is flagged as `strong_order_above_band` and costs nothing.
- Variance-of-V bias is flagged `moment_bias_actionable: true` (graded step 0.0127 against an extrapolated 0.0197, a 36% shift of 5.9 se; mean shift 2.5%, 8.8 se). It is report-only and on an ungraded quantity whose own reference is unreliable (E[V^4] is infinite), and the contract fixes dt = 0.025. Do not refine dt internally. If you want the V-space numbers closer, the only route is a different treatment of the 1/U tail, which the graded functionals do not need.
- `scheme_family: other` without `exact_sampling_components` is correct: the step consumes every supplied increment, and the ladder confirms it (order 0.90, not near zero). Keep it that way.
- `functional_limited_by: both` at about 1% of a 10% gate needs no action. Do not add variance reduction or paths for the score.

</review>
