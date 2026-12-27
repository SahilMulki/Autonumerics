---
id: 1
plan_slug: conditional-lattice-collapse-cv
scheme: exact-transition
scheme_family: exact-transition
exact_sampling_components: 0
strategy: Exact log-normal step for X and exact summation for V on the paths; the hinge is estimated by conditional Monte Carlo (X integrated out by the Black-Scholes conditional price), with the 253-atom regime sum U summed out exactly, the theta draws Latin-hypercube stratified, and a polynomial control variate in Theta = sum of theta_k whose means are exact.
---

## SDE Reference

State `(X, V)`, one Brownian channel, `t in [0, T]`, `T = 1`:

```
dX = mu X dt + sigma(t) X dW,      X(0) = 1
dV = sigma(t)^2 dt,                V(0) = 0
```

- `mu = 0.03`, `K = 1.15`, `vstar = 0.22`.
- `sigma(t)^2 = s_k = u_k + 0.10 * theta_k` on quarter `k = 1..4`: `[0, 1/4), [1/4, 1/2), [1/2, 3/4), [3/4, 1]`.
- The eight latents `u_1..u_4, theta_1..theta_4` are mutually independent, independent of `W`, drawn **once per path before the path starts**.
- Regime: `u_j = 0.0100 + 0.0055 j`, `j = 0..63`, `P(u_k = u_j) = w_j / sum_i w_i`, `w_j = 2 + (j*j mod 23)` (first sixteen: 2, 3, 6, 11, 18, 4, 15, 5, 20, 14, 10, 8, 8, 10, 14, 20).
- Idiosyncratic: density `f(theta) = 10 theta (1 - theta^2)^4` on (0,1), CDF `F = 1 - (1 - theta^2)^5`, inverse `theta = sqrt(1 - (1 - U)^(1/5))`. Moments `E[theta^n] = 120 / prod_{i=1..5} (n/2 + i)`; `E[theta] = 0.369408369...`, `E[theta^2] = 1/6`.
- Ranges: every `s_k` in `[0.0100, 0.4565]`, hence `V(1)` in the same interval.
- Quantity of interest: `hinge = E[ 1{V(1) >= 0.22} * (X(1) - 1.15)^+ ]`, gated at 8% relative.
- Exact terminal moments (from `analytic_moments.values_at_T`): `E[X(1)] = 1.030454533953517`, `Var X(1) = 0.26969993491033`, `E[V(1)] = 0.22499484928651597`, `Var V(1) = 0.0026771226189843734`.
- Graded call: `solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)`, then again at `num_paths=100000`. Moment gates: variance rel. err < 6%, mean rel. err < 2%, each column.

## Numerical Scheme

- **Method**: exact transition on the paths, conditional Monte Carlo for the hinge.
  - **Latents first.** From `rng = np.random.default_rng(seed)`, draw the regime indices `idx` (shape `(num_paths, 4)`) and the theta uniforms (shape `(num_paths, 4)`, Latin-hypercube stratified, see below) **before anything else**, with shapes that depend only on `num_paths`. Only then, if `dW is None`, draw `dW` of shape `(num_paths, Nt)` scaled by `sqrt(dt)`.
  - **X, exact log-step, consuming the supplied increments.** For graded step `n` with per-path quarter variance `s` over that step (time-weighted integrated variance `I_n` if a step straddles a quarter boundary; at `dt = 0.01` and its halvings every boundary is a grid point): `logX += mu*dt - 0.5*I_n + sqrt(I_n/dt) * dW[:, n]`. Equivalently `X_{n+1} = X_n * exp((mu - s/2) dt + sqrt(s) dW_n)`. This is exact given the latents at every `dt`.
  - **V, exact summation**: `V += I_n` (`= s * dt` on an aligned step).
  - **Hinge by conditional MC (rule 0b) with the regime lattice summed out.** Given the latents, `ln X(1) ~ N(mu - V/2, V)`, so `E[(X(1) - K)^+ | latents] = BS(V) = e^mu N(d1) - K N(d1 - sqrt V)`, `d1 = (mu - ln K + V/2)/sqrt V`. `V(1) = (U + 0.1 Theta)/4` with `U = u_1 + .. + u_4 = 0.04 + 0.0055 J`, `J in {0..252}`, and `P(J)` the exact 4-fold convolution of the integer weights `w` (integer `np.convolve` four times, then normalise — no floating error in the law). For each path's own `Theta_i = theta_1 + .. + theta_4`:

    ```
    h_i = sum_{J=0}^{252} P(J) * 1{ (U_J + 0.1 Theta_i)/4 >= vstar } * BS( (U_J + 0.1 Theta_i)/4 )
    ```

    and `hinge = mean_i h_i` (before the control variate). Only atoms with `V >= vstar` contribute, so restrict the sum to them; evaluate in path chunks (~20 000 paths x 253 atoms) to bound memory.
  - **Polynomial control variate in Theta.** Regress `h_i` on `(Theta_i - c)^r`, `r = 1..4` (`c = 2` or `E[Theta]`), with **exact** means `E[(Theta - c)^r]` obtained from the exact `E[theta^n]` by four binomial self-convolutions (`E[(A+B)^r] = sum_i C(r,i) E[A^i] E[B^{r-i}]`). Estimator: `mean(h - A beta)`, `A` the centred design, `beta` the least-squares fit on the full sample.
  - **Latin-hypercube theta uniforms.** For each of the four theta columns, `U[:, k] = (rng.permutation(m) + rng.random(m)) / m` within each of `R` independent blocks of `m ≈ num_paths / R` paths (`R = 16`; use `np.array_split` sizes so any `num_paths` works). Each block is an independent LHS, so the estimator stays unbiased and its error bar is honest (next bullet). The regime indices `idx` stay i.i.d. (`rng.choice(64, size=(num_paths, 4), p=w/w.sum())`); they enter the paths' `V` and `X`, not the hinge.
  - **`functional_se["hinge"]`**: the between-block standard error — compute the CV-corrected estimate on each of the `R` blocks (using the full-sample `beta`), and report `std(block_estimates, ddof=1) / sqrt(R)`. The i.i.d. residual formula overstates the error under LHS by about 2.3x and would make the plan look worse than it is to a kernel that reads the self-reported bar.
- **dt**: the graded `dt` from the call (do not hardcode). `Nt = max(1, round(T/dt))`, `dt = T/Nt`; if `dW` is given, `Nt = dW.shape[1]`, `dt = T/Nt`.
- **Internal substeps**: `M = 1`. The log-step is the exact transition, so substepping changes nothing beyond roundoff (a bridge-filled substep path composes to the same increment). Evidence for the solver to record: the moments and hinge at `M = 1, 2, 4` agree to roundoff.
- **num_paths**: 400000 (graded; also called at 100000). **seed**: 42.
- **T**: 1.0
- **Expected strong order**: none to measure. Component 0 (X) is an exact log-step whose CRN differences collapse to roundoff, and it is declared in `exact_sampling_components` because the graded functional integrates X out rather than sampling it. Component 1 (V) depends only on the latents, which are bit-identical at every CRN level, so its differences are exactly zero (excused automatically; deliberately **not** declared, so the hinge's ladder bias is measured — it will read zero — rather than abstained).
- **Expected weak order**: exact (zero discretization bias at any `dt`).
- **Reference for scoring**: analytic moments (`analytic_moments`, `provenance: analytic`) for both columns, Dynkin on the three declared space-time-harmonic test functions. The hinge has no closed form; `verification.functional_reference` (0.0889207) is documentary and **not read by the kernel**, so the graded functional error is the ladder bias (zero here) plus the self-reported `functional_se`.

## Implementation Notes

- **Sizing measured at plan time (400 000 latent draws, scratch script, not solver code):** naive pathwise hinge rel. SE ≈ 5.3e-3; conditioning on all latents 1.5e-3; plus summing out `U` 2.0e-4; plus the Theta polynomial CV 7.7e-6 (degree 2 already saturates, degree 4 is safe); plus LHS, between-seed scatter 3.0e-6 (8 seeds, mean 0.08892084). That is roughly 1 700x below the naive estimator's SE, and the 8% gate is never in question — the margin is what ranks.
- **Normal CDF**: scipy is banned and numpy has no `erf`. Use a double-precision vectorised rational approximation (Hart 1968 / West's double-precision form, or Cody's `erfc`), **not** A&S 26.2.17: its ~7.5e-8 absolute error is ~1.8e-6 relative on the hinge, a systematic bias comparable to this estimator's SE. Validate the implementation against `math.erf` on ~1e5 points over `[-10, 10]` to `< 1e-13` absolute in the solver's `__main__` self-test.
- **Two path counts (hard trap)**: the hinge must be a Monte Carlo estimate over the `num_paths` sampled theta draws — it is, since `h_i` is evaluated at each path's own `Theta_i`. Do **not** replace the theta sampling by quadrature over the Theta law: a value identical at 100k and 400k fails as a constant.
- **CRN discipline**: latents drawn first, shapes depending only on `num_paths`, identical whether or not `dW` is supplied. When `dW` is supplied, draw no Brownian randomness of your own.
- **Outputs**: `terminal_paths` shape `(num_paths, 2)`, columns `(X, V)`; `empirical_mean` / `empirical_variance` (ddof=1) per column from those paths; `functionals = {"hinge": ...}`; `functional_se = {"hinge": ...}`.
- **Observables (Dynkin)**: accumulate `∫ phi(state) ds` with the trapezoid rule over the graded grid, `phi` evaluated on the `(num_paths, 2)` array `[X, V]`; return as `path_integrals`. The third test function needs `1 - V > 0`, which holds (`V <= 0.4565`).
- **Constraints (gated)**: X finite and `> 0` (automatic under the log-step); `V(1)` in `[0.0100, 0.4565]` (automatic under exact summation).
- **Why the declaration does not hide a defect here**: the manual warns against declaring a component stepped with the supplied increments. The X leg here is stepped with them, but by the exact transition, so its CRN differences are roundoff and there is no non-zero order for the declaration to mask; what the declaration records is that the graded functional does not use the X path at all.
- **Cross-check against the pathwise route**: this estimator relies on the conditional Black-Scholes formula and the normal-CDF approximation; a direct average of `1{V >= vstar}(X(1) - K)^+` over the same returned paths (rel. SE ≈ 5e-3) should agree to within its own bar. Report it as `functionals["hinge_pathwise"]` for the evaluator.

## Results

Run: `uv run python workspace/sde_lattice_vol_call/plans/1-conditional-lattice-collapse-cv/solver.py`
(graded call `solve_sde(num_paths, dt=0.01, T=1, seed=42)`; foreground, completes in well under the 600 s cap).

Normal-CDF self-test (Hart/West rational form vs `math.erf`, 1e5 points on [-10, 10]): max abs error 2.2e-16.

| num_paths | column | empirical mean | rel err | empirical variance (ddof=1) | rel err |
|---|---|---|---|---|---|
| 400000 | X | 1.0304953627 | 4.0e-05 | 0.2699636938 | 9.8e-04 |
| 400000 | V | 0.2249729380 | 9.7e-05 | 0.0026730364 | 1.5e-03 |
| 100000 | X | 1.0304026417 | 5.0e-05 | 0.2693720179 | 1.2e-03 |
| 100000 | V | 0.2249395223 | 2.5e-04 | 0.0026747808 | 8.7e-04 |

Exact: mean X 1.030454534, var X 0.269699935, mean V 0.224994849, var V 0.002677123. Every moment is far inside its
gate (2% mean, 6% variance).

Hinge (functional, gated at 8%; documentary reference 0.0889207):

| num_paths | `hinge` | `functional_se["hinge"]` | rel err vs ref | `hinge_pathwise` (cross-check) | its se |
|---|---|---|---|---|---|
| 400000 | 0.08892276 | 5.6e-07 | 2.3e-05 | 0.08892931 | 4.7e-04 |
| 100000 | 0.08891881 | 1.2e-06 | 2.1e-05 | 0.08900412 | 9.5e-04 |

The two counts give different values (a genuine Monte-Carlo estimate, not a constant), and the pathwise estimator on
the returned paths agrees with the conditional one within its own bar (1.4e-5 relative).
Seed study at 100000 paths over 12 seeds (scratch run): mean error vs reference -2.3e-07, scatter 1.6e-06 against a
reported mean se of 1.4e-06, so the estimator is unbiased and its self-reported bar is honest.

Hooks verified: explicit `dW` is consumed (`dt = T / dW.shape[1]`, the `dt` argument ignored, latents still drawn and
identical at every level), a coarser CRN level built by pairing `dW` columns runs and returns the identical latent-only
hinge, and `observables` returns `path_integrals` of shape `(num_paths,)`.

Implementation matches the plan: latents drawn first (shapes depend only on `num_paths`), exact log-step for X with the
integrated variance over each step (boundary-straddling steps handled by quarter overlaps), exact summation for V,
253-atom lattice law by integer 4-fold convolution, Latin-hypercube theta in 16 independent blocks, degree-4 polynomial
control variate with exact means, between-block standard error. No internal substeps (`M = 1`).

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 1.526e-03
error_is_estimate: false
observed_order_se: 9.548e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
design_order: 0.5000
scheme_family: exact-transition
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 1.763e-03
invariant_worst_headroom: 0.7537
reference_outcome: validated
mean_rel_err: 9.739e-05
variance_rel_err: 1.526e-03
functional_name: hinge
functional_rel_tol: 0.0800
functional_rel_error: 6.342e-06
functional_bias_rel: 0.0000
functional_se_rel: 6.342e-06
functional_limited_by: sampling
moment_bias_binding: mean
moment_bias_frac_tol: 1.894e-12
moment_bias_actionable: false
accuracy_seeds: 16
accuracy_seed_median_rel_error: 3.516e-03
accuracy_seed_median_se_rel: 7.885e-04
accuracy_refined_num_paths: 800000
accuracy_refined_rel_error: 3.733e-03
accuracy_refined_se_rel: 6.480e-03
order_check: unresolved
mc_se_rel: 4.659e-03
resolved: true
dynkin_z: 1.7564
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 3afca121dd2b2a3806a9875021654d213b16240d2cb7c0cb716459881127681a
solve_time_s: 9.4960
wall_time_s: 992.8700
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

Path A (analytic moments, validated). `certified: true`, `bound_by: rubric`. Full kernel record: `evaluation.json` in this plan directory.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, `reference_outcome: validated`; the moment ODE and Kolmogorov/stationary routes were not needed, and `surrogate_ok: unavailable` here is the Path-A skip, not a failure)
- mean_rel_err:            X 3.96e-05 +/- 2.0 x 7.97e-04 (rel. s.e.); V 9.74e-05 +/- 2.0 x 3.63e-04. Both far inside the 2% gate. Family-wise multiplier over the 5 moment tests: 2.608
- variance_rel_err:        X 9.78e-04 +/- 2.0 x 4.66e-03; V 1.526e-03 +/- 2.0 x 2.06e-03. Both far inside the 6% gate. The binding value is V, 1.526e-03
- mc_se_rel:               4.66e-03 (worst component, X variance)   resolved: true. CI half-widths 9.33e-03 (X) and 4.12e-03 (V) against the resolution bar 0.03, so no comparison here is MC-inconclusive
- functional_rel_error:    6.34e-06 against functional_rel_tol 0.08 (bias 0.0 + sampling 6.34e-06 -> limited by sampling, binding functional `hinge`). The graded hinge is 0.08892276 at 400000 paths, with a self-reported s.e. of 5.6e-07. Read this line with the caveats below
    - The bias term is exactly 0 because the conditional estimator depends only on the latents and never on `dt` or `dW`. The ladder level difference d21 is 0.0 at roundoff. It was measured, not abstained, because component 1 (V) is not declared exact. It also says nothing about the Black-Scholes formula or the normal-CDF approximation, since the ladder cannot see either.
    - The sampling term is the solver's own between-block s.e. The kernel does not read `verification.functional_reference` (documentary), so 6.34e-06 is a self-report and not a measured error against ground truth.
    - As a check only, outside the score: the documentary reference is 0.0889207, so the solver's value differs by 2.3e-05 relative (2.1e-06 absolute, about 3.7 reported s.e. at seed 42). The reference is itself grid-limited near 1e-7. The other values on record scatter on both sides of it: the ladder's 20000-path hinge (0.08892382) is 3.1e-06 above, and the plan's own 100000-path value (0.08891881) is 1.9e-06 below. The mixed signs read as sampling scatter and not as bias, and the 3.7 s.e. at 400000 paths is one draw from a 16-block (15 d.o.f.) error bar. Against the 8% gate the margin is about 3500x in every case.
    - The 100000-path and 400000-path hinge values differ (0.08891881 vs 0.08892276, per the plan's own table), so the "constant, not an estimate" trap is not triggered.
- observed_order:          not measured (`orders_ok: "unresolved"`, `order_check: unresolved`); expected 0.5, band one-sided below the declared floor. Not scored on, and it costs the plan nothing by design. The abstention has two sources.
    - Component 1 (V): `detail.orders_ok.abstained` says both pathwise differences are at the roundoff scale (4.97e-16 against a floor of 2.25e-13). The scheme integrates this component exactly, since V depends only on the latents, which are bit-identical across CRN levels.
    - Component 0 (X): abstained by the `exact_sampling_components: 0` declaration. Its raw differences (s0 9.8e-16, s1 3.4e-15 against a floor of 1.03e-12) are also at roundoff, so the "orders" read in `per_component` (-1.80 and -2.35) are arithmetic noise and mean nothing about discretization.
    - Because the X differences are already at roundoff, the declaration hides nothing here. The log-step does consume the supplied `dW`; the kernel's abstention text says "draws its own randomness", which is not literally true of this plan but changes no outcome.
- weak_order:              indeterminate, at the noise floor (all three weak differences are ~1e-15 and flagged `used: false`)
- dynkin:                  ok. z = (1.31, 1.76, -0.45) on the three declared space-time-harmonic functions against the family-wise bar 2.43. The first seed landed 0.672 from the bar, so the check was replicated (`dynkin_replicated: true`) on 3 seeds with worst z (1.756, 0.755, 0.919), median z 0.919, pooled z 1.98 (agrees). The extrapolation order was `assumed_1` on all three because the finer residual difference is inside its own MC noise. What it does and does not establish: it ties X's diffusion to exactly the variance V accumulates, so a solver that gave V its own independent latents would fail it. It does not test the latent law (the moments do), and the generator is built from the spec's own placeholder `sigma2_probe`, which is exact only on these three functions.
- terminal_law:            not declared (the spec has no `terminal_law`; `terminal_law_ok: unavailable`)
- shape:                   X skewness 1.758 +/- 0.031, excess kurtosis 6.68 +/- 0.64. V skewness 0.0121 +/- 0.0031, excess kurtosis -0.297 +/- 0.0048. Reported only
- constraints:             gates all clean: `finite` 0.0, `positivity` -0.0 (neg_fraction 0, no negative X), `integrated_variance_range` 0.0 (V(1) inside [0.0100, 0.4565]). Non-gate invariants clean: `martingale` drift 3.96e-05 against bar 2.08e-03 (1.72 decades headroom); `estimator_stability` 1.76e-03 against bar 0.01 (0.754 decades, the worst headroom). `reported_moments_agree: true` (worst rel diff 2.5e-14, so `ddof=1` was used)
- accuracy seed study:     16 seeds, median graded variance error 3.52e-03 +/- 7.9e-04 (p10 2.4e-03, p90 7.2e-03, worst seed 1013 at 1.14e-02), all far inside 6%. The 2x-path refinement (800000 paths) read 3.73e-03 +/- 6.5e-03 and did not resolve a difference from the graded 1.53e-03 +/- 9.3e-03, which is expected when the true error is below the sampling floor. Moment-space discretization bias is 1.9e-12 of the tolerance (`moment_bias_actionable: false`)
- cross_plan_agreement:    unavailable (no comparable sibling entries); cross_check_ok unavailable (the spec declares no ordering relation). Neither counts for or against the plan
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments, the estimates are MC-resolved, Dynkin reached a verdict (`true`), and the order study's abstention is not counted against the plan. `certification.tier` is A. No `agent_cap` was applied. `SOLUTION.md` and `solver.py` agree (exact log-step with `dW` consumed, V by exact summation, 253-atom lattice summed out, LHS blocks, degree-4 polynomial CV with exact means), the solver hash matches the one scored, and the hinge is a genuine Monte-Carlo estimate over `num_paths`.
- cost:                    solve 9.5 s CPU at graded scale, peak 780 MB graded and 2137 MB in the ladder (52% of the 4096 MB budget). The whole evaluation took 993 s because the Dynkin ladder and the 16-seed study dominate. That exceeds the Bash tool's 600 s ceiling, so a foreground run cannot finish inside one call on this problem. Cost is a diagnostic and does not enter the ranking.

### Feedback for solver
- None

</review>
