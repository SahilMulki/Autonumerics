---
id: 2
plan_slug: reciprocal-alfonsi-implicit
scheme: strang-split-exact-linear-trapezoid-reciprocal
scheme_family: strang-splitting
strategy: Step Y = sqrt(U) = V**(-1/2) by Strang splitting -- exact linear half-flows Y -> Y*exp(-a*dt/4) on each side of a trapezoidal (Crank-Nicolson) closed-form-root step for the c/Y drift plus the noise.
---

## SDE Reference

    dV = kappa * V * (theta - V) dt + epsilon * V**1.5 dW,    V(0) = 0.15,   t in [0, 0.1]

| parameter | value |
|---|---|
| X_0 = V(0) | 0.15 |
| kappa | 22.84 |
| theta | 0.218 |
| epsilon | 8.56 |
| T | 0.1 |

- drift f(V) = kappa*V*(theta - V); diffusion g(V) = epsilon*V**1.5
- Milstein correction in V (from the spec, for reference): 0.75*epsilon**2*V_n**2*(dW**2 - dt)
- Graded (functionals dict): `inv_var_mean` = E[1/V(T)] (rel tol 5%), `inv_var_variance` = Var[1/V(T)], ddof=1 (rel tol 10%).
- `terminal_paths` must be V(T) itself, shape (num_paths,), every entry finite and strictly positive.

### Coordinate change used by this plan

U = 1/V is CIR (Ito): `dU = (beta - a*U) dt - epsilon*sqrt(U) dW`, with `a = kappa*theta = 4.97912`, `beta = kappa + epsilon**2 = 96.1136`. With Y = sqrt(U):

    dY = [ c/Y - (a/2) Y ] dt - (epsilon/2) dW,   c = (4*beta - epsilon**2)/8 = 38.8976 > 0

## Numerical Scheme

- **Method (revised)**: Strang splitting of dY = [c/Y - (a/2) Y] dt - (eps/2) dW, with a = kappa*theta, c = 38.8976:
  - A: dY = -(a/2) Y dt, exact flow, half step on each side: `Y -> Y * exp(-a*dt/4)`.
  - B: dY = (c/Y) dt - (eps/2) dW, trapezoidal in c/Y with the full `dW_n`:
    `Y1 = r + hc/Y1`, `hc = c*dt/2`, `r = Y0 - 0.5*eps*dW + hc/Y0`, i.e. `Y1^2 - r Y1 - hc = 0`, positive root `0.5*(r + sqrt(r^2 + 4 hc))` (conjugate form `2 hc/(sqrt(.) - r)` when r < 0).
  - Return `U = Y**2`, `V = 1/U`.
- **What changed (feedback on the 12% variance bias)**: previously `scheme_family: milstein` (Alfonsi drift-implicit square-root step, which treated BOTH the linear part `-aY/2` implicitly, divide by `1 + a dt/2`, and `c/Y` by backward Euler). The sub-steps carrying the O(dt) bias were these two: the implicit-Euler linear drift (its flow is `exp(-a dt/2)`, not `1/(1+a dt/2)`; the leading error is `(a dt)^2/8` per step) and the backward-Euler `c/Y`. The linear part is now exact (Strang half-flows) and `c/Y` is trapezoidal (2nd order) instead of backward Euler. Because this changes what the scheme is, `scheme_family` is now `strang-splitting` (was `milstein`). Noise enters only through the Gaussian increment, so the family's Milstein correction is no longer the organising idea; the scheme is a discretised time-stepping scheme consuming every dW increment.
- **Measured (common-random-number ladder, 400000 paths, vs exact moments of U)**: Alfonsi-implicit at Nt = 4 / 8 / 16 / 64: mean -3.3% / -1.8% / -1.0% / -0.35%, variance -12.4% / -6.5% / -3.6% / -1.1% (first order). Strang + trapezoid: mean +0.02% / -0.11% / -0.16% / -0.13%, variance +0.4% / +0.1% / -0.3% / -0.3% (residual at the 0.3% level is sampling noise of the 400000-path estimate). Intermediate candidates: Strang with backward-Euler middle (variance -8.1% at Nt = 4, only half the gain) and exact full-step linear flow + backward-Euler c/Y (+0.6%).
- **dt**: 0.025 (contract step; Nt = max(1, round(T/dt)) = 4, dt = T/Nt). Do not hardcode another step.
- **num_paths**: 200000 graded call, 50000 second call (spec default 50000)
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 0.1
- **Expected strong order**: 1.0; **expected weak order**: 1.0 or better (observed ladder bias is flat from Nt = 4 to 64 at the noise level).
- **Reference for scoring**: none on V -- self-convergence on the dt ladder for the gated functionals, plus the ungated martingale invariants E[1/V_T] = 11.622786285052442 and E[1/V_T^2] = 180.3242675039887.

## Implementation Notes

- **Positivity, unconditionally.** Y > 0 stays positive under the exp factor; the B-step quadratic has constant term -hc < 0 so its positive root exists and is > 0 for any r. No clipping, flooring or abs.
- **Numerical form of the root**: conjugate form when r < 0 to avoid cancellation.
- **Initial condition**: Y_0 = sqrt(1/0.15).
- **dW hook**: when `dW` is supplied (shape (num_paths, Nt), scaled by sqrt(dt)), use it exactly, take Nt from its shape, draw no randomness. Otherwise one block `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`. Every increment is consumed, so do NOT declare `exact_sampling_components`.
- **observables hook**: trapezoid path integral of each phi on V = 1/Y^2 at the step endpoints (the half-flow is part of the step).
- **Functionals**: from U directly: `inv_var_mean = mean(U)`, `inv_var_variance = var(U, ddof=1)`; `functional_se` returned (`std(U)/sqrt(M)`, and `sqrt((mean((U-Ubar)**4) - s2**2)/M)` for the variance).
- `empirical_mean` / `empirical_variance` of V are required but ungraded and noisy (V has an infinite 4th moment).
- Plain iid Monte Carlo; no antithetics or control variates.
- No exact terminal-law sampling; no barrier. No work at import; numpy + stdlib only.

## Results

Run: `uv run python workspace/sde_three_halves_vol/plans/2-reciprocal-alfonsi-implicit/solver.py`, seed 42, dt = 0.025 (Nt = 4), T = 0.1. Both hooks (`dW`, `observables`) confirmed working.

| num_paths | empirical_mean (V) | empirical_variance (V) | inv_var_mean (exact 11.62279) | inv_var_variance (exact 45.23511) |
|---|---|---|---|---|
| 200000 | 0.132946 | 0.021214 | 11.64712 +- 0.01510 (+0.21%) | 45.57696 +- 0.19375 (+0.76%) |
| 50000 | 0.132819 | 0.021639 | 11.66152 +- 0.03013 (+0.33%) | 45.38745 +- 0.37718 (+0.34%) |

- All terminal V finite and strictly positive (min V = 0.0161 at 200000 paths); no clipping.
- Both functionals now inside their gates against the exact values (mean 0.21% vs 5%, variance 0.76% vs 10%), versus -3.1% / -12.1% for the previous Alfonsi-implicit version. Remaining deviation is sampling-sized (variance 0.76% = 1.8 SE).
- The two path counts agree within sampling noise and differ.
- (V's own empirical mean/variance are ungraded; the V variance changed from 0.0124 to 0.0212 because the old scheme's variance bias was large.)

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: manufactured_partial
estimated_rel_error: 7.841e-03
error_is_estimate: true
observed_order: 0.8578
observed_order_se: 0.0591
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.1132
strong_rel_err_se: 3.988e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: strang-splitting
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 1.0534
invariant_worst_headroom: 0.1877
functional_name: inv_var_variance
functional_rel_tol: 0.1000
functional_rel_error: 8.446e-03
functional_bias_rel: 1.359e-04
functional_se_rel: 8.310e-03
functional_limited_by: sampling
moment_bias_binding: mean
moment_bias_frac_tol: 0.2364
moment_bias_actionable: true
order_check: true
mc_se_rel: 0.0799
resolved: false
dynkin_z: 0.3699
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: cef0b0c89f78b54e91227fc3ef5992150d2b9a767b05a5f5c761e4f35cc31441
solve_time_s: 0.1070
wall_time_s: 1.3900
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**   (certified: false)

### Numerical Accuracy
- provenance:              manufactured_partial  (reference route: none. `moment_ode`, `kolmogorov` and `stationary_density` were all attempted and unavailable; the one circularity break is a clean D1/Dynkin against the spec's own generator)
- mean_rel_err:            `unavailable` on V -- no reference for the moments of V, and problem.md does not grade them. Kernel's V mean 0.132819 +/- 2 x 0.000658 (50 000 paths)
- variance_rel_err:        `unavailable` on V. Kernel's V variance 0.021639 +/- 2 x 0.001730
- mc_se_rel:               0.0799   resolved: `unavailable` (the check's own reason: "no reference variance to resolve against"; the metrics line prints this as `false`). This is the V-variance estimate, and V has an infinite fourth moment (terminal skewness 11.0 +/- 2.4, excess kurtosis 317 +/- 143). It is not a solver defect and it is not what the problem grades. It does **not** mean "raise `num_paths`"
- functional_rel_error:    0.00845 against functional_rel_tol 0.1000 on `inv_var_variance`  (bias 1.36e-4 + sampling 8.31e-3 -> limited by **sampling**, binding functional `inv_var_variance`). The other functional, `inv_var_mean`, ladder error 6.9e-5 against 0.05. Both ladder outcomes `clean`
- against the exact references (my own comparison, not a kernel check -- the gated functional check is a dt-ladder self-convergence and takes no reference value, spec R10): the solver's own reported functionals, reproduced by running `solver.py`, at dt = 0.025, seed 42:

  | paths | `inv_var_mean` (exact 11.622786) | `inv_var_variance` (exact 45.235106) |
  |---|---|---|
  | 200 000 | 11.64712 +/- 2 x 0.01510, +0.209% | 45.57696 +/- 2 x 0.19375, +0.756% |
  | 50 000 (the kernel's run) | 11.66152 +/- 2 x 0.03013, +0.333% | 45.38745 +/- 2 x 0.37718, +0.337% |

  Errors are 0.2-0.3% against 5% and 0.3-0.8% against 10%, each inside one standard error of sampling (the 200k variance is 1.75 SE high, in range). The previous version of this plan read -3.0% / -12.1% on the same quantities; the dt bias that failed the variance gate is gone
- observed_order:          0.858 +/- 0.059 strong (mean-based, 3-level CRN ladder at 20 000 paths, in V; floor 0.5 from the spec, design order 0.5, one-sided band). Median-pathwise order 0.972. The plan's own claim is 1.0: the mean-based figure is 2.4 SE below it, the median-pathwise one is consistent with it, and only the 0.5 floor is scored. `orders_ok: true`
- strong_rel_err:          0.1132 +/- 0.0040 in V at dt0, `strong_rel_err_gated: false` (the spec sets no `strong_rel_err_max`). Its bound is `unavailable`: the three-level fit reads 0.411 +/- 0.229, whose lower end (-0.046) leaves the 1/(1 - 2^-p) factor unconditioned. A property of a heavy-tailed coordinate and a three-point fit, not scored
- weak_order:              indeterminate -- at the noise floor or not shrinking on all three test functions (x, x^2, tanh)
- dynkin:                  ok. Worst z = 0.37 against family-wise bar 2.43 (per function 0.37 / -0.19 / 0.05 on 1/X, 1/X^2, X/(1+X)); one seed (42), not replicated because |z - bar| = 2.06 is outside the 0.7 margin, so the verdict is not seed-sensitive. Residual extrapolation orders measured at 1.65 / 1.83 / 2.43. What it does not establish: the generator is built from the spec's own drift and diffusion, so a drift mis-transcribed from problem.md would fool it
- terminal_law:            not declared
- shape:                   skewness 11.02 +/- 2.38, excess kurtosis 317 +/- 143 (V, 50 000 paths)
- constraints:             finite: ok (0); strict_positivity: ok (neg_fraction 0; min V 0.0161 at 200k, 0.0181 at 50k; no clipping); martingale (ungated): ok, drift 1.053 against bar 6.454 (0.79 decades headroom; the spec declares two entries under this name and the kernel reports one outcome, which matches the 1/X**2 entry: 45.387 + 11.662^2 = 181.4 against 180.32); estimator_stability (ungated): ok, 0.0065 against 0.01 (0.19 decades headroom, the tightest of the five, driven by V's infinite fourth moment). `invariants_ok: true`
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric -- "no surrogate: the orders, Dynkin and the constraints all hold and the Richardson moments are stable across the ladder"; the certification cap is also 9 ("one circularity break (D1 against a validated operator); no Tier-B evidence", tier C). `certified: false` with `gates_clean: true`; the kernel gives no further reason and I have not reconstructed one. Its headroom statistic reads -0.204 decades

**Skip vocabulary used above:** `unavailable` for `surrogate_ok`, `moments_ok`, `variance_ok`, `resolved`, `cross_check_ok` -- the inputs do not exist, which is neither a pass nor a failure. `weak_order` abstains (noise floor), also not a failure. `cross_plan_agreement` is `unavailable`: both recorded comparisons are **stale** ("a solver.py changed since the comparison"), they were made against the previous version of this solver and say nothing about this one. `provenance_as_expected: false` (spec expected `self_convergence`, reached `manufactured_partial` because D1 came back clean) is not a solver defect and is not scored on. `resolved: unavailable` is **not** MC-inconclusive on the graded quantity: the graded functional is sampling-limited at 0.83% against a 10% gate.

### Why 9 and not 10
The ceiling here is the evidence, not the solver. With no surrogate route and no Tier-B check, one circularity break (D1) buys the 8-9 band and the rubric's top row is 9. Nothing in `solver.py` would move it. Within that, the accuracy on the graded functionals is comfortable: 0.84% against 10% on the binding one.

### Feedback for solver
- **No change required for the score.** The 9 is the cap for this evidence path. The prior pass's defect (dt bias of -12% on `inv_var_variance`) is fixed: bias term 1.4e-4 against sampling 8.3e-3, and the exact-reference comparison above is inside 1%.
- **Do not add paths for accuracy.** `functional_limited_by: sampling` at 0.83% against 10%: there is nothing to buy. More paths would only narrow an error bar that is already 12x inside the gate.
- **Source and write-up agree, so no cap applies.** `solver.py` is the Strang composition `exp(A dt/2) o B o exp(A dt/2)` with the exact linear half-flow and a closed-form positive root for the trapezoidal `c/Y` step, as SOLUTION.md describes. It takes `Nt` from `dW.shape[1]`, draws nothing of its own when `dW` is supplied, and consumes every increment, so correctly no `exact_sampling_components`. Positivity holds by construction, so the `state_clip` scan has nothing to flag. Keep it that way.
- **Housekeeping, not scored:** the plan directory and `plan_slug` still read `reciprocal-alfonsi-implicit`, and the solver module docstring still says "Previously (scheme_family milstein) the linear part was treated implicitly (Alfonsi)". The scheme is no longer Alfonsi. The docstring's `Z` formula for step B also differs from the code, which writes `r = Y - eps*dW/2 + hc/Y` (the form SOLUTION.md gives).
- **The plan claims strong order 1.0; the kernel scores against 0.5.** The mean-based estimate is 0.858 +/- 0.059 and the median-pathwise 0.972. If you want the claim to stand, the pathwise figure is what supports it; the mean-based one is pulled down by V's heavy tail. This is measured in V, whereas the scheme steps in Y = V^(-1/2). No action needed for the check, which passes at the floor of 0.5.
- **Report-only on V:** `moment_bias_binding: mean`, bias 1.18% of the V mean (0.24 of its 5% tolerance, 2.6 SE), and V's variance shift 24.9% of its value is judged `real: false` (1.86 SE) because the V-variance is noise-dominated by the infinite fourth moment. problem.md does not grade V's moments, so ignore both when deciding what to change.
- **Reproducibility:** the two functionals differ across the 200k and 50k calls and agree within the sampling noise the two counts imply (variance gap 0.19 on a combined SE of about 0.42), as problem.md requires; the kernel does not check that (spec R26).

### For the formulator (not the solver)
- **A real exact reference existed and could not be declared as one.** E[1/V_T] = 11.622786 and Var[1/V_T] = 45.235106 are exact (CIR law of U = 1/V, cross-checked three ways in the spec). The kernel's `surrogate_ok` attempted `moment_ode`, `kolmogorov` and `stationary_density` and found none, because the closing moment hierarchy is for U, which is not a declared state component. The formulator recorded this honestly (R10, `ambiguous`) and the three rejections are argued in the spec's own notes, so I do not classify it as an omission. It is a vocabulary gap: the gated functionals are self-convergence only, and the exact values reach the kernel only as **ungated** martingale invariants. The consequence is that a plan can score 9 here while failing the problem's own 5% / 10% grade, which the previous version of this very plan did (-12.1% on the variance, score 9). For this solver it makes no difference.
- Two invariant entries share the name `martingale`; the kernel reports one outcome for them (R10's stated ambiguity).

</review>
