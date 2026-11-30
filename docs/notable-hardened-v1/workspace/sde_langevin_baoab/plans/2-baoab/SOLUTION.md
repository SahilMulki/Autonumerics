---
id: 2
plan_slug: baoab
scheme: strang-hoh-exact-flow
scheme_family: strang-splitting
strategy: Strang splitting H-O-H of the Langevin generator. H is the exact flow of the Hamiltonian part (a rotation, solved in closed form), O is the exact Ornstein-Uhlenbeck friction/noise step driven by the supplied increment. Replaces the Verlet B/A half-steps of the earlier BAOAB version.
---

## SDE Reference

State Z = (q, p) = (X, Y), column order (q, p). One Brownian motion W, entering p only.

    dq = p dt
    dp = (-omega**2 * q - gamma * p) dt + sqrt(2*gamma/beta) dW
    (q, p)(0) = (1, 0)

Parameters: omega = 7.25, gamma = 1.0, beta = 1.0, q_0 = 1.0, p_0 = 0.0, T = 1.0.

- Drift: `[X[:, 1], -omega**2*X[:, 0] - gamma*X[:, 1]]`
- Diffusion matrix (constant, 2x1): `[[0.0], [sqrt(2*gamma/beta)]]`
- Noise structure: additive, single channel. Milstein is identical to Euler-Maruyama here.
- Force: `F(q) = -V'(q) = -omega**2 * q`

Exact terminal moments at T = 1 (from problem_spec.json `analytic_moments.values_at_T`):

| moment | value |
|---|---|
| mean q | 0.3871244628215 |
| mean p | -3.584260097576 |
| var q | 0.01152385009605 |
| var p | 0.6538688106293 |
| cov(q, p) | 0.004649936354081 |

Gates: variance relative error < 10%, mean relative error < 5% (both means are far from zero, so
both mean checks apply).

## Numerical Scheme

- **Method**: Strang splitting H-O-H with exact sub-flows. One step of size h:
  ```
  H(h/2): q' = cos(w h/2) q + sin(w h/2)/w p ;  p' = cos(w h/2) p - w sin(w h/2) q
  O:      p  = a*p + sqrt((1 - a**2)/beta) * (dW_n / sqrt(h)),   a = exp(-gamma*h)
  H(h/2): as above
  ```
  The O sub-step consumes the supplied increment `dW[:, n]`, one per step. No exact Gaussian
  transition is sampled: the H and O flows do not commute, so the composition carries a splitting
  error of weak order 2 and the step is a discretised scheme.
- **dt**: 0.04 (contract; Nt = 25), **num_paths**: 100000, **seed**: 42, **T**: 1.0
- **Expected strong order**: 1.0 (additive noise). **Expected weak order**: 2.0.

**Why this change (refine cycle, bias not sampling).** The graded variance carried a measured
discretisation bias worth 0.2385 of its tolerance. The carrier was the **B and A half-steps of
BAOAB**: the leapfrog (Verlet) kick/drift pair approximates the harmonic rotation by a map of
effective frequency w_eff != w. That is the phase error behind mean q (-3.11%) and the kinetic
temperature error behind var p (-2.15%). The O step was already exact, so it is not the floor. The
Hamiltonian part is linear, so its flow is a rotation known in closed form, and the sub-step can be
integrated exactly instead of to second order. Exact discrete moment recursion (no Monte Carlo) at
dt = 0.04, relative to the exact moments:

| moment | BAOAB (previous) | H-O-H exact flow |
|---|---|---|
| mean q | -3.111% | +0.065% |
| mean p | +0.770% | +0.042% |
| var q | +0.012% | -0.066% |
| var p | -2.155% | +0.040% |

At dt = 0.02 the new biases are 4x smaller (0.016%, 0.010%, -0.016%, 0.010%), still weak order 2:
the remaining error is the H/O commutator, not the phase. This is the floor of a symmetric
two-flow splitting at one noise increment per step; cutting it further needs the joint
(q, p) noise integral (a Levy-type sub-increment), which the contract does not supply and which
would amount to sampling the exact transition.

## Implementation Notes

- **Scheme family re-declared.** Before this cycle: `scheme: baoab`, `scheme_family: other`. Now:
  `scheme: strang-hoh-exact-flow`, `scheme_family: strang-splitting`, because the Verlet B/A
  sub-steps were replaced by the exact Hamiltonian flow. The plan slug `2-baoab` is kept only so
  the directory and `solver.scored.py` stay addressable.
- **Still a discretised time-stepping scheme.** One supplied increment per step, no fresh
  randomness, no exact law sampled. Do not declare `exact_sampling_components`.
  The previous solver is preserved as `solver.scored.py`.
- The O-step must use `dW[:, n]`, otherwise the common-random-number order study reads a strong
  order near zero.
- Use the exact OU coefficient `a = exp(-gamma*h)` and `sqrt((1-a**2)/beta)`.
- Do not substitute plain Euler-Maruyama (about 200% error in the mean at dt = 0.04).
- **Contract hooks:** `dW` given: use it exactly, `Nt = dW.shape[1]`, `dt = T/Nt`, no randomness.
  `dW` None: `rng = default_rng(seed)`, `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
  `observables`: trapezoid path integral `0.5*(phi(Z_prev)+phi(Z))*dt` on the (num_paths, 2) state.
- Return `terminal_paths` (num_paths, 2) in columns (q, p), `empirical_mean` and
  `empirical_variance` (ddof=1) as per-component lists, plus `num_paths`, `dt`, `T`.
- numpy and stdlib only. No work at import. No antithetic pairing (moments, not a payoff).
- The `shape` invariant repair is the evaluator's; no solver change is needed for it.

## Results

Run: `solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)` (Nt = 25, dt = 0.04), H-O-H exact flow.

| moment | empirical | exact | rel. error |
|---|---|---|---|
| mean q | 0.387090 | 0.387124 | -0.009% (tol 5%) |
| mean p | -3.588449 | -3.584260 | +0.12% (tol 5%) |
| var q | 0.0114820 | 0.0115239 | -0.36% (tol 10%) |
| var p | 0.661132 | 0.653869 | +1.11% (tol 10%) |
| cov(q, p) | 0.004760 | 0.004650 | (not gated) |

Empirical mean: [0.3870896, -3.5884491]; empirical variance (ddof=1): [0.01148202, 0.66113196].

The discrete bias is now <= 0.07% on every moment (previous run: mean q -3.11%, var p -2.15%). What
remains in the table is sampling noise at 100k paths (about 0.45% on the variances); the same seed
gave var p -1.11% before, with a -2.15% bias, i.e. +1.0% of noise, and gives +1.11% now with +0.04%
bias. Both hooks confirmed: `dW` is used exactly (`dt = T / dW.shape[1]`) and `observables` returns
`(num_paths,)` trapezoid path integrals under `path_integrals`.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic_unvalidated
estimated_rel_error: 0.0111
error_is_estimate: false
observed_order: 0.9928
observed_order_se: 0.0110
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0332
strong_rel_err_se: 1.790e-04
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: strang-splitting
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 9.224e-04
invariant_worst_headroom: 1.0351
reference_outcome: unavailable
mean_rel_err: 1.169e-03
variance_rel_err: 0.0111
moment_bias_binding: mean
moment_bias_frac_tol: 0.0142
moment_bias_actionable: false
order_check: true
mc_se_rel: 4.477e-03
resolved: true
dynkin_z: 55.9704
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: a993fea83a49c0dc89a8cd1b0d8fd2ed5cac3735959fbad1a8dc4dc13b742aa0
solve_time_s: 0.1510
wall_time_s: 34.4400
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**   (certified: false)

### Numerical Accuracy
- provenance:              analytic_unvalidated  (reference route: analytic_moments; Tier A-, `reference_outcome: unavailable`, so the closed form is taken on the spec's word and not validated against the moment ODE)
- mean_rel_err:            1.17e-03 worst (mean p) +/- 2.0 x 7.2e-04 relative s.e., against the 5% tolerance; mean q 9.0e-05 +/- 2.0 x 8.8e-04. Both inside noise
- variance_rel_err:        1.11e-02 worst (var p) +/- 2.0 x 4.48e-03, against the 10% tolerance; var q 3.63e-03 +/- 2.0 x 4.4e-03. The var p miss of 2.5 s.e. is sampling at seed 42, not bias: the ladder puts the graded step's variance bias at 0.098% of the value, and that shift is itself within noise (0.75 s.e.)
- mc_se_rel:               4.48e-03   resolved: true
- functional_rel_error:    not applicable (the spec declares no gated functional)
- observed_order:          0.993 +/- 0.011 strong (expected 1.0, one-sided below the declared floor; median 0.994). `strong_ok: true`, not shrinking-flagged. Strong error at dt0 is 3.32e-02 +/- 1.8e-04 (reverse-triangle bound 3.19e-02); the spec declares no `strong_rel_err_max`, so this is context and not a gate
- weak_order:              1.77 (x), 1.78 (x^2), tanh at the noise floor and not used; above the declared 1.0, flagged `weak_order_out_of_band`, never scored on. This is the design weak order of 2 for a symmetric splitting
- dynkin:                  unresolved (score 9, not 10; not a failure). Per-function z = -19.2 (X[:,0]), 0.93 (X[:,1]^2), 56.0 (tanh X[:,0]) against bar 2.43, one seed, `dynkin_replicated: false`. The residuals shrink at a clean second order (extrapolation orders 2.000, 2.032, 2.030; difference ratios 4.00, 4.09, 4.08) and the check was re-measured on 4 levels. It abstains because the Richardson limit moves between the coarse and fine windows by 31.7 s.e. (X[:,0], -2.6e-07 to -1.8e-08) and 75.6 s.e. (tanh, 1.7e-06 to 1.1e-07), so the levels are not in one asymptotic regime. The residuals themselves are 7e-05 and 5e-06 at the finest level. An abstention is not a marginal verdict, so more seeds cannot change it
- terminal_law:            ks_statistic 1.66e-03 vs ks_critical 2.83e-03 (standardized, parametric bootstrap), pass
- shape:                   skewness -0.0018 +/- 0.0076 (q), -0.0005 +/- 0.0077 (p); excess kurtosis -0.021 +/- 0.015 (q), +0.004 +/- 0.016 (p); all within 2 s.e. of the Gaussian values
- constraints:             finite: pass (gated). invariants: finite pass, shape pass, estimator_stability pass (drift 9.2e-04 against bar 1e-02, headroom 1.04 decades)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric, with a second cap at the same 9 -- the rubric's 9 row (every measurable check passed, Dynkin reached no verdict) and the certification ceiling (Tier A-: the reference check could not run). Closing the Dynkin abstention alone would not lift the score above 9

**What the Dynkin abstention is, and is not.** Everything the kernel could measure passed, and the paths are demonstrably from this SDE by other routes: the O-step in `solver.py` consumes `dW[:, n]` and draws nothing else, the strong order is 0.993 with common random numbers, the terminal law passes KS, and the reported moments agree with the kernel's recomputation to 1.6e-14. The generator check, which is the one that would distinguish this SDE from a process sharing its two moments, did not reach a verdict because a weak-order-2 scheme leaves a very small leading residual term and the next-order terms dominate the extrapolation. This is a property of the estimator on a second-order scheme, not of this solver, and it is not the signature of a wrong equation (that residual would not shrink about 4x per step halving, and the z would sit in the hundreds). No `agent_cap` is warranted: `SOLUTION.md` describes H-O-H with exact Hamiltonian flow and `solver.py` implements exactly that.

**Measured improvement over the earlier BAOAB version of this plan.** The graded moment bias is now 0.0142 of its tolerance (mean, 0.071% of the value) and `moment_bias_actionable: false`; the previous version was at 0.2385 of tolerance on the variance and 3.1% on mean q. The predicted effect of replacing the Verlet half-steps by the exact rotation is confirmed by the ladder.

### Feedback for solver
- Nothing in `solver.py` needs to change, and I recommend no change. It uses the supplied `dW` exactly with `Nt = dW.shape[1]` and `dt = T/Nt`, uses `ddof=1`, returns `terminal_paths` as (num_paths, 2) in (q, p) order, and the exact OU coefficient `a = exp(-gamma*h)`. `scheme_family: strang-splitting` with no `exact_sampling_components` is the right declaration: the step is discretised and consumes the increments, and a strong order of 0.993 confirms it. Do not add an `exact_sampling_components` line; the near-unit order says it would be wrong here.
- Why the score is 9 and not 10, none of it the solver's to fix: (1) the Dynkin window-agreement check abstains on this second-order scheme. Do not respond by degrading the scheme to a lower order to make the residual larger; the moments would get worse and the abstention is the estimator's. (2) `reference_outcome: unavailable`, so provenance stays `analytic_unvalidated` and Tier A- caps at 9 regardless of (1).
- Margin: the binding moment is now var p at 1.11% of a 10% tolerance (sampling, 2.5 s.e. at seed 42); the discretisation bias on every graded moment is at most 0.1% of the value. There is wide headroom and no accuracy action available or needed.

### Report for formulator / conductor (not the solver)
- **Formulator defect, already recorded as requirement R9.** A moment-ODE surrogate was declared and closes exactly (`verification.moment_ode`, `applies_to_component: 1`, `closes_exactly: true`), and the spec's per-component closed forms agree with it to 6e-14, but the kernel's reference check pairs only the scalar `mean_expression` / `variance_expression` with `mean_from` / `variance_from`, so `surrogate_ok` and `reference_outcome` both read `unavailable` and Tier A is not reached. A reference was recoverable and the spec's vocabulary did not carry it. Neither number moved; the cost is a cap of 9 on every plan for this problem.
- The `shape` invariant that failed to evaluate on the previous pass (`NameError: terminal_paths`) now evaluates and passes (drift 0, headroom 6.0), so it no longer contributes a cap.

</review>
