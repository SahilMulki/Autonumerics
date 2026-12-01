---
id: 2
plan_slug: rotation-ou-splitting
scheme: strang-splitting-rotation-ou
scheme_family: other
strategy: Strang splitting of the Langevin generator into the undamped harmonic flow (an exact rotation) and the friction plus noise flow (an exact OU step in p driven by the supplied increment), in the order R(h/2) O(h) R(h/2).
---

## SDE Reference

State Z = (q, p), column order (q, p). One scalar Brownian motion W, entering the p equation only.

    dq = p dt
    dp = ( -omega^2 q - gamma p ) dt + sqrt(2 gamma / beta) dW,     (q, p)(0) = (1, 0)

- omega = 7.25, gamma = 1.0, beta = 1.0, q_0 = 1.0, p_0 = 0.0, T = 1.0
- Matrix form: dZ = A Z dt + b dW, with A = [[0, 1], [-omega^2, -gamma]], b = [0, sqrt(2 gamma/beta)] = [0, sqrt(2)]
- Noise: additive (diffusion constant), noise_dimension 1, so the Milstein correction is identically zero
- Drift eigenvalues -gamma/2 +/- i w_d = -0.5 +/- 7.23273 i, w_d = sqrt(omega^2 - gamma^2/4); omega*dt = 0.29 at the graded step
- Graded moments at T = 1 (closed form, `analytic_moments`): E[q] = 0.38712446282155, E[p] = -3.58426009757559, Var q = 0.011523850096, Var p = 0.6538688106293
- Gates: mean relative error < 5% on both components (neither mean is within 0.01 of zero), variance relative error < 10%
- Contract call: `solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)`; `Nt = max(1, round(T/dt)) = 25`, `dt = T/Nt`

## Numerical Scheme

- **Method**: symmetric (Strang) operator splitting `R(h/2) O(h) R(h/2)`. R is the exact flow of the undamped harmonic oscillator `dq = p dt, dp = -omega^2 q dt`, a rotation in phase space. O is the friction plus noise sub-flow `dp = -gamma p dt + sqrt(2 gamma/beta) dW`, an OU step in p driven by the supplied increment.
- **dt**: 0.04 (the contract step; Nt = 25). Do not change it: the contract fixes it.
- **num_paths**: 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none (additive noise, dG/dX = 0)
- **Expected strong order**: 1.0 (the spec declares a floor of 1.0 for additive noise)
- **Expected weak order**: 2.0 (symmetric splitting)
- **Reference for scoring**: analytic moments (closed form) and the exact moment ODE

### Update (per step, h = dt, vectorised over paths)

Precompute `cR = cos(omega h/2)`, `sR = sin(omega h/2)`, `c = exp(-gamma h)` and `sig_O = sqrt((1 - c^2)/beta)`.

1. **R(h/2)**: `q, p = cR*q + (sR/omega)*p,  -omega*sR*q + cR*p`. Use the old q and p on both right-hand sides: assign simultaneously.
2. **O(h)**: `p = c*p + sig_O * (dW_n / sqrt(h))`. The standardised increment `xi_n = dW_n/sqrt(h)` is the step's own N(0,1), taken from the supplied `dW`. Do not draw a fresh normal here; that would break the CRN order study.
3. **R(h/2)**: same as step 1.

The O sub-step is an OU step in p with friction `c = exp(-gamma h)`. Its noise amplitude `sqrt((1-c^2)/beta)` reduces to `sqrt(2 gamma h/beta)` as h -> 0, so the noise is driven by the same increment the evaluator supplies. The scheme as a whole is a discretisation. The splitting error is O(h^2) in the moments. The joint (q, p) transition is not the exact Gaussian law: each step injects rank-one noise through `R(h/2) @ [0, sig_O]`.

### Predicted dt-bias (plan-creator, from the scheme's exact mean/covariance recursion, no Monte Carlo)

| dt | E[q] | E[p] | Var q | Var p |
|---|---|---|---|---|
| 0.04 | +0.0651% | -0.0416% | -0.0658% | +0.0403% |
| 0.02 | +0.0161% | -0.0103% | -0.0163% | +0.0100% |

At the contract step the bias is below the 1e5-path Monte Carlo error of the variance (about 0.45%). The ratio of 4 per halving of h confirms weak order 2. The solver should reproduce the dt = 0.04 row from the deterministic recursion before running Monte Carlo. The one-step map is `M = R O R` with noise vector `v = R(h/2) @ [0, sig_O]`; iterate `m <- M m`, `C <- M C M^T + v v^T`.

## Implementation Notes

- The rotation uses the **undamped** frequency `omega`, not `w_d`. The damping lives entirely in the O step.
- Order matters for accuracy: `R O R` is symmetric and second order. A Lie splitting `R(h) O(h)` is first order and should not be used.
- **Contract.** `def solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None) -> dict`. When `dW is None`: `Nt = max(1, round(T/dt))`, `dt = T/Nt`, `rng = np.random.default_rng(seed)`, `dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))`. When `dW` is supplied (the CRN order study): use it exactly, take `Nt` from `dW.shape[1]`, set `dt = T/Nt`, and draw no randomness of your own. Accept both shapes `(num_paths, Nt)` and `(num_paths, Nt, 1)` (squeeze the trailing axis). The spec declares no `sub_increments_per_step`, so no `dW_sub` is passed.
- **Return** `terminal_paths` of shape `(num_paths, 2)` in column order (q, p); `empirical_mean` as a list of 2 floats; `empirical_variance` as a list of 2 floats with `ddof=1`; plus `num_paths`, `dt`, `T`. When `observables` is given, accumulate the trapezoid path integral `0.5*(phi(Z_prev) + phi(Z))*dt` per step, with `phi` evaluated on the `(num_paths, 2)` state array, and return it under `path_integrals`. This is for the Dynkin check; the spec's test functions are `X[:,0]`, `X[:,1]**2`, `X[:,0]*X[:,1]` and `np.tanh(X[:,1])`.
- **Required by the problem statement:** a discretised time-stepping scheme, stepped at the given `dt` and consuming the supplied increments one per step. Do not draw from the exact terminal law, or from the exact one-step bivariate Gaussian transition. This scheme steps with `dW` and does not sample that law, so **do not declare `exact_sampling_components`**. Every component consumes the supplied increments, and the CRN strong-order study must see that.
- **No antithetic variates.** The binding Monte Carlo term is the sampling error of the *variance*: about 0.45% relative at 1e5 paths, against roughly 0.09% for the q mean and 0.02% for the p mean. On a linear Gaussian system the two members of an antithetic pair have identical squared deviations. Antithetics would therefore make the mean exact but raise the variance estimator's error by sqrt(2). The problem prices no payoff, so the variance-reduction rule does not apply.
- Vectorise over paths: loop over the 25 steps, never over paths. Use numpy and the standard library only. Do no work at import time.
- **Reference for scoring:** analytic moments (`analytic_moments`, cross-checked against the exactly closing moment ODE in `verification.moment_ode`), plus the KS shape test against `verification.terminal_law` (both marginals normal).

## Results

Run: `solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)` (Nt = 25), Strang `R(h/2) O(h) R(h/2)`, O step driven by the supplied increment.

| Quantity | Empirical | Exact | Rel. error |
|---|---|---|---|
| E[q] | 0.387090 | 0.387124 | 0.009% |
| E[p] | -3.588449 | -3.584260 | 0.117% |
| Var q | 0.01148202 | 0.01152385 | 0.363% |
| Var p | 0.66113196 | 0.65386881 | 1.111% |

All four are inside the gates (mean < 5%, variance < 10%). The Var p offset is about 2.4 Monte Carlo standard errors (se about 0.45%), against a predicted dt-bias of 0.04%. Both hooks were checked: an explicit `dW` of shape (1000, 25) gives dt = 0.04, and a one-entry `observables` dict returns `path_integrals` of shape (1000,). A `(num_paths, Nt, 1)` `dW` is squeezed. No `dW_sub` is passed, since the spec declares none.

**Refine cycle 2 (solver unchanged).** The evaluator scored 9 (analytic), uncertified only because the Dynkin check abstained (unresolved) on phi = q. It named no solver defect: moments, shape, strong order (0.993 / 1.001) and constraints all pass, and the other three Dynkin functions are clean. Its residual on q has a clean measured rate of 2.00, but the extrapolated limit differs between the coarse and fine windows (about 1.8e-08 against a 9.3e-10 standard error). That is a property of the check on this smooth, nearly noiseless O(dt^2) residual, not a generator violation. The review says not to alter the scheme, `dt` or `num_paths` to move the abstention, and the contract fixes the last two. `solver.py` is therefore left as is. A rerun at the contract call reproduced the table above bit for bit (E[q] 0.387090, E[p] -3.588449, Var q 0.01148202, Var p 0.66113196).

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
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
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 3.332e-03
invariant_worst_headroom: 0.4773
reference_outcome: validated
mean_rel_err: 1.169e-03
variance_rel_err: 0.0111
moment_bias_binding: mean
moment_bias_frac_tol: 0.0142
moment_bias_actionable: false
order_check: true
mc_se_rel: 4.477e-03
resolved: true
dynkin_z: 19.2120
dynkin_bar: 2.5310
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 8498c97e6efd189dedc51649a0ec0b6f8b80b7578f64867cd691ea786428c54b
solve_time_s: 0.1580
wall_time_s: 44.2200
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**  (certified: false; bound by the rubric's 9 row, not by any accuracy or scheme finding)

Summary: every measurable check passes, `solver.py` implements the scheme `SOLUTION.md` describes, and the plan stops at 9 only because the Dynkin generator check abstained on one of its four test functions (`X[:, 0]`, i.e. q). The abstention is a property of the check on this problem, not a defect in the solver. This is a re-run of the kernel on an unchanged solver (sha256 8498c97e...) and it reproduces the previous pass: same score, same checks, same Dynkin numbers.

### Numerical Accuracy
- provenance:              analytic  (route: analytic_moments, `reference_outcome: validated`, closed form checked against the spec's own moment ODE; `surrogate_ok: unavailable` because no surrogate was needed on Path A)
- mean_rel_err:            q 9.0e-05 +/- 2.0 x 8.75e-04 (se_rel); p 1.169e-03 +/- 2.0 x 7.17e-04. Gate 5%, both far inside
- variance_rel_err:        q 3.63e-03 +/- 2.0 x 4.43e-03; p 1.111e-02 +/- 2.0 x 4.53e-03. Gate 10%, both far inside. The p-variance offset is 2.45 standard errors, which is Monte Carlo noise at the fixed seed and not bias: the scheme's deterministic mean/covariance recursion (re-derived here, no sampling) gives a p-variance bias of +0.040% at dt = 0.04 and +0.010% at dt = 0.02, 28x smaller than the offset. The kernel's own ladder bias read (`moment_bias`, taken on component q at 20000 paths) puts the variance bias at 9.8e-04 relative with `real: false` (shift 0.75 s.e.)
- mc_se_rel:               4.48e-03   resolved: true (ci_mult 2.0 x se against the 0.5 x tolerance bar, 100000 paths)
- functional_rel_error:    not declared by this spec (`functionals_ok: unavailable`), so no bias/sampling split applies. The moment bias that binds is the q mean at 7.1e-04 relative (shift 3.95 s.e., `real: true`) which is 1.4% of its 5% tolerance, `moment_bias_actionable: false`. It matches the plan's predicted +0.065% to within 0.006 percentage points
- observed_order:          0.9928 +/- 0.0110 on q (median-based 0.9942), expected 1.0, one-sided band: only a shortfall counts, and 0.007 below the floor is far inside the 0.4 band. The strong errors shrink (s0 = 6.42e-03, s1 = 3.22e-03), so the solver consumes the supplied `dW`
- strong error:            strong_rel_err 0.0332 +/- 1.8e-04 (self-convergence at dt0), reverse-triangle bound 0.0319 at order 0.984. Ungated: the spec declares no `strong_rel_err_max`
- weak_order:              reported, never scored. q reads 1.77 from two usable test functions (1.76, 1.78; `tanh` at the noise floor), above the 1.75 upper limit, so `weak_order_out_of_band`. Noise-limited and not evidence against the plan; the plan claims weak order 2 and the Dynkin residuals' measured rates (2.00 to 2.04) agree with it
- dynkin:                  **unresolved** (not a pass, not a failure), 4 levels, 1 seed, `dynkin_replicated: false` (the outcome is an abstention, which more seeds cannot change, so this is not a marginal verdict). Against the 2.53 family-wise bar, three of four test functions are clean: `X[:, 1]**2` z = +0.93, `X[:, 0]*X[:, 1]` z = -1.08, `np.tanh(X[:, 1])` z = -0.75, with measured rates 2.03, 2.04 and 2.90. The fourth, `X[:, 0]`, has residuals -4.30e-03 / -1.07e-03 / -2.69e-04 / -6.71e-05 over the four levels at a clean measured rate of 2.0003 (difference ratio 4.001), but its extrapolated limit moves from -2.56e-07 (coarse window) to -1.78e-08 (fine window), 31.7 paired standard errors apart. The z = -19.2 in the metrics is the unreconciled fine-window leftover of 1.8e-08 against a 9.3e-10 standard error. A real generator violation is a dt-independent offset and would extrapolate to the same number in both windows, and a residual this small (about 4e-05 of the 0.387 terminal mean) shrinking by 4.0x per halving is not one. The kernel's one-line certification text says the rate is "outside the band", but the detail shows the rates are in band and the window disagreement is the cause. This is the case `verification_manual.md` section 20 tabulates for a Langevin splitting on q
- terminal_law:            KS 1.66e-03 (p) and 1.63e-03 (q) against a critical value of 2.83e-03 (standardized, parametric bootstrap), both pass
- shape:                   q skewness -0.0018 +/- 0.0076, excess kurtosis -0.021 +/- 0.0149; p skewness -0.0005 +/- 0.0077, excess kurtosis +0.004 +/- 0.0157. All within 2 s.e. of Gaussian
- constraints:             `finite` true (drift 0, bar 1e-08); `estimator_stability` true (0.00333 against a 0.01 bar, 0.48 decades of headroom); `gate_violation: false`
- reported_moments_agree:  true (worst relative difference 1.6e-14, so `ddof=1` is correct)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Everything measurable passed and the generator check reached no verdict; exact terminal moments cannot establish that the paths came from this SDE, so the rubric prices the missing verdict at 9. The certification tier alone would allow 10 (Tier A). Quality index 0.665, 0.95 decades of headroom on the variance gate (the 0.90-decade MC ceiling at 100000 paths applies)

### Checks on the claim
- `SOLUTION.md` describes Strang `R(h/2) O(h) R(h/2)` with the O step driven by the supplied increment. `solver.py` implements exactly that: rotation by the undamped `omega`, `p = c*p + sig_O*(dW[:, n]/sqrt(h))`, no fresh randomness. No agent cap was applied.
- `scheme_family: other` with no `exact_sampling_components` is correct and is the right call. The step consumes `dW` and the order study confirms it (0.993 on q, not near zero), so `summary.undeclared_exact_sampling` is absent and no declaration is missing. This is the case in which a near-zero order would have been a real defect, and it did not occur.
- The spec's exclusion of sampling the exact law is respected: KS passes and the strong order is about 1, which is what a stepped scheme reads and what an exact sampler would not.
- No formulator defect found. The closed form is validated and Path A needs no surrogate, so the missing surrogate is not a lost reference.

### Feedback for solver
- No code change is needed. Nothing the kernel measured points at `solver.py`: the moments, shape, strong order and constraints all pass with margin, and the three Dynkin functions that resolved are clean.
- The only thing between this plan and 10 is the q test function's Dynkin abstention. It comes from a smooth, nearly noiseless O(dt^2) residual whose two-window extrapolation leaves a remnant larger than its own tiny standard error. Do not alter the scheme, the step or the sub-step order to chase it: refining does not help because the error bar shrinks as fast as the remnant, and the contract fixes `dt` and `num_paths` regardless. Changing a correct scheme to move an abstention would trade real accuracy for a check artifact.
- Raising `num_paths` would not help any line in this review: every moment is MC-resolved at 100000 paths. The only z above 1 is the unreconciled q remnant, which is not a sampling quantity.
- Spec-side observation, not a solver matter: the `X[:, 0]` test function is the one whose residual is smooth enough to defeat the two-window agreement test, and it is the function section 20 itself names for this case. Whether a different function of q would resolve was not measured here. For the formulator to weigh; the solver should not act on it.

</review>
