---
id: 3
plan_slug: baoab
scheme: baoab
scheme_family: strang-splitting
strategy: Strang splitting H(h/2) O(h) H(h/2): the exact rotation flow of the deterministic oscillator around an exact OU friction plus noise step in p that consumes the supplied increment. Refines the plan's earlier BAOAB, whose Verlet kick-drift-kick carried the phase bias.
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

- **Method**: Strang splitting H-O-H (refined from BAOAB, see Refinement below). H is the exact half-step flow of the Hamiltonian sub-problem `dq = p, dp = -omega^2 q`, a rotation by `omega h/2`. O is the exact friction plus noise OU step in p, driven by the supplied increment.
- **dt**: 0.04 (the contract step; Nt = 25). Do not change it: the contract fixes it.
- **num_paths**: 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none (additive noise, dG/dX = 0)
- **Expected strong order**: 1.0 (the spec declares a floor of 1.0 for additive noise)
- **Expected weak order**: 2.0 (symmetric splitting)
- **Reference for scoring**: analytic moments (closed form) and the exact moment ODE

### Update (per step, h = dt, vectorised over paths)

Precompute `c = exp(-gamma h)`, `sig_O = sqrt((1 - c^2)/beta)`, `cr = cos(omega h/2)`, `sr = sin(omega h/2)`.

    H:  (q, p) <- ( cr*q + (sr/omega)*p ,  cr*p - omega*sr*q )
    O:  p = c * p + sig_O * (dW_n / sqrt(h))      # xi_n = dW_n/sqrt(h), from the supplied dW
    H:  (q, p) <- ( cr*q + (sr/omega)*p ,  cr*p - omega*sr*q )

Both components of H are computed from the pre-H values. Do not draw a fresh normal in O; the CRN order study supplies the increment. H is a rotation, so it is stable at every h.

### Refinement (cycle 2): which sub-step carried the bias, and what changed

`scheme_family` was `other` and is now `strang-splitting`. It was BAOAB (the same H-O-H skeleton with H approximated by velocity Verlet).

The evaluator's note ties the dt bias to the Verlet frequency error, and the deterministic recursion confirms it. The sub-step that carries it is the Hamiltonian sub-flow, the B-A-A-B kick-drift-kick pair, which is the second-order velocity-Verlet approximation of the oscillator flow. Its discrete frequency is `omega (1 + (omega h)^2/24)`, a phase error of ~0.025 rad over T = 1, which is the whole -3.11% on E[q]. The O step is already exact for its own sub-flow, so it carries no bias of its own.

Raising that sub-step's order: the force is linear, so the Hamiltonian sub-flow has a closed form and the Verlet pair can be replaced by the exact rotation by `omega h/2`. The remaining error is the commutator of H and O (friction acts on p only and the rotation mixes q and p), a second-order Strang splitting error. This is not sampling the exact law: the O step still consumes `dW_n` once per step, and the H and O flows do not commute, so the one-step law of the scheme is not the true one. Not declared as `exact_sampling_components`.

### Predicted dt-bias (deterministic mean/covariance recursion, no Monte Carlo)

Exact moments minus scheme moments, as relative error on the exact value, for the one-step map `M = R(h/2) diag(1,c) R(h/2)` and noise vector `R(h/2) [0, sig_O]`:

| dt | E[q] | E[p] | Var q | Var p |
|---|---|---|---|---|
| 0.04 | +0.0651% | +0.0416% | -0.0658% | +0.0403% |
| 0.02 | +0.0161% | +0.0103% | -0.0163% | +0.0100% |
| 0.01 | +0.0040% | +0.0026% | -0.0041% | +0.0025% |

Against the BAOAB table this plan carried before (dt = 0.04: E[q] -3.1115%, E[p] +0.7695%, Var q +0.0123%, Var p -2.1549%) every bias at the graded step is at least 19x smaller (E[q] 48x, Var p 53x). The error still falls 4x per halving (weak order 2). The binding moment bias at dt = 0.04 is now 0.066% (Var q), 0.66% of the 10% variance tolerance and 1.3% of the 5% mean gate.

## Implementation Notes

- **Scheme family history.** Before cycle 2 this plan declared `scheme_family: other` and implemented BAOAB. It now implements Strang splitting with the exact oscillator rotation and declares `strang-splitting`.
- The rotation uses the undamped `omega`; the damping lives entirely in the O step. Keep O in the middle: the symmetric H-O-H order is what makes it second order.
- **Contract.** `def solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None) -> dict`. When `dW is None`: `Nt = max(1, round(T/dt))`, `dt = T/Nt`, `rng = np.random.default_rng(seed)`, `dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))`. When `dW` is supplied (the CRN order study): use it exactly, take `Nt` from `dW.shape[1]`, set `dt = T/Nt`, and draw no randomness of your own. Accept both shapes `(num_paths, Nt)` and `(num_paths, Nt, 1)` (squeeze the trailing axis). The spec declares no `sub_increments_per_step`, so no `dW_sub` is passed.
- **Return** `terminal_paths` of shape `(num_paths, 2)` in column order (q, p); `empirical_mean` as a list of 2 floats; `empirical_variance` as a list of 2 floats with `ddof=1`; plus `num_paths`, `dt`, `T`. When `observables` is given, accumulate the trapezoid path integral `0.5*(phi(Z_prev) + phi(Z))*dt` per step, with `phi` evaluated on the `(num_paths, 2)` state array, and return it under `path_integrals`. This is for the Dynkin check; the spec's test functions are `X[:,0]`, `X[:,1]**2`, `X[:,0]*X[:,1]` and `np.tanh(X[:,1])`.
- **Required by the problem statement:** a discretised time-stepping scheme, stepped at the given `dt` and consuming the supplied increments one per step. Do not draw from the exact terminal law, or from the exact one-step bivariate Gaussian transition. This scheme steps with `dW` and does not sample that law, so **do not declare `exact_sampling_components`**. Every component consumes the supplied increments, and the CRN strong-order study must see that.
- **No antithetic variates.** The binding Monte Carlo term is the sampling error of the *variance*: about 0.45% relative at 1e5 paths, against roughly 0.09% for the q mean and 0.02% for the p mean. On a linear Gaussian system the two members of an antithetic pair have identical squared deviations. Antithetics would therefore make the mean exact but raise the variance estimator's error by sqrt(2). The problem prices no payoff, so the variance-reduction rule does not apply.
- Vectorise over paths: loop over the 25 steps, never over paths. Use numpy and the standard library only. Do no work at import time.
- **Reference for scoring:** analytic moments (`analytic_moments`, cross-checked against the exactly closing moment ODE in `verification.moment_ode`), plus the KS shape test against `verification.terminal_law` (both marginals normal).

## Results

Run: `solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)` (Nt = 25, Strang H-O-H with exact rotation, O step consumes the supplied increment).

| Component | Empirical mean | Exact mean | Empirical variance | Exact variance |
|---|---|---|---|---|
| q | 0.387090 | 0.387124 | 0.0114820 | 0.0115239 |
| p | -3.588449 | -3.584260 | 0.661132 | 0.653869 |

Relative errors against the closed form: E[q] 0.009%, E[p] 0.12%, Var q -0.36%, Var p +1.11%. All inside the gates (mean 5%, variance 10%). E[q] error was 3.19% under BAOAB (Monte Carlo interval about +/-0.18%, so the mean is now sampling-limited).

The Var p error of 1.11% is Monte Carlo noise, not bias. Its s.e. is about 0.45% relative at 1e5 paths, and the same seed gave the identical +1.0% fluctuation under BAOAB (-1.11% observed against a -2.15% bias). The deterministic bias of this scheme is +0.04%.

Hooks confirmed: explicit `dW` run returns `dt = T / dW.shape[1]`, accepts shape `(M, Nt)` or `(M, Nt, 1)`; `observables` returns `path_integrals` of shape `(num_paths,)` (phi evaluated on the `(num_paths, 2)` state array).

## Evaluation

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
scheme_family: strang-splitting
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
solver_sha256: 8fa55f63bc355dfb583234ce8bf96ea2758ff962d946ddd61541ae97c73dbcd5
solve_time_s: 0.1330
wall_time_s: 31.1300
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**   (certified: false, uncertified rather than suspect)

The score is the kernel's `rubric_sde` 9 row, and no `agent_cap` was applied. Every measurable check passed and the generator (Dynkin) check ran but did not reach a verdict, so the 10 row's `dynkin_ok is True` condition is unmet. `solver.py` (sha 8fa55f63) implements the Strang H-O-H scheme `SOLUTION.md` describes, with the exact oscillator rotation for H and the supplied increment consumed once per step in O. This review replaces one written for the earlier BAOAB build (sha 75b68ec7, kept as `solver.scored.py`). That build also scored 9, for the same reason, with E[q] 3.19% off. Everything below is measured on the current `solver.py`.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, `reference_outcome: validated`; Path A. The spec also declares the exact moment ODE, which was not needed)
- mean_rel_err:            q 9.0e-5 against a 2 x se of 1.75e-3 (se 3.39e-4 on 0.38712); p 1.17e-3 against a 2 x se of 1.43e-3 (se 2.57e-3 on 3.58426). Gate 5% on both, so both sit far inside it
- variance_rel_err:        q 3.63e-3 +/- 8.9e-3 (se 5.11e-5 on 0.011524); p 1.11e-2 +/- 9.1e-3 (se 2.96e-3 on 0.65387). Gate 10%
- mc_se_rel:               4.48e-03   resolved: true
- functional_rel_error:    not applicable. The spec declares no gated functional (`functionals_ok: unavailable`)
- observed_order:          0.993 +/- 0.011 on q (median 0.994), expected 1.0, one-sided below the floor. The 2-se interval 0.971 to 1.015 straddles the floor, so a shortfall is neither established nor excluded
- weak_order:              1.77 pooled (x 1.76, x^2 1.78, tanh abstained at the noise floor). Outside the spec's declared `expected_weak_order` 1.0 band. Reported only, never scored. It sits near this plan's own weak-order-2 claim
- dynkin:                  unresolved on X[:,0]. The other three clean at the 2.53 family-wise bar (details below). Not run on more than one seed (`dynkin_replicated: false`, because an abstention is not a verdict that more seeds can move)
- terminal_law:            KS 0.00163 (q) and 0.00166 (p) against a parametric-bootstrap critical value of 0.00283, standardized. Both pass
- shape:                   skewness q -0.0018 +/- 0.0076, p -0.0005 +/- 0.0077. Excess kurtosis q -0.0212 +/- 0.0149, p +0.0042 +/- 0.0157. All within 1.5 sigma of the Gaussian values
- constraints:             finite true (gate); estimator_stability true (drift 3.33e-03 against a 1e-2 bar, 0.477 decades of headroom)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. The generator check ran and could not reach a verdict, so everything measurable passed without the one check that separates this SDE from a sampler sharing its two moments

**Bias against noise.** The moments are now sampling-limited. The kernel's graded-step Richardson shift is real on the q mean (7.1e-4 relative, 3.9 paired se) but is 1.4% of the 5% gate (`moment_bias_actionable: false`). On the variance it is 9.8e-4 relative and 0.75 paired se, so it is not resolved from zero. The plan's own deterministic recursion predicts +0.04% on Var p and -0.07% on Var q, and the kernel's Richardson shift is the same order (below 0.1%). Var p reads +1.11%, which is 2.4 of its own se and is not bias. It is a sampling excursion at the fixed contract seed 42, and the BAOAB build read the same +1.1% there on the same noise. The cost is nothing in score: it is 11% of the 10% gate. A different seed would not be expected to repeat it.

**Dynkin, and why this is not a solver defect.** `dynkin_ok: "unresolved"` is what holds this plan at 9.
- The unresolved function is phi = q, whose generator image is p. The detail's reason is window disagreement. The extrapolated limit moves from -2.56e-7 on the coarse window to -1.78e-8 on the fine one, 31.7 paired standard errors, so the levels are not in one asymptotic regime. This is not a rate problem. The residuals over the four levels are -4.30e-3, -1.07e-3, -2.69e-4 and -6.71e-5, a clean factor of 4.00 per halving, measured order 2.0003.
- **Do not read `dynkin_z: 19.21` as a failure.** It is the abstaining function's z, which is -19.2 because the CRN standard error on this near-exact residual is 9.3e-10 (limit -1.78e-8 on a finest-level residual of 6.7e-5, and a state of scale 0.39). A wrong equation shows large z on the polynomial functions with a well-behaved order. Here X1^2, X0*X1 and tanh(X1) read z = +0.93, -1.08 and -0.75 against the 2.53 bar, with extrapolation orders 2.03, 2.04 and 2.90. Those three involve both drift components and the diffusion, so a mis-transcribed coefficient would show there.
- The confirmation step ran: the 3-level ladder was redone on 4 levels and the 4-level verdict is the one reported.
- What a 10 would still not have established: the generator is built from the spec's own drift and diffusion, so a drift mis-transcribed from `problem.md` would fool it. The requirements ledger R1 to R6 is the cover for that, and it checks out.
- It is a property of the check on a linear observable of a near-exact scheme, and the same function abstained on the BAOAB build. It is therefore independent of which splitting is used.

**Order study.** `orders_ok: true`, strong order 0.993 +/- 0.011 with the pathwise differences shrinking (s0 6.42e-3 to s1 3.22e-3). A near-1 order shows that O consumes the supplied increment, so the plan was right not to declare `exact_sampling_components`. The band is one-sided because the floor is the spec's declared 1.0. Only a shortfall counts in that check, and none is established.

**Skips, by vocabulary.** `surrogate_ok`, `cross_plan_agreement`, `functionals_ok` and `cross_check_ok` are `unavailable`: the closed form is validated, no functional is declared and no sibling agreement is on record. None counts against the plan. `richardson_stable: true`, `reported_moments_agree: true` (worst relative difference 1.6e-14), `provenance_as_expected: true`.

**No formulator defect found.** The spec declares the analytic moments, the moment ODE and the terminal law, so Path A applies and no surrogate went undeclared. One observation for the formulator, not a defect: X[:, 0] is the test function that abstains, on this scheme and on the previous one. The evaluator cannot change the list, and a plan cannot fix a window disagreement at 1e-7 absolute.

### Feedback for solver
- **No defect found in `solver.py`.** The H-O-H order, the `dW[:, n] * inv_sqrt_h` increment in O, the `Nt = dW.shape[1]` and `dt = T/Nt` handling, the `(M, Nt, 1)` squeeze, `ddof=1` and the trapezoid observable accumulation are all correct, and the reported moments agree with the kernel's to 1.6e-14.
- **The refinement worked.** E[q] error went from 3.19% to 9.0e-5, and the moments are now sampling-limited with all four errors well inside their gates. Nothing in accuracy remains to improve inside the contract (`dt = 0.04` fixed).
- **The only thing between this plan and a 10 is the Dynkin abstention on phi = q.** No known code change fixes it. Do not alter the scheme family or declare `exact_sampling_components` to try. The order is 0.993 and the step consumes `dW`, so the declaration would hide nothing real and would forfeit the order evidence. More paths will not help either, because the abstention is window disagreement and not sampling width.
- **Weak order 1.77 against the claimed 2 is not a defect.** The spec's declared expected_weak_order is 1.0, so the kernel flags it out-of-band and does not score it.
- **Stale artifact.** `solver.scored.py` is the BAOAB build and differs from `solver.py`. The kernel graded `solver.py`, as the sha in the metrics shows.

</review>
