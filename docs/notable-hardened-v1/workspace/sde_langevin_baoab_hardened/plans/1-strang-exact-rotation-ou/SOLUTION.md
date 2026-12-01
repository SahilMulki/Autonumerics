---
id: 1
plan_slug: strang-exact-rotation-ou
scheme: strang-splitting-rotation-ou-rotation
scheme_family: strang-splitting
strategy: Strang splitting of the Langevin generator into the Hamiltonian part (advanced by its exact harmonic rotation, two half-steps) and the friction-plus-noise part (advanced by its exact Ornstein-Uhlenbeck sub-flow on p, one full step), driven by the supplied increment.
---

## SDE Reference

Two-dimensional Ito system, state `(q, p)` = `terminal_paths` columns `(0, 1)`:

```
dq = p dt
dp = ( -omega^2 q - gamma p ) dt + sqrt(2 gamma / beta) dW,     (q, p)(0) = (1, 0)
```

- `omega = 7.25`, `gamma = 1.0`, `beta = 1.0`, `q_0 = 1.0`, `p_0 = 0.0`, `T = 1.0`
- One Brownian channel, entering `p` only, with constant coefficient `sqrt(2 gamma/beta) = sqrt(2)`.
  The noise is additive, `G = [[0], [sqrt(2)]]`, so the Milstein correction is identically zero.
- Drift: `[X[:, 1], -omega**2*X[:, 0] - gamma*X[:, 1]]`
- Exact terminal moments at T = 1 (these are the reference, and are **never** used inside the solver):
  `E[q] = 0.387124`, `Var[q] = 0.0115239`, `E[p] = -3.584260`, `Var[p] = 0.653869`,
  `Cov[q, p] = 0.00464994`
- Gates: variance relative error < 10%; mean relative error < 5% on **both** components (neither
  mean is near zero).

**Contract.** `solve_sde(num_paths, dt, T, seed=42) -> dict`, called once as
`solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)`. Return `terminal_paths` with shape
`(num_paths, 2)` in column order `(q, p)`, `empirical_mean` as a list of 2 floats, and
`empirical_variance` as a list of 2 floats with `ddof=1`. `Nt = max(1, round(T/dt))`, then
`dt = T/Nt`, which gives Nt = 25. Seed with `np.random.default_rng(seed)` only. Use stdlib and
numpy only, and do no work at import.

**A discretised time-stepping scheme is required by the brief.** Do not sample the Gaussian
terminal law, and do not step the full system with its exact transition `e^{A dt}` plus the exact
covariance. Advance step by step at the given `dt` with the scheme below.

## Numerical Scheme

- **Method**: symmetric Strang splitting R(dt/2) O(dt) R(dt/2). This is a discretised scheme: the
  two sub-generators do not commute, since [Hamiltonian, friction] scales as gamma*omega, so it
  carries an O(dt^2) splitting error. That error is measured below and is not zero.
- **dt**: 0.04 (Nt = 25), as given. Do not hardcode it.
- **num_paths**: 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none, because the noise is additive.
- **Expected strong order**: 1.0 (additive noise)
- **Expected weak order**: 2.0 (symmetric splitting)
- **Reference for scoring**: analytic moments, with the exact moment ODE as an independent check.

Per step, with `h = dt`, `xi = dW[:, n] / sqrt(h)` and `c = cos(omega h/2)`, `s = sin(omega h/2)`:

1. **R(h/2)**, the exact flow of `dq = p dt, dp = -omega^2 q dt`:
   `q' = c q + (s/omega) p`, `p' = -omega s q + c p`. Use the old `q` and `p` on both lines.
2. **O(h)**, the exact flow of the sub-SDE `dp = -gamma p dt + sqrt(2 gamma/beta) dW` only (q frozen):
   `p = exp(-gamma h) p + sqrt((1 - exp(-2 gamma h))/beta) * xi`
3. **R(h/2)**, the same rotation as step 1.

Precompute `c`, `s`, `exp(-gamma h)` and the noise coefficient once per call.

**Measured exact discrete moments of this scheme.** These come from its linear-Gaussian moment
recursion, so they carry no MC noise. The relative bias is:

| dt | E[q] | E[p] | Var[q] | Var[p] |
|---|---|---|---|---|
| 0.04 | +0.07% | +0.04% | -0.07% | +0.04% |
| 0.02 | +0.02% | +0.01% | -0.02% | +0.01% |
| 0.01 | ~0 | ~0 | ~0 | ~0 |

The bias falls by about 4x per halving, which is second-order weak convergence. At the graded
step it is well below the MC standard error (about 0.09% on E[q] and 0.45% on the variances at 1e5
paths), so the gate margin is set by sampling and not by discretisation.

## Implementation Notes

- **Why this is admissible.** The brief forbids the exact transition of the *full* system. Here
  each sub-step is the exact flow of one *piece* of the generator, and the composition is not the
  full flow. The spec's own implementation_notes recommend "a splitting integrator with the
  friction+noise part handled as its own substep". The splitting error is real: it is the
  +0.07% → +0.02% → 0 column above.
- **Do not reorder** to O(h/2) R(h) O(h/2) without a reason. That variant is also second order,
  but at dt = 0.04 its E[q] bias is -0.31%, about 4x this ordering's.
- The rotation must use `omega`, not the damped frequency `omega_d`. Damping enters only through O.
- **CRN hook (required by the evaluator).** Accept an optional `dW` argument, which holds
  pre-generated Brownian increments already scaled by `sqrt(dt)`, with shape `(num_paths, Nt)`.
  When it is supplied, take `Nt = dW.shape[1]` and `dt = T/Nt`, use those increments exactly, and
  draw no randomness of your own. The per-step standard normal is `xi_n = dW[:, n] / sqrt(dt)`.
  Every sub-step below consumes the supplied increment, so **do not declare
  `exact_sampling_components`**: the order study must see this scheme converge pathwise.
- **Dynkin hook.** Accept an optional `observables={name: phi}` argument and return
  `path_integrals[name]`, the trapezoid integral of `phi(X)` over each path, with `phi` evaluated on
  the `(num_paths, 2)` state at full steps. The spec declares test functions `q`, `p^2` and
  `tanh(q + 0.25 p)`.
- **Reference for scoring: analytic moments.** `analytic_moments.has_analytic_solution == true`, and
  the exact moment ODE closes and gives a second, independent route to the same numbers.
- Use one RNG block: `rng.standard_normal((num_paths, Nt))`, path-major. No positivity guard is
  needed, because the state is unconstrained. The only gated constraint is that the output is
  finite.
- Not applicable: an exact-transition plan, because `grading.json` sets
  `exact_terminal_law_admissible: false` and the brief forbids it. Conditional Monte Carlo is also
  ruled out. `p` reads `q`, and `q` reads `p`, so neither component is conditionally tractable
  under rule 0b. There is no barrier or absorbing boundary, and no priced payoff, so no
  `functionals` are needed.

## Results

Run: `solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)`, Nt = 25, dt = 0.04.

| Quantity | Empirical | Exact | Rel. error | Gate |
|---|---|---|---|---|
| E[q] | 0.387090 | 0.387124 | 0.009% | < 5% |
| E[p] | -3.588449 | -3.584260 | 0.117% | < 5% |
| Var[q] | 0.0114820 | 0.0115239 | 0.36% | < 10% |
| Var[p] | 0.661132 | 0.653869 | 1.11% | < 10% |

All four moments sit inside their gates, and the deviations are consistent with the MC standard
error at 1e5 paths (the splitting bias at this dt is below 0.1%). Both hooks were exercised: an
explicit `dW` of shape (1000, 25) returned `dt = 0.04`, and a one-entry `observables` dict
returned `path_integrals["q"]` of shape (1000,). `exact_sampling_components` is not declared,
because every sub-step consumes the supplied increment.

Re-run after the evaluator's review (solver unchanged, since the review found no scheme defect):
the printed mean `[0.3870896, -3.5884491]` and variance `[0.0114820, 0.6611320]` reproduce the
table above bit for bit. On the weak order, the kernel's 20k-path ladder reads 1.77 on the mean and
variance of q, against the design value of 2 from the exact discrete moment recursion. The two are
consistent within ladder noise, and the kernel's figure is the measured one. The covariance check
that capped the score at 8 is a spec issue (Cov[q,p] cannot be resolved at 1e5 paths) and is not
addressed in the solver.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 8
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
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 452d4db6d4c1fdc265ed19957f568b52b661f24134e427604e93c4c82cba1bdb
solve_time_s: 0.1380
wall_time_s: 9.4100
cost_source: cpu
</metrics>

<review score=8>

**Score: 8/10**

Not certified. The plan is correct on every measured quantity. The cap comes from one declared check that cannot reach a verdict at the graded path count (`cross_moment` covariance, `unresolved`), and it is not a solver defect. The details are under "Why 8" below.

### Numerical Accuracy
- provenance:              analytic  (route: analytic_moments, reference_outcome `validated`; the moment ODE agrees with it to ~1e-11 per the spec)
- mean_rel_err:            q 9.0e-05 (+/- 2 x 3.39e-04 abs SE), p 1.169e-03 (+/- 2 x 2.57e-03 abs SE); both against the 5% gate. Exact means 0.387124 / -3.584260; measured 0.387090 / -3.588449.
- variance_rel_err:        q 3.63e-03 (+/- 2 x 5.11e-05 abs SE), p 1.111e-02 (+/- 2 x 2.96e-03 abs SE); both against the 10% gate. Exact 0.0115239 / 0.653869; measured 0.0114820 / 0.661132. The worst is p at 1.11%, about 9x inside the gate.
- mc_se_rel:               4.48e-03   resolved: true. The CI width is 0.89% (q) and 0.91% (p) against a 5% bar, so the mean and variance comparisons decide and are not MC-inconclusive.
- functional_rel_error:    not applicable. The spec declares no gated functional, so `functionals_ok` is `unavailable`.
- observed_order:          0.9928 +/- 0.0110 (median-based 0.9942), expected strong order 1.0, order_band one-sided below the declared floor. The reading is 0.65 SE below the floor, so the check passes. The scheme consumes the supplied `dW` (a real pathwise ladder: s0 = 6.42e-03, s1 = 3.22e-03). Strong-error statistic at the graded dt: 3.32e-02 +/- 1.8e-04 (bound 3.19e-02); not gated, since the spec sets no `strong_rel_err_max`.
- weak_order:              1.77 on component q (x: 1.76, x^2: 1.78; tanh discarded at the noise floor). This is out of band for the spec's declared 1.0 and is reported, never scored. It is consistent with the plan's claimed weak order 2 for symmetric splitting, and the overshoot is not a mark against the plan. On component p the 20k-path ladder reads 0.46 (x: 0.55, x^2: 0.37), but its own standard errors (2.0e-4 on a 7.1e-4 difference, 1.5e-3 on a 5.0e-3 one) are as large as the signal, so it is noise and not a finding. The p strong order reads 1.0007 +/- 0.011 and is clean.
- moment_bias:             the graded step's dt bias is 0.071% on E[q] (shift 3.9 SE, so real but tiny) and 0.098% on Var[q] (0.75 SE, not distinguishable from zero), i.e. 1.4% and 0.98% of their own tolerances. `moment_bias_actionable: false`. The scheme's discretization error is not what limits any gate here.
- dynkin:                  not_run. Dynkin is not scored here, and it is also the reason the plan could not reach 9 or 10. The kernel's reason string reads "the moments failed against the exact reference, so the score is capped on that finding and the generator check cannot lift it". That wording over-states what happened. No moment failed. One cross-moment check was `unresolved` (below), which made `moments_ok` non-true and put the plan on the cost-rule skip. The `observables` hook has therefore not been exercised by the kernel on this plan.
- terminal_law:            pass. KS (standardized) q 1.63e-03, p 1.66e-03, against a bootstrap critical value of 2.83e-03 (headroom about 1.7x).
- shape:                   q skewness -0.0018 +/- 0.0076, excess kurtosis -0.0212 +/- 0.0149; p skewness -0.0005 +/- 0.0077, excess kurtosis +0.0042 +/- 0.0157. Both are Gaussian to within 1.4 sigma. These are informational (`graded: false`).
- cross moment (q,p):      raw E[qp] = -1.38429 +/- 0.00155 against -1.38290, rel err 0.10% against 5%, **pass**. Covariance Cov[q,p] = 0.004760 +/- 0.000275 (SE) against 0.004650, rel err 2.36% against 5%, **unresolved**: "the confidence interval is wider than the tolerance band". Terminal correlation 0.0546 +/- 0.0031, against the exact value of about 0.0537.
- constraints:             `finite` pass (drift 0). `estimator_stability` pass (batch-means scatter 3.33e-03 against a 1e-02 bar, headroom 0.48 decades). `invariants_ok` true.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. "The variance passes; one of the moment checks folded into `moments_ok` is outside tolerance." The certification ceiling is 10 (Tier A, closed form validated), so the rubric binds and not the tier. The cause is the covariance check, not the mean, the variance or the terminal law (all passed).

### Why 8, and why it is not a solver bug
The covariance's standard error is fixed by the problem, not by the scheme. SE(Cov) is about sqrt(Var[q] Var[p] / M) = 2.75e-04 at M = 1e5. The tolerance band is 5% of a covariance that is only 4.65e-03, which is 2.3e-04 wide, so the interval (+/- 5.5e-04) is wider than the band by 2.4x. Resolution needs at least 5.7x more paths (about 570k), and about 22x (about 2.2M) if the half-band convention of §14 applies. The point estimate is already 2.4% off against a 5% tolerance and is consistent with the exact value. A correct scheme cannot move this check at the graded `num_paths = 100000`, which the spec pins in R11.

**Formulator defect (flagged, not a solver matter).** `verification.cross_moment.covariance_value_at_T` was declared with tol 0.05 on a covariance whose correlation is only 0.054. At the graded path count the check cannot resolve for any correct solver, so every correct plan on this problem is capped at 8 and uncertified, and Dynkin is skipped as a side effect. The fix belongs in the spec. Either gate the cross moment on the raw `E[qp]` expression alone, which resolves comfortably at 0.10% +/- 0.11%, or declare a covariance tolerance that the graded path count can resolve (an absolute band, or a looser relative one).

### Feedback for solver
- There is nothing to fix in the scheme. The implementation matches `SOLUTION.md`: Strang R(h/2) O(h) R(h/2) with exact rotation and the exact OU flow, and it consumes `dW` as supplied. Both hooks accept their arguments. The reported moments agree with the kernel's recomputation to 1.6e-14, so `ddof=1` is correct. No `agent_cap` applies.
- Do **not** "raise `num_paths`" or change the scheme to chase the 8. The covariance check cannot be resolved at the graded 100000 paths, and the spec pins that count (R11). Do not add a variance-reduction trick that touches the sample covariance, and do not re-centre the paths, since both would move the plan away from the scheme it declares.
- Decision for the conductor: the way to certify this plan is to repair the spec's covariance declaration, then re-run. This is not a solver change.
- Housekeeping, not scored. `SOLUTION.md` reports a measured weak order of 2 for the splitting, and the kernel's ladder reads 1.77 on the mean and variance of q. That is consistent with second order within the noise of a 20k-path ladder, but the plan should quote the kernel's number rather than the design value. The Results table in `SOLUTION.md` matches the kernel's recomputed moments exactly (E[q] 0.387090, E[p] -3.588449, Var[q] 0.0114820, Var[p] 0.661132).
- `observables` has not been tested by the kernel on this plan, because Dynkin was skipped (`dynkin_ok: not_run`, which is the cost rule and not a failure and not a skip for inability). Once the spec is repaired, check the path-integral accumulation. The hook evaluates `phi` on the stacked `(num_paths, 2)` state at full steps only, which is the contract, and the current implementation looks right.- Nothing in this pass changes the previous finding: the kernel was re-run on the identical solver (sha256 452d4db6...) and reproduced every number except the timings.

</review>
