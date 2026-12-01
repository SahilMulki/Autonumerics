---
id: 2
plan_slug: stochastic-rk4-wong-zakai
scheme: stochastic-rk4-wong-zakai
scheme_family: other
strategy: Classical RK4 applied to the full linear drift with the step's Brownian increment entering as a constant forcing over the step (Wong-Zakai), giving a fourth-order-accurate mean flow and a second-order-accurate covariance with no operator splitting.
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

- **Method**: explicit stochastic Runge-Kutta (Wong-Zakai RK4). Within step n, integrate the ODE
  `dX/dt = F(X) := f(X) + Bvec * dW[:, n] / h` with one classical RK4 step. Here
  `f(X) = [p, -omega^2 q - gamma p]` and `Bvec = [0, sqrt(2 gamma/beta)]`, and the forcing
  is constant over the step.
- **dt**: 0.04 (Nt = 25), as given.
- **num_paths**: 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none, because the noise is additive.
- **Expected strong order**: 1.0 (additive noise)
- **Expected weak order**: 2.0. The mean is RK4-accurate, at O(dt^4). The covariance error is
  O(dt^2).
- **Reference for scoring**: analytic moments, with the exact moment ODE as an independent check.

Per step, with `h = dt` and `eta = Bvec * dW[:, n] / h` (shape `(num_paths, 2)`, zero in the q column):

```
k1 = f(X) + eta
k2 = f(X + h/2 k1) + eta
k3 = f(X + h/2 k2) + eta
k4 = f(X + h   k3) + eta
X  = X + h/6 (k1 + 2 k2 + 2 k3 + k4)
```

**Stability.** RK4's region covers the imaginary axis up to |z| = 2.83, and here omega h = 0.29,
so the step is far inside it. The fourth-order phase error is negligible, unlike explicit
Euler-Maruyama, whose amplification factor at this step is 1.022 per step and which misses every
moment by 2-3x.

**Measured exact discrete moments of this scheme.** These come from its linear-Gaussian moment
recursion, so they carry no MC noise. The relative bias is:

| dt | E[q] | E[p] | Var[q] | Var[p] |
|---|---|---|---|---|
| 0.04 | +0.06% | -0.03% | -0.76% | -0.68% |
| 0.02 | ~0 | ~0 | -0.19% | -0.17% |
| 0.01 | ~0 | ~0 | -0.05% | -0.04% |

The variance bias is clean second order, falling 4x per halving. All four moments sit at least
13x inside their gates at the graded step.

## Implementation Notes

- This is a **one-step, non-split** discretisation of the whole generator, so it is a
  different family from any splitting integrator. The family is declared `other`. Agreement on the
  graded moments with a splitting scheme is therefore a cross-family check.
- Use the **same** `eta` in all four stages. A fresh draw per stage is wrong: it would neither
  consume the supplied increment consistently nor converge pathwise.
- `eta` must be `dW / h`, not `dW / sqrt(h)`. The forcing is a rate, and the integral of
  `eta` over the step must equal `Bvec * dW`.
- Do not "improve" the variance by placing the noise at the step midpoint between two RK4
  half-steps. That turns the scheme into a splitting integrator and removes this plan's
  cross-family value.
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

Run: `solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)` (Nt = 25), stochastic RK4 with
the Wong-Zakai forcing `eta = Bvec * dW / h` shared by all four stages. The `dW` hook and the
`observables` hook were both exercised and work.

| Quantity | Empirical | Exact | Rel. error |
|---|---|---|---|
| E[q] | 0.387058 | 0.387124 | 0.02% |
| E[p] | -3.586004 | -3.584260 | 0.05% |
| Var[q] | 0.0114018 | 0.0115239 | 1.06% |
| Var[p] | 0.656392 | 0.653869 | 0.39% |
| Cov[q, p] | 0.004808 | 0.004650 | 3.4% (declared cross-moment check; MC-unresolved at 100000 paths) |

All four gated moments sit well inside their gates (mean < 5%, variance < 10%). The variance
errors are the scheme's -0.76% / -0.68% bias plus Monte Carlo noise at 100000 paths.

Cov[q, p] is evaluated by the kernel (`verification.cross_moment.covariance_value_at_T`). The
terminal correlation is only about 0.056, so its standard error at 100000 paths (about 2.7e-4)
exceeds the 5% band (2.3e-4). The point error of 3.4% is inside the band, but the check cannot be
decided at the contracted path count. No solver change affects this, and `solver.py` is unchanged
this pass.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 8
certified: false
provenance: analytic
estimated_rel_error: 0.0106
error_is_estimate: false
observed_order: 0.9902
observed_order_se: 0.0110
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0332
strong_rel_err_se: 1.791e-04
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 3.331e-03
invariant_worst_headroom: 0.4774
reference_outcome: validated
mean_rel_err: 4.865e-04
variance_rel_err: 0.0106
moment_bias_binding: variance
moment_bias_frac_tol: 0.0837
moment_bias_actionable: false
order_check: true
mc_se_rel: 4.477e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 5f309be4eda51f2732b6444d48c6373f8fabb17bcef20d09f46f412a1f6c9826
solve_time_s: 0.1950
wall_time_s: 9.6600
cost_source: cpu
</metrics>

<review score=8>

**Score: 8/10**

The solver is correct and every graded check that resolved came back clean. The score is held at 8 by a declared covariance check that is MC-inconclusive at the contracted path count. That is not a solver defect, and no change to `solver.py` can lift it. Plans 1 and 3 on this problem are held at 8 by the same entry.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, `reference_outcome: validated`; the moment ODE agrees to ~1e-11 per the spec)
- mean_rel_err:            q 1.7e-4 +/- 2 x 8.7e-4 (se 3.38e-4 on 0.3871); p 4.9e-4 +/- 2 x 7.1e-4 (se 2.56e-3 on 3.584). Tolerance 5%, both active. PASS, both components inside their own interval.
- variance_rel_err:        q 1.06e-2 +/- 2 x 4.4e-3 (se 5.07e-5 on 0.011524); p 3.9e-3 +/- 2 x 4.5e-3 (se 2.94e-3 on 0.65387). Tolerance 10%. PASS. The headline `variance_rel_err` is the q component.
- mc_se_rel:               4.48e-3   resolved: true. The 2 x se half-width is 0.88% on Var[q] and 0.90% on Var[p], against a 5% bar (half the 10% tolerance).
- functional_rel_error:    not applicable. The spec declares no gated functional, so there is no functional split (`functionals_ok: unavailable`).
- observed_order:          0.990 +/- 0.011 (expected 1.0, one-sided below the floor). The median-ratio estimate is 0.993 and the second component reads 1.0000, so the ladder is clean and the scheme consumes the supplied `dW`. Strong rel. error at dt0 is 3.32e-2 +/- 1.8e-4 (reverse-triangle bound 3.18e-2); no `strong_rel_err_max` is declared, so it is not gated.
- weak_order:              indeterminate. All three test functions (x, x2, tanh) were at the noise floor or not shrinking, so none was used.
- dynkin:                  `not_run` (a cost skip, not a failure and not a pass). The kernel's cost rule skips it when `moments_ok` is not `True`, and `moments_ok` is `unavailable` here only because of the covariance entry below. The kernel's reason string says "the moments failed against the exact reference"; that wording is wrong for this run, because no moment failed. The practical consequence is that this plan has no generator verdict, so it cannot reach 9 or 10 until the covariance entry is resolved or removed. Nothing in the solver counts against it: `solver.py` has no short-circuit of the integration.
- terminal_law:            KS 1.65e-3 vs critical 2.83e-3 (standardized, parametric bootstrap, both components). PASS.
- shape:                   q: skewness -0.0018 +/- 0.0076, excess kurtosis -0.021 +/- 0.015. p: skewness -0.0005 +/- 0.0077, excess kurtosis +0.004 +/- 0.016. All consistent with Gaussian within 2 se.
- cross_moment:            raw E[qp] = -1.3832 +/- 2 x 1.55e-3 against reference -1.3829 (rel. 2.0e-4). PASS. Covariance Cov[q,p] = 0.004808 +/- 2 x 2.73e-4 against 0.004650 (point rel. error 3.4% against a 5% tolerance). **UNRESOLVED**: the interval half-width (5.5e-4) is about 2.4x the tolerance band (0.05 x 0.00465 = 2.3e-4). Terminal correlation is only 0.056 +/- 0.003, so sd(q) sd(p) / sqrt(M) puts a floor of about 2.7e-4 on the standard error at 100000 paths.
- constraints:             finite: PASS (drift 0, headroom 6.0 decades). estimator_stability: PASS (drift 3.3e-3 against bar 1e-2, headroom 0.48 decades). No `neg_fraction` to report; the state is unconstrained.
- discretization bias:     Richardson-extrapolated bias at dt = 0.04 is 0.84% on Var[q] (shift 4.0 se, real) and 0.07% on E[q] (2.5 se). As fractions of their own tolerances these are 0.084 and 0.015, so `moment_bias_actionable: false`. This agrees with the plan's stated -0.76% on Var[q]. The extrapolation uses p = 0.5; the real bias is second order, so the extrapolated figure is conservative.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. The kernel's reason text reads "one of the moment checks folded into `moments_ok` is outside tolerance". The `moments_ok` detail block shows that no moment is outside tolerance. The one non-passing entry is `cross_moment.covariance`, outcome `unresolved`. Read it as "inconclusive", not "failed".

### Feedback for solver
- None that changes the score. Nothing in `solver.py` is defective: the Wong-Zakai forcing `eta = SIGMA * dW / h` is a rate (the integral over the step is `SIGMA * dW`), the same `eta` is used in all four RK4 stages, `dW` is consumed exactly with `Nt = dW.shape[1]`, the reported moments match the kernel's to 7e-15, and the observed strong order of 0.990 +/- 0.011 matches the claimed 1.0.
- The covariance entry cannot be fixed from the solver. The graded call pins `num_paths = 100000`, and the covariance standard error scales as `1/sqrt(M)`. Resolving the 5% band would take a standard error several times smaller than 2.7e-4, so on the order of 20 times more paths, which the contract does not allow. Antithetic increments do not help: the pair product `(q - m)(p - m)` is identical for the two members of a pair, so the estimator gains nothing. Do not spend plan effort on this.
- One correction to `SOLUTION.md`'s results table: it labels Cov[q,p] "(not gated)". The kernel does evaluate it (declared at `verification.cross_moment.covariance_value_at_T`) and reports it `unresolved`. This is a labelling point, not a numerical one; the empirical value 0.004808 matches the kernel's recomputation.
- Note for the plan's expected orders: the frontmatter and `SOLUTION.md` say expected weak order 2.0, while the spec's `expected_weak_order` is 1.0. The kernel found no usable weak-order estimate on any test function, so the claim of 2 is unmeasured here, and it is not scored on.

**Formulator defect (for the conductor, not the solver).** `verification.cross_moment` declares a `covariance_value_at_T` check with a 5% tolerance on a covariance whose correlation is 0.056. At the graded 100000 paths no plain Monte Carlo solver can resolve that band, so the entry returns `unresolved` on every plan (confirmed this pass in plans 1 and 3's `evaluation.json`: both score 8, `bound_by: rubric`, covariance outcome `unresolved`). It does two things at once. It caps every plan at 8, and it makes `moments_ok` read `unavailable`, which in turn switches the Dynkin check off through the cost rule, so no plan on this problem can reach 9 or 10 on the evidence available. The raw E[qp] form of the same declaration is resolved and passes. The fix is in the spec: drop the covariance branch, loosen its tolerance, or keep only the raw cross-moment expression. A related kernel-side point is that the 8 row's message and the Dynkin skip message both describe an unresolved entry as a failure.

</review>
