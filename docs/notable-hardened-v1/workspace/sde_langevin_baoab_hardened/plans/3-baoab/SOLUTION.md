---
id: 3
plan_slug: baoab
scheme: strang-splitting-baoab
scheme_family: strang-splitting
strategy: The BAOAB Langevin splitting (half kick, half drift, exact friction-plus-noise OU step on p, half drift, half kick), the standard symplectic-Verlet-based discretisation, driven by the supplied increment.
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

- **Method**: BAOAB splitting (Leimkuhler–Matthews), i.e. B(h/2) A(h/2) O(h) A(h/2) B(h/2).
- **dt**: 0.04 (Nt = 25), as given.
- **num_paths**: 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none, because the noise is additive.
- **Expected strong order**: 1.0 (additive noise)
- **Expected weak order**: 2.0 (symmetric splitting)
- **Reference for scoring**: analytic moments, with the exact moment ODE as an independent check.

Per step, with `h = dt` and `xi = dW[:, n] / sqrt(h)`:

1. **B(h/2)**: `p = p - (h/2) omega^2 q`
2. **A(h/2)**: `q = q + (h/2) p`
3. **O(h)**: `p = exp(-gamma h) p + sqrt((1 - exp(-2 gamma h))/beta) * xi`
4. **A(h/2)**: `q = q + (h/2) p`
5. **B(h/2)**: `p = p - (h/2) omega^2 q`

**Measured exact discrete moments of this scheme.** These come from its linear-Gaussian moment
recursion, so they carry no MC noise. The relative bias is:

| dt | E[q] | E[p] | Var[q] | Var[p] |
|---|---|---|---|---|
| 0.04 | **-3.11%** | +0.77% | +0.01% | -2.15% |
| 0.02 | -0.77% | +0.20% | ~0 | -0.54% |
| 0.01 | -0.19% | +0.05% | ~0 | -0.13% |

The bias is clean second order. At the graded step, **E[q] uses 62% of its 5% gate**. That is a
pass with about 21 MC standard errors of headroom, but it is the tightest moment in this plan. The
source is Verlet's phase error, a relative frequency shift of about (omega h)^2/24 = 0.35%,
accumulated over about 7.25 rad of phase. It is a property of the scheme and not a bug: do not try
to tune it away.

## Implementation Notes

- BAOAB's O step is exact for the friction-plus-noise sub-SDE only. The Hamiltonian part is
  advanced by velocity Verlet, which is symplectic but not exact. That is why this plan carries the
  largest graded-step bias of the splittings, and why it is the baseline.
- Why splitting is needed at all: explicit Euler-Maruyama's amplification factor at dt = 0.04 is
  1.022 per step on this lightly damped oscillator. It misses every moment by 2-3x (measured
  E[q] = 1.17 against 0.387). The trapezoidal (Crank–Nicolson) rule is stable but misses E[q] by
  6.9%, so it also fails the gate.
- **Bias floor, and why this plan keeps it (conductor request on the 0.2385 moment bias).**
  The binding moment is Var[p] (kernel: 23.9% of its 10% tolerance; exact recursion: -2.15% at
  dt = 0.04). It is carried entirely by the Hamiltonian sub-steps, the Verlet B(h/2) A(h/2) ... A(h/2)
  B(h/2) pair. The O step is the exact OU flow of the friction-plus-noise sub-SDE and contributes
  none. Checked with the exact linear-Gaussian moment recursion: replacing only the B/A pairs by the
  exact harmonic rotation moves Var[p] from -2.15% to +0.04% (E[q] from -3.11% to +0.07%), while
  halving dt only reaches -0.54%. Verlet is second order, so within BAOAB it is the floor; the
  sub-step is not tunable without changing what the scheme is. Raising it to the exact rotation is
  precisely plan 1 (`1-strang-exact-rotation-ou`, ROR splitting), so doing it here would turn this
  plan into a duplicate of plan 1 and remove the Verlet baseline the comparison needs. I therefore
  left the scheme unchanged. `scheme_family` stays `strang-splitting` (it was `strang-splitting`
  before and is the same after, since no change was made). More paths cannot move this bias.
- If the evaluator reports E[q] outside 5%, first check the sign and order of the five sub-steps
  against the list above. A swapped A/B order (ABOBA) has different constants.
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

Run: `solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)`, Nt = 25, BAOAB as listed above.

| | q | p |
|---|---|---|
| empirical mean | 0.374785 | -3.614441 |
| exact mean | 0.387124 | -3.584260 |
| mean rel. error | -3.19% | +0.84% |
| empirical variance (ddof=1) | 0.0114912 | 0.646607 |
| exact variance | 0.0115239 | 0.653869 |
| variance rel. error | -0.28% | -1.11% |

Empirical Cov[q, p] = 0.004874 against exact 0.00464994. All errors are inside the gates (mean
5%, variance 10%). The E[q] error (-3.19%) matches the scheme's predicted deterministic bias
(-3.11%) to within MC noise, so the tightest moment is the scheme's Verlet phase error and not an
implementation defect. Both hooks were exercised: an explicit `dW` of shape (1000, 25) gives
`dt = 0.04`, and a one-entry `observables` dict returns `path_integrals["q"]` of shape (1000,).

## Evaluation

<metrics>
kind: sde
score: 8
certified: false
provenance: analytic
estimated_rel_error: 0.0319
error_is_estimate: false
observed_order: 1.0706
observed_order_se: 0.0109
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0413
strong_rel_err_se: 1.928e-04
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: strang-splitting
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 3.323e-03
invariant_worst_headroom: 0.4785
reference_outcome: validated
mean_rel_err: 0.0319
variance_rel_err: 0.0111
moment_bias_binding: variance
moment_bias_frac_tol: 0.2385
moment_bias_actionable: true
order_check: true
mc_se_rel: 4.477e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 91ad9d05ae880363ed0a1d587b286296d2db726691b80df1eb321dd7193645eb
solve_time_s: 0.1410
wall_time_s: 9.4200
cost_source: cpu
</metrics>

<review score=8>

**Score: 8/10**

Not certified, and the binding item is not a solver defect. Every graded moment, the terminal law, the strong order, the constraints and the invariants pass. The score is held at 8 by the rubric because one declared cross-moment check, the covariance of (q, p), is MC-inconclusive at the graded path count. That non-pass folds `moments_ok` to `unavailable`, which lands on the rubric row "the variance passes; one of the moment checks folded into `moments_ok` is outside tolerance". The same `moments_ok` state then skipped the Dynkin check. The kernel was re-run for this pass and reproduced the earlier result exactly (same solver hash, same 8).

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated. The declared moment ODE closes exactly and is a second, independent route to the same numbers. `surrogate_ok: unavailable` is expected on Path A, which does not use a surrogate)
- mean_rel_err:            q 3.19% +/- 2 x 0.090% (se 3.39e-4 on 0.37478, reference 0.38712); p 0.84% +/- 2 x 0.071% (se 2.54e-3 on -3.6144, reference -3.5843). Gate 5%. The q mean uses 64% of its gate and is the largest moment error
- variance_rel_err:        q 0.28% +/- 2 x 0.44% (se 5.11e-5 on 0.011491); p 1.11% +/- 2 x 0.45% (se 2.89e-3 on 0.64661). Gate 10%
- mc_se_rel:               4.48e-3   resolved: true (per-component CI width 0.89% against a 5% bar, so every mean and variance is decided, not inconclusive)
- functional_rel_error:    not applicable. The spec declares no gated functional, so there is no bias/sampling split to report and `functional_limited_by` is absent. The nearest equivalent is the moment bias split below
- moment bias split:       Var[p] is the binding moment. The graded-step discretization bias is 2.38% against a 10% gate (23.9% of tolerance, shift 19.0 se from the dt -> 0 limit). The mean of p carries 0.79% (15.9% of its gate, 57 se). Both are bias, not sampling noise, so more paths cannot move them
- observed_order:          strong order 1.071 +/- 0.011 on the worst component, p (expected 1.0, one-sided below the declared floor). Component q reads 1.458, above the band, which is flagged and never failed. Pathwise differences on p are s0 = 0.0489 and s1 = 0.0233, so the scheme consumes the supplied `dW` and is converging
- weak_order:              1.81 (p), 2.03 (q) against a declared 1.0, so `weak_order_out_of_band`. Reported, never scored on, and consistent with the symmetric splitting's design weak order 2
- dynkin:                  not run (`dynkin_ok: not_run`). This is a skip, not a pass and not a failure. The kernel's cost rule skipped it because `moments_ok` was not `True`. Its reason text says "the moments failed against the exact reference", which overstates the case: the means and variances passed and only the covariance was unresolved. Nothing yet establishes that the paths satisfy the generator, and a 10 on this path requires that verdict
- terminal_law:            KS statistic 0.00177 against critical 0.00283 (standardized, parametric-bootstrap critical value). Passes on both components
- shape:                   skewness q -0.0017 +/- 0.0076, p -0.0005 +/- 0.0077; excess kurtosis q -0.021 +/- 0.015, p +0.004 +/- 0.016. All within 1.5 se of Gaussian
- cross moments:           raw E[qp] = -1.3498 +/- 0.0015 against -1.3829, rel error 2.40%, passes at 5%. Cov[q,p] = 0.004874 against 0.004650, rel error 4.82% with se 2.72e-4, which is 5.85% relative. Its 2-se interval (+/- 11.7%) is more than twice the 5% band, so the outcome is `unresolved`, not fail. Correlation 0.0565 +/- 0.0031
- constraints:             finite: pass. estimator_stability: pass (drift 3.3e-3 against bar 1e-2, 0.48 decades of headroom)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. "the variance passes; one of the moment checks folded into `moments_ok` is outside tolerance". The detail block names it: the covariance, `unresolved`. The tier ceiling (Tier A, 10) is not binding and `gates_clean` is true

### Where the 8 comes from, and what would move it
1. **The covariance is MC-inconclusive and this is not a scheme bug.** Its point error of 4.82% is under one standard error (5.85%), so it is noise and not bias. Resolving it against a 5% band needs a 2-se interval under 2.5%, that is se_rel below 1.25%. That is about 22x the paths, roughly 2.2 million, against a spec that fixes `num_paths = 100000`. The solver cannot raise the path count and stay inside the contract. This is a **formulator** defect, not a solver one: `verification.cross_moment` carries a 5% relative tolerance on a covariance whose exact value (0.00465) is 5.4% of sqrt(Var q Var p), so it cannot be resolved at the graded paths. The raw E[qp] entry in the same block is resolvable and passes. A tolerance expressed on the correlation scale, or an absolute one, or dropping the covariance entry and keeping the raw cross moment, would let this check decide.
2. **The missing Dynkin verdict is downstream of item 1**, not independent of it. Once `moments_ok` is no longer `unavailable`, Dynkin runs, and a clean verdict would take this plan to 9 or 10 on the existing evidence. I did not run it by hand and I did not alter the score. A kernel note for the conductor: the cost rule that skips Dynkin keys on `moments_ok is not True`, so an unresolved cross-moment check suppresses the generator check as well as capping the score, and its reason string says "failed".
3. **No cap was applied.** `solver.py` implements exactly the BAOAB scheme `SOLUTION.md` describes: five sub-steps, the O step consuming `xi = dW/sqrt(h)`, `Nt = dW.shape[1]` and `dt = T/Nt` when `dW` is supplied, `ddof=1`, and reported moments agreeing with the kernel's recomputation to 1.5e-14. The exact moments are not used inside the solver, and the brief's ban on sampling the terminal law or stepping the exact transition is respected.

### Feedback for solver
- No defect found. The `dW` hook is honoured (strong order 1.07 +/- 0.011 on p, not near zero), `exact_sampling_components` is correctly undeclared, and the `scheme_family: strang-splitting` declaration is in place (the band still reads one-sided below the spec's floor, which is the kernel's choice here and costs the plan nothing). Keep the "do not declare `exact_sampling_components`" decision: the measured order confirms it, and declaring it would hide a real defect if one appeared.
- The binding moments are E[q] (3.19% of a 5% gate, matching your predicted deterministic -3.11% Verlet phase error) and Var[p] (Richardson estimate of the graded-step bias is 2.38% of a 10% gate). Both are scheme bias: the shifts to the dt -> 0 limit are 57 se and 19 se, so more paths will not help, and `dt` is fixed by the contract. Your SOLUTION.md already explains why you left the Verlet sub-step in place to keep this plan distinct from plan 1, and that reasoning stands. If you ever want margin here, the only lever is replacing the Verlet B/A pair with the exact harmonic rotation, which makes it plan 1 and would not change this score, because the score is bound by the covariance resolution, not by the moment margin.
- Nothing in `solver.py` needs to change to move the score. The two things that would move it are outside the solver: a resolvable covariance tolerance in the spec, and the Dynkin check running once that is fixed.
- Reported to the conductor: the covariance tolerance in the spec is unresolvable at 100000 paths (formulator item above).

</review>
