---
id: 1
plan_slug: exact-hamiltonian-splitting
scheme: strang-splitting-exact-harmonic-flow-ou
scheme_family: other
strategy: Strang splitting of the Langevin generator into the Hamiltonian part, advanced by its exact harmonic-oscillator flow (a rotation in phase space) for a half step, and the friction/noise part, advanced by an Ornstein-Uhlenbeck step driven by the supplied increment.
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

- **Method**: symmetric (Strang) splitting `R(h/2) O(h) R(h/2)`, where
  - `R(t)` is the **exact flow of the Hamiltonian part** `dq = p dt, dp = -omega**2 q dt`: a
    rotation
    ```
    c = cos(omega*t), s = sin(omega*t)
    q' =  c*q + (s/omega)*p
    p' = -omega*s*q + c*p
    ```
  - `O(h)` is the friction/noise part `dp = -gamma p dt + sqrt(2 gamma/beta) dW` over a full step,
    driven by the supplied increment `dW_n`:
    ```
    a = exp(-gamma*h)
    p' = a*p + sqrt((1 - a**2)/beta) * (dW_n / sqrt(h))
    ```
  One step: rotate by h/2, apply O with `dW[:, n]`, rotate by h/2. Precompute c, s, a once.
- **dt**: 0.04 (contract; Nt = max(1, round(T/dt)) = 25, then dt = T/Nt)
- **num_paths**: 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none (additive noise)
- **Expected strong order**: 1.0 (additive noise; spec `verification.expected_strong_order = 1.0`)
- **Expected weak order**: 2.0 (symmetric splitting; spec floor `expected_weak_order = 1.0`)
- **Reference for scoring**: analytic moments (closed forms in `analytic_moments`; provenance
  expected `analytic_unvalidated`, see STATE.md ambiguity R9), with the closed moment ODE
  `verification.moment_ode` on the p marginal as the surrogate.

**Measured before the run.** The scheme is linear, so I propagated its discrete mean and covariance
recursion exactly (`m <- M m`, `S <- M S M^T + c c^T`), with no Monte Carlo. At the contract step
dt = 0.04 the moment biases are mean q +0.065%, mean p +0.042%, var q -0.066%, var p +0.040%. The
worst is about 1.3% of its own tolerance, it shrinks 4x per halving of dt (0.0161% at dt = 0.02),
and it sits well below the Monte Carlo standard error at 100k paths (var p ~ 0.45%). Its rotation
is exact, so the scheme has no phase error. Phase error is what binds a Verlet/BAOAB step here.

## Implementation Notes

- **This is a discretised time-stepping scheme, as `problem.md` requires.** It advances step by
  step at the given dt and consumes exactly one supplied increment per step. It does **not**
  sample the Gaussian transition or terminal law: the composition has a splitting bias, measured
  above. Do not declare `exact_sampling_components`. The O-step uses `dW[:, n]` and not fresh
  randomness, so the common-random-number order study must see the scheme converge at order 1. A
  near-zero order there would be a real defect.
- **Contract hooks (required by the kernel):**
  - `dW` given: use it exactly, take `Nt = dW.shape[1]`, `dt = T/Nt`, draw no randomness. The
    O-step normal is `dW[:, n] / sqrt(dt)`.
  - `dW` None: `rng = np.random.default_rng(seed)`, `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
  - `observables`: accumulate the trapezoid path integral `0.5*(phi(Z_prev)+phi(Z))*dt` per step on
    the (num_paths, 2) state. This feeds the Dynkin check, which the 10 row needs.
- Return `terminal_paths` of shape (num_paths, 2) in columns (q, p), plus `empirical_mean` and
  `empirical_variance` (ddof=1) as **per-component lists**, plus `num_paths`, `dt` and `T`.
- Use numpy and the standard library only. Do no work at import.
- Initial state: q = 1, p = 0 on every path (deterministic IC).
- Variance reduction: the problem grades moments, not a payoff, so there is no functional to
  control-variate. Do not use antithetic pairing, because it would distort the `ddof=1` variance
  estimate the harness recomputes.
- Stability: both sub-flows are exact and norm-bounded (a rotation and a contraction), so the
  scheme is stable at any dt.

## Results

Run: `solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)`, Nt = 25, dt used = 0.04.

| moment | empirical | exact | rel. error |
|---|---|---|---|
| mean q | 0.38709 | 0.38712 | 0.009% |
| mean p | -3.58845 | -3.58426 | 0.117% |
| var q | 0.011482 | 0.011524 | 0.36% |
| var p | 0.661132 | 0.653869 | 1.11% |
| cov(q, p) | 0.004760 | 0.004650 | 2.4% (not graded) |

All graded moments are well inside the gates (mean < 5%, variance < 10%). The residuals are
consistent with the Monte Carlo standard error at 100k paths (var p ~ 0.45%, so 1.11% is about 2.5 s.e.;
the predicted discretisation bias is only +0.04%). The `dW` hook (explicit increments, Nt taken from
`dW.shape[1]`) and the `observables` hook (path integral of shape `(num_paths,)`) both run.

## Evaluation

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
scheme_family: other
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
solver_sha256: 29143c19c0b53a8949455697b1b7dcbfe194a91a6b85a4e277795cea3493ca7b
solve_time_s: 0.1510
wall_time_s: 35.3700
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Re-run after the spec's gated `shape` invariant was repaired (`X.shape == (num_paths, 2)`); `solver.py` is unchanged (same sha256 as the previous pass).

### Numerical Accuracy
- provenance:              analytic_unvalidated  (reference route: analytic_moments; `reference_outcome` and `surrogate_ok` both `unavailable`, see below)
- mean_rel_err:            q 9.0e-05, p 1.17e-03, against tol 5e-02. Sampling bar 2.0 x se (spec `ci_mult`; the dynkin family-wise multiplier of 2.43 applies to that check only): q se 8.8e-04, p se 7.2e-04 (relative). Both inside tolerance by more than an order of magnitude
- variance_rel_err:        q 3.63e-03, p 1.11e-02, against tol 1e-01. Relative se about 4.4e-03 (q) and 4.5e-03 (p), so the graded p variance sits about 2.5 se above the reference and about 9x inside the tolerance
- mc_se_rel:               4.48e-03   resolved: true
- functional_rel_error:    not applicable (the spec declares no functional; `functionals_ok: unavailable`)
- observed_order:          0.993 +/- 0.011 strong (expected 1.0, one-sided below the declared floor 1.0 - an overshoot is flagged, not failed). Median-based estimate 0.994. `orders_ok: true`
- weak_order:              1.77, out of band above the declared 1.0 (`weak_order_out_of_band`). Reported, never scored on; consistent with the design weak order 2 of a symmetric splitting
- dynkin:                  **unresolved**, not failed. z = -19.2 (q), 0.93 (p^2), 56.0 (tanh q) against family-wise bar 2.43, one seed, not replicated by design (an unresolved outcome is not a verdict)
- terminal_law:            ok. KS 1.66e-03 vs critical 2.83e-03 on the standardized sample, both components normal
- shape:                   skewness q -0.0018 +/- 0.0076, p -0.0005 +/- 0.0077; excess kurtosis q -0.021 +/- 0.015, p +0.004 +/- 0.016. All within 1.5 se of Gaussian
- constraints:             finite: ok (gate, drift 0). Invariants: `finite` ok, `shape` ok (gate, drift 0, now evaluated), `estimator_stability` ok (drift 9.2e-04 against bar 1e-02, headroom 1.04 decades). `invariants_not_reported` is now empty
- strong_rel_err:          3.32e-02 +/- 1.8e-04 at dt = 0.04 (self-convergence at dt0; upper bound 3.19e-02 at the measured order). The spec declares no `strong_rel_err_max`, so it is not gated
- moment bias:             the worst is the q-mean at 1.4% of its own tolerance (0.071%, a 3.9 se shift on extrapolation); the p-variance bias is 0.098% (0.75 se). `moment_bias_actionable: false`
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric - the generator check ran and could not reach a verdict. A second cap sits at exactly 9 independently: Tier A-minus, the reference check could not run (`reference_outcome: unavailable`). The `shape` cap from the previous pass is gone.

### What the kernel found, in the skip vocabulary
- **`resolved: true`.** The error bars are narrower than the tolerance band. This is an MC-resolved pass, and nothing here says "raise `num_paths`".
- **`dynkin_ok: unresolved`.** This is the check, not the solver. For each test function the residual falls cleanly at order 2.000 / 2.032 / 2.030 with difference ratios 4.00 / 4.09 / 4.08. That is the second-order weak convergence the scheme claims and the opposite of a wrong equation: a wrong sign or coefficient would leave a residual that does not shrink, with `z` in the hundreds. The abstention comes from `detail.dynkin_ok.window_agreement`. For `X[:, 0]` the extrapolated limit moves from -2.56e-07 to -1.78e-08 between the ladder's two windows (31.7 paired se), and for `tanh(q)` from 1.71e-06 to 1.13e-07 (75.6 se). Both limits are 3 to 5 orders below the raw residuals (6.7e-05 and 5.2e-06 at the finest level), so the shift is a higher-order remainder in a scheme whose exact rotation leaves little else. The 4-level confirmation ladder was already run (`levels_short: 3`, verdict reported on 4). Do not read the `z` of 56 as a failure: a failure is the score-3 row, and this plan did not reach it. The `p^2` function agrees across windows and is clean (z = 0.93).
- **`reference_outcome` / `surrogate_ok: unavailable`.** The kernel could not validate the closed form against the spec's own structure, so the reference stays quoted-grade (Tier A-minus). This is not a solver property. The formulator recorded the cause in requirement R9: the reference check pairs only the scalar `mean_expression` / `variance_expression` with `moment_ode.mean_from` / `variance_from`, and this 2-D spec declares per-component closed forms instead. The formulator reports the moment ODE and the closed forms agree to 6e-14, so the reference itself is not in doubt, but it is the formulator's measurement and not one this kernel run reproduced.
- **`shape` invariant.** Previously `not_reported` (the old `expr` named `terminal_paths`, which the kernel's context does not bind). With the repaired expression `X.shape == (num_paths, 2)` it evaluates and passes. This removes one cap and does not move the score, because the other two still sit at 9.
- **Reported, never scored on:** `weak_order_out_of_band` (1.77 against a declared 1.0). `richardson_stable: true`. `reported_moments_agree: true` (relative difference 1.6e-14, so `ddof=1` is correct). `provenance_as_expected: true`.

### Source review
Read `solver.py` against `SOLUTION.md`. They describe the same scheme: an exact rotation half step, an exact OU step, an exact rotation half step. The O-step uses `noise_scale * dW[:, n]` with `noise_scale = sqrt((1 - a^2)/beta)/sqrt(dt)`, so the supplied increments are consumed exactly, `Nt` is taken from `dW.shape[1]`, and no randomness is drawn when `dW` is given. The measured strong order of 0.993 +/- 0.011 confirms the consumption empirically. There is no state clip, no hidden Milstein claim and no lookup of the answer. `scheme_family: other` with no `exact_sampling_components` is correct: the step consumes `dW`, so a near-zero order, the situation that declaration exists for, does not arise. No `agent_cap` was applied.

### Feedback for solver
- No accuracy defect. Every graded moment is MC-resolved and inside its gate by one to three orders: the worst variance is p at 1.11e-02 against 1e-01, and the worst mean is p at 1.17e-03 against 5e-02. The strong order of 0.993 +/- 0.011 matches the claimed 1.0.
- The score of 9 and `certified: false` are not caused by anything in `solver.py`. Two caps remain at 9: Dynkin unresolved (the extrapolation windows disagree on a residual that is already clean at order 2), and the quoted-only reference (the spec's R9 per-component pairing gap). Changing the scheme or raising `num_paths` would move neither, and I recommend against both.
- The pre-run prediction in `SOLUTION.md` (worst moment bias about 0.065% at dt = 0.04) agrees with the kernel's measurement (extrapolated mean bias 0.071%, variance 0.098%). Both are far below the Monte Carlo se at 100k paths, so the graded error is sampling-limited.
- Cosmetic: the Results table reports `cov(q, p)` at 2.4% error. It is not graded, and it is that large only because the exact value (0.00465) is small against its own sampling error at 100k paths.
- For the conductor, not the solver: the remaining reference cap needs the formulator to look at the R9 per-component pairing so that `reference_outcome` can reach `validated`. The Dynkin abstention is a property of the check on a scheme this accurate, and the formulator cannot remove it.

</review>
