---
id: 1
plan_slug: baoab-splitting
scheme: baoab
scheme_family: other
strategy: Symmetric B-A-O-A-B Langevin splitting (half kicks, half drifts, exact OU friction-noise step driven by the supplied increment), weak order 2 in the moments and strong order 1 under the CRN coupling.
---

## SDE Reference

State `X = (q, p)`, columns in that order; one Brownian channel entering `p` only (additive noise).

```
dq = p dt
dp = (-omega**2 * q - gamma * p) dt + sqrt(2*gamma/beta) dW
(q, p)(0) = (q_0, p_0) = (1, 0)
```

| parameter | value |
|---|---|
| omega | 4.0 |
| gamma | 1.0 |
| beta  | 1.0 |
| q_0   | 1.0 |
| p_0   | 0.0 |
| T     | 1.0 |

Drift `f(X) = [p, -omega**2*q - gamma*p]`; diffusion `G = [[0], [sqrt(2*gamma/beta)]]` (constant, 2 x 1).

Exact terminal moments (for the solver's own self-check only; `nu = sqrt(omega**2 - gamma**2/4)`):

```python
nu = np.sqrt(omega**2 - gamma**2/4)
mean_q = np.exp(-gamma*T/2)*((np.cos(nu*T) + gamma/(2*nu)*np.sin(nu*T))*q_0 + np.sin(nu*T)/nu*p_0)
mean_p = np.exp(-gamma*T/2)*(-omega**2*np.sin(nu*T)/nu*q_0 + (np.cos(nu*T) - gamma/(2*nu)*np.sin(nu*T))*p_0)
var_q  = (1 - np.exp(-gamma*T)*(np.cos(nu*T) + gamma/(2*nu)*np.sin(nu*T))**2)/(beta*omega**2) \
         - np.exp(-gamma*T)*np.sin(nu*T)**2/(beta*nu**2)
var_p  = (1 - np.exp(-gamma*T)*(np.cos(nu*T) - gamma/(2*nu)*np.sin(nu*T))**2)/beta \
         - omega**2*np.exp(-gamma*T)*np.sin(nu*T)**2/(beta*nu**2)
```

(mean q is about -0.47 and mean p about 1.8, so both mean checks are live.)

## Numerical Scheme

- **Method**: BAOAB splitting (Leimkuhler–Matthews). One step of size `h = dt`:
  1. **B**: `p <- p - (h/2) * omega**2 * q`
  2. **A**: `q <- q + (h/2) * p`
  3. **O**: `p <- c1 * p + c2 * xi`, with `c1 = exp(-gamma*h)`, `c2 = sqrt((1 - exp(-2*gamma*h))/beta)`, and `xi = dW[:, n] / sqrt(h)`
  4. **A**: `q <- q + (h/2) * p`
  5. **B**: `p <- p - (h/2) * omega**2 * q`
- **dt**: 0.04 (the contract step; `Nt = max(1, round(T/dt))`, `dt = T/Nt` -> Nt = 25)
- **num_paths**: 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: not applicable (additive noise, `dG/dX = 0`)
- **Expected strong order**: 1.0 (additive noise; the O-step consumes the supplied increment through `xi = dW/sqrt(dt)`, which is the coupling under which the spec declares strong order 1)
- **Expected weak order**: 2.0 in the moments (the spec's generic `expected_weak_order` is 1.0; this scheme is expected to beat it)
- **Reference for scoring**: analytic moments (`analytic_moments`, `verification.terminal_law`, both components), cross-checked by the exact moment ODE (`verification.moment_ode`)

## Implementation Notes

- **A discretised scheme is required by `problem.md`.** Do not sample the Gaussian terminal law, and do not use `expm(A*dt)` with the exact one-step covariance — the problem states that exact sampling is not what it measures. BAOAB is a genuine time-stepping scheme; only its O sub-step (the friction + noise OU flow, which does not touch `q`) is integrated exactly, which is the standard definition of the scheme.
- **Consume the supplied increments; draw no randomness of your own when `dW` is given.** Signature:
  `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`. If `dW` is `None`, draw
  `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))` from `np.random.default_rng(seed)` in one block. If `dW` is given, take `Nt = dW.shape[1]`, `dt = T/Nt`, and use `xi = dW[:, n]/sqrt(dt)` in the O-step. Do not declare `exact_sampling_components`: no component draws its own randomness, so the CRN order study must be allowed to measure this plan.
- **Observables hook**: accumulate `int_0^T phi(X_s) ds` per path with the trapezoid rule on the full-step states (before and after each complete BAOAB step), returned as `out["path_integrals"]`. The Dynkin test functions are `q*p`, `p**2`, `tanh(q)`.
- **Stability**: `omega*dt = 0.16`, far inside the Verlet bound `omega*dt < 2`; no stability risk. The constraint `np.all(np.isfinite(X))` is gated.
- **Expected bias at dt = 0.04**: the damping enters only through the exact O-step and the Verlet phase error is `O((omega*dt)**3/24)` per step (about 4e-3 rad over T), so the mean bias should be on the order of 1% or less and the variance bias similar, comfortably inside the 5% / 10% gates; the moments should be dominated by MC error. The solver may report the bias at dt, dt/2, dt/4 as a self-check of second-order weak convergence.
- **Output**: `terminal_paths` shape `(num_paths, 2)` columns `(q, p)`; `empirical_mean` and `empirical_variance` (`ddof=1`) as lists of two floats; also return `num_paths`, `dt`, `T`. numpy + stdlib only; no work at import time.
- **Variance reduction**: not applicable — the graded quantities are the terminal moments, not a priced payoff, and an antithetic pairing would have to alter the supplied `dW`.
- **No boundary**: the spec declares no barrier or absorbing boundary.
- **Rule 0 / 0b**: the spec does carry a closed-form Gaussian transition law, but `problem.md` forbids sampling it, so no exact-transition plan is used. No component is integrable out (each component's drift reads the other), so conditional Monte Carlo does not apply.

## Results

Run: `solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)` (Nt = 25).

| component | empirical mean | exact mean | empirical variance | exact variance |
|---|---|---|---|---|
| q | -0.463835 | -0.466895 | 0.036201 | 0.036225 |
| p | 1.801418 | 1.799563 | 0.664851 | 0.671983 |

Relative errors: mean q 0.66%, mean p 0.10%, var q 0.07%, var p 1.06% (all inside the 5% / 10% gates).
The `dW` hook (dt taken as T/dW.shape[1]) and the `observables` hook (`path_integrals` shape `(num_paths,)`) both ran.

## Evaluation

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 0.0106
error_is_estimate: false
observed_order: 1.0034
observed_order_se: 0.0108
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0285
strong_rel_err_se: 1.514e-04
strong_rel_err_component: 1
design_order: 1.0000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 1.214e-03
invariant_worst_headroom: 0.9157
reference_outcome: validated
mean_rel_err: 6.554e-03
variance_rel_err: 0.0106
moment_bias_binding: variance
moment_bias_frac_tol: 0.0561
moment_bias_actionable: false
order_check: true
mc_se_rel: 4.493e-03
resolved: true
dynkin_z: 23.7152
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: f2ece4d12848741a48ca6b0351bceaae0bafb7932389e40c6c352eeb9241edd8
solve_time_s: 0.1270
wall_time_s: 21.3900
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

### Numerical Accuracy
- provenance:              analytic  (analytic_moments, validated against the spec's operator; surrogate_ok unavailable because no surrogate was needed on Path A)
- mean_rel_err:            6.55e-03 (q) / 1.03e-03 (p), tol 5e-2; +/- 2.0 x se (q: 6.0e-04 abs, p: 2.58e-03 abs)
- variance_rel_err:        6.7e-04 (q) / 1.06e-02 (p), tol 1e-1; +/- 2.0 x se (q: 1.6e-04 abs, p: 2.99e-03 abs)
- mc_se_rel:               4.49e-03   resolved: true (CI width 0.0089 vs bar 0.05, both components)
- functional_rel_error:    not declared by the spec (functionals_ok unavailable)
- observed_order:          strong 1.0034 +/- 0.0108 (expected 1.0, one-sided below the declared floor); per-component 1.009 (q), 1.003 (p)
- weak_order:              out of band, reported only. Component p reads 2.56 from the tanh test function alone (x and x2 at the noise floor), component q reads 1.74. Not scored. The moment-bias study puts the graded-step variance bias at 5.6e-3 relative (0.056 of tolerance, 8.6 se) and the mean bias at 9.4e-4, both far inside tolerance and not actionable.
- dynkin:                  unresolved. z = 23.7 on np.tanh(X[:, 0]) against bar 2.43, single seed, not replicated. This is NOT a Dynkin failure: the extrapolated limit moves from 3.87e-07 to 2.13e-08 between the ladder's two windows (50.6 paired se), so the levels are not in one asymptotic regime. The other two test functions (q*p z = -0.59, p**2 z = 0.16) are clean, with measured extrapolation orders 2.00 and 2.26. The tanh residual itself is of order 1e-3 and shrinks as O(dt^2) (ratio 3.999 -> order 2.00).
- terminal_law:            KS 1.94e-03 (q) / 1.54e-03 (p) vs critical 2.83e-03, standardized, parametric bootstrap; passed
- shape:                   skewness 0.0099 +/- 0.0077 (q), -0.0007 +/- 0.0079 (p); excess kurtosis -0.0007 +/- 0.0158 (q), 0.0188 +/- 0.0157 (p)
- constraints:             finite: true; estimator_stability: true (drift 1.2e-03 against bar 1e-02, 0.92 decades headroom)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every moment passes, MC is resolved and the gates are clean, but the generator check reached no verdict, which caps at 9 and leaves certified: false. Uncertified, not suspect.

### Feedback for solver
- The 9 rests on one thing only: the Dynkin check on `np.tanh(X[:, 0])` could not reach a verdict. This is a property of the check on this problem, not a defect in `solver.py`. The residual converges at order 2, which is what BAOAB should do. The tanh function's extrapolated limit is unstable between windows because its residual is tiny and sits near the scheme's own bias. Nothing in the solver causes it and the declared `scheme_family: other` is correct. The evidence that the paths come from this SDE is otherwise clean: q*p and p**2 pass with z within 0.6, and the CRN strong order is 1.003 +/- 0.011 on a consumed `dW`.
- No code change is needed to hold this score. If the aim is a 10, the one lever is the observable the check is run on: the plan could not alter that, since the Dynkin test functions come from the spec. A formulator-side change to the declared tanh test function (for example a function whose residual is not near the bias floor) is the route. A solver change is not.
- Do not change the O-step, the `dW` consumption or the trapezoid observables accumulation. They are correct: `reported_moments_agree` holds to 9e-15, the strong order is a clean 1.0, and the observed weak orders (1.74 q, 2.56 p via tanh only) are at or above the claimed 2. The SOLUTION.md claim of "weak order 2" is consistent but the p-component 2.56 is noise-floor-limited and should not be quoted.
- MC resolution is not an issue at 100000 paths (mc_se_rel 4.5e-03, CI width 0.0089 against 0.05). The worst error is variance of p at 1.06% against 10%, of which 0.56% is the scheme's dt bias and the rest sampling noise.
- SOLUTION.md's "Results" table matches the kernel's own recomputation to within rounding.

</review>
