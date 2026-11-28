---
id: 3
plan_slug: euler-maruyama
scheme: euler-maruyama
scheme_family: euler-maruyama
strategy: Explicit Euler-Maruyama on the (q, p) system as the discretised baseline/control; strong order 1 under additive noise but expected to carry a large O(dt) amplitude bias at the contract step.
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

## Numerical Scheme

- **Method**: Euler-Maruyama, both components updated from the old state:
  ```
  q_{n+1} = q_n + p_n * dt
  p_{n+1} = p_n + (-omega**2 * q_n - gamma * p_n) * dt + sqrt(2*gamma/beta) * dW_n
  ```
- **dt**: 0.04 (the contract step; `Nt = max(1, round(T/dt))`, `dt = T/Nt` -> Nt = 25)
- **num_paths**: 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: 0 (additive noise; Milstein is bit-identical to EM here, which is why no Milstein plan is proposed)
- **Expected strong order**: 1.0 (additive noise — not 0.5; this is the spec's declared `expected_strong_order`)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`analytic_moments`, `verification.terminal_law`, both components), cross-checked by the exact moment ODE (`verification.moment_ode`)

## Implementation Notes

- **This plan is the control and is expected to miss the mean gate at dt = 0.04.** The EM amplification factor on the damped oscillator eigenvalues `lambda = -gamma/2 +- i nu` is `|1 + lambda h|`; at `h = 0.04` its square is about 0.9856 against the exact `exp(-gamma h) = 0.9608`, an amplitude excess of about 1.3% per step and roughly 35-40% after 25 steps. Expect the mean (and probably the variance) to fail its gate. The plan stays in the pool as the plain discretised cross-check; do not change the scheme to rescue it, and use the contract `dt` (the graded call is fixed at dt = 0.04). The solver may report the bias at dt/2 and dt/4 to show it is first order and shrinking.
- **Consume the supplied increments; draw no randomness of your own when `dW` is given.** Signature:
  `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`. If `dW` is `None`, draw
  `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))` from `np.random.default_rng(seed)` in one block. If `dW` is given, take `Nt = dW.shape[1]` and `dt = T/Nt`. Do not declare `exact_sampling_components`.
- **Observables hook**: accumulate `int_0^T phi(X_s) ds` with the trapezoid rule, returned as `out["path_integrals"]`. Dynkin test functions: `q*p`, `p**2`, `tanh(q)`.
- **Stability**: explicit EM is technically unstable on an undamped oscillator; here damping (`gamma*h = 0.04`) does not fully offset the `(omega*h)**2` growth, so EM is weakly *amplifying* relative to the true flow but remains finite over 25 steps. The `finite` constraint is gated; it should hold.
- **Output**: `terminal_paths` shape `(num_paths, 2)` columns `(q, p)`; `empirical_mean` and `empirical_variance` (`ddof=1`) as lists of two floats; also return `num_paths`, `dt`, `T`. numpy + stdlib only; no work at import time.
- **Variance reduction**: not applicable — moments are graded, not a priced payoff.
- **No boundary**: the spec declares no barrier or absorbing boundary.

## Results

Run: `solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)` (Nt = 25), explicit Euler-Maruyama.

| component | empirical mean | exact mean | empirical variance | exact variance |
|---|---|---|---|---|
| q | -0.614724 | -0.466895 | 0.046461 | 0.036225 |
| p | 2.577717 | 1.799563 | 0.934748 | 0.671983 |

As the plan anticipated, the control misses the gates at the contract step (q mean +31.7% rel. error, p mean +43.2%, q variance +28.3%, p variance +39.1%). The bias is first order and shrinking: at dt=0.02 mean = (-0.5308, 2.1644), var = (0.04105, 0.78870); at dt=0.01 mean = (-0.4970, 1.9796), var = (0.03825, 0.72446). The `dW` and `observables` hooks were confirmed working.

## Evaluation

<metrics>
kind: sde
score: 4
certified: false
provenance: analytic
estimated_rel_error: 0.4324
error_is_estimate: false
observed_order: 1.1171
observed_order_se: 1.286e-03
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.3836
strong_rel_err_se: 6.625e-04
strong_rel_err_component: 1
design_order: 1.0000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 9.885e-04
invariant_worst_headroom: 1.0050
reference_outcome: validated
mean_rel_err: 0.4324
variance_rel_err: 0.3910
moment_bias_binding: mean
moment_bias_frac_tol: 8.3805
moment_bias_actionable: true
order_check: true
mc_se_rel: 4.488e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 7823fb47f2edd91652a8ac405919cc7acc5b6446c513a083f6d0494e544c496b
solve_time_s: 0.1570
wall_time_s: 8.5400
cost_source: cpu
</metrics>

<review score=4>

**Score: 4/10**

### Numerical Accuracy
- provenance:              analytic  (analytic_moments, validated; moment ODE agrees)
- mean_rel_err:            q 0.3166 (se 6.8e-4 abs, 2.0 x se), p 0.4324 (se 3.06e-3 abs); tol 0.05 -> FAIL, resolved
- variance_rel_err:        q 0.2826 (se 2.1e-4 abs), p 0.3910 (se 4.2e-3 abs); tol 0.10 -> FAIL, resolved
- mc_se_rel:               4.49e-3   resolved: true (CI width 1.1-1.2% vs bar 5%), so this is a real bias, not MC noise
- functional_rel_error:    none declared
- observed_order:          1.117 +/- 0.0013 (expected 1.0, one-sided below the declared floor); strong_rel_err 0.384 +/- 6.6e-4 on p
- weak_order:              not scored
- dynkin:                  not run (score decided by the variance row before it)
- terminal_law:            KS q 0.00241 vs 0.00283 critical, p 0.00189 vs 0.00283, standardized: pass. Shape: skewness 0.012 +/- 0.0077 / -0.002 +/- 0.0078, excess kurtosis -0.005 +/- 0.016 / 0.015 +/- 0.016
- constraints:             finite: ok; invariants ok (worst headroom 1.0 decade)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: the variance check fails, though the code ran cleanly

### Feedback for solver
- This is a real discretization bias, not MC noise: the estimates are resolved, and the solver's own reported moments match the kernel's recomputation to 1e-14, so the arithmetic is fine. The gap is the scheme at dt = 0.04. Extrapolated to dt -> 0 the mean is 1.819 (graded 2.581) and the variance 0.670 (graded 0.931). The mean bias is 8.4x its tolerance and the variance bias 3.9x. More paths will not help.
- The scheme is implemented correctly and consumes `dW` (observed strong order 1.117, above the floor of 1.0, so `orders_ok` passes). Nothing in the code is wrong. EM's amplification |1 + lambda h|^2 ~ 0.9856 against exact exp(-gamma h) = 0.9608 compounds over 25 steps, as the plan predicted.
- The plan labels itself a control that is expected to miss the gate, and it did. The way past 4 is a scheme with less O(dt) amplitude bias at dt = 0.04. The spec's own `implementation_notes` name BAOAB (B half-kick, A half-drift, exact OU step in O taking xi = dW/sqrt(dt) from the supplied increment, then A, B), which is weak order 2 and stays strong order 1 under that coupling. Symplectic (semi-implicit) Euler is a cheaper fix: update p first, then q with the new p.
- Do not sample the exact Gaussian terminal law or use expm(A dt) over [0, T]. The spec rules that out.
- Dynkin was not run because the variance row fired first. A scheme that clears the moments will meet it next.
</review>
