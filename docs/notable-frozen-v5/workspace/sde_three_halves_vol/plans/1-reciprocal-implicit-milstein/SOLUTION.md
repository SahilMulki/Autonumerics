---
id: 1
plan_slug: reciprocal-implicit-milstein
scheme: drift-implicit Milstein on the reciprocal Y = 1/V (Kahl-Schurz form for CIR)
scheme_family: milstein
strategy: Step the Feller-satisfying CIR process Y = 1/V with the drift-implicit Milstein scheme, which is positive by construction because A - eps^2/4 > 0, consumes the supplied dW (with the sign flip), and returns V = 1/Y.
---

## SDE Reference

Ito SDE for the instantaneous variance V > 0 (the 3/2 model):

    dV = kappa * V * (theta - V) dt + epsilon * V**1.5 dW,     V(0) = V_0

| parameter | value |
|---|---|
| V_0 | 0.15 |
| kappa | 22.84 |
| theta | 0.218 |
| epsilon | 8.56 |
| T | 0.1 (T0 = 0) |

Drift `f(V) = kappa*V*(theta - V)`, diffusion `g(V) = epsilon*V**1.5`, `g'(V) = 1.5*epsilon*sqrt(V)`.

**Reciprocal coordinate used by this plan.** By Ito, `Y = 1/V` satisfies

    dY = (A - B*Y) dt - epsilon*sqrt(Y) dW,     Y(0) = 1/V_0 = 6.666667

with `A = kappa + epsilon**2 = 96.1136` and `B = kappa*theta = 4.97912`. This is a CIR process with
`2A/epsilon**2 = 2.62 > 1` (Feller holds). **The noise enters with a minus sign** relative to the
`dW` that drives V; the supplied increments must be used with that sign.

Graded quantities (returned in `functionals`, computed from terminal V):

- `inv_var_mean = mean(1/V_T)` — exact reference 11.622786285052442, tolerance 5%
- `inv_var_variance = var(1/V_T, ddof=1)` — exact reference 45.23510647598556, tolerance 10%

## Numerical Scheme

- **Method** (revised after review): exponential-drift Milstein in Y (Kahl-Schurz noise part). The linear drift
  `A - B*Y` is treated exactly in the mean instead of by backward Euler. Per step, with `dW_n` the supplied increment:

      Y_{n+1} = e^{-B dt} * [ (sqrt(Y_n) - 0.5*epsilon*dW_n)**2 + c ],   c = A*(e^{B dt}-1)/B - epsilon**2*dt/4 > 0

  so `E[Y_{n+1}] = e^{-B dt} Y_n + A(1-e^{-B dt})/B` exactly. (Previously: drift-implicit, divisor `1 + B dt`,
  shift `(A - eps^2/4) dt`.) scheme_family stays `milstein` (it was `milstein` before as well; the noise
  sub-step is unchanged, only the drift sub-step was upgraded).

  Equivalently the numerator is `(sqrt(Y_n) - 0.5*epsilon*dW_n)**2 + (A - epsilon**2/4)*dt`, and
  `A - epsilon**2/4 = 77.7952 > 0`, so `Y_{n+1} > 0` on every path for every increment —
  positivity is structural, no clipping. Compute it in the squared form to make that explicit.
- **Milstein correction** (in Y): `g_Y = -epsilon*sqrt(Y)`, `g_Y' = -epsilon/(2 sqrt(Y))`,
  `0.5*g_Y*g_Y'*(dW**2 - dt) = (epsilon**2/4)*(dW**2 - dt)` (state-independent).
  The spec's V-coordinate correction `0.75*epsilon**2*V_n**2*(dW**2 - dt)` is not used; the scheme
  is a Milstein scheme in the transformed coordinate, which is why the declared family is `milstein`.
- **dt**: 0.004 (contract value; `Nt = max(1, round(T/dt)) = 25`, `dt = T/Nt`)
- **num_paths**: 200000 graded, 50000 second contract call (spec default 50000)
- **seed**: 42 via `np.random.default_rng(seed)`
- **T**: 0.1
- **Expected strong order**: 1.0 (smooth transform of a strong-order-1 scheme; V = 1/Y)
- **Expected weak order**: 1.0
- **Reference for scoring**: no closed-form moments of V; the evaluator scores against the two gated
  `martingale` invariants (`1/X` -> 11.622786285052442, `1/X**2` -> 180.3242675039887), which are the
  exact reciprocal moments, plus Dynkin with test functions `1/X`, `1/X**2`, `tanh(X)` and the CRN
  order study. `expected_provenance: self_convergence` (no moment ODE / Kolmogorov / stationary
  surrogate declared for V).

## Implementation Notes

- Contract: `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`. When `dW` is given,
  take `Nt` from its shape, set `dt = T/Nt`, use it exactly (with the minus sign in the Y update),
  and draw no randomness of your own. When it is absent, draw `dW = sqrt(dt)*rng.standard_normal((num_paths, Nt))`.
- The state is V. `terminal_paths` must be `V_T = 1/Y_T` (shape `(num_paths,)`, finite, strictly
  positive). `empirical_mean` / `empirical_variance` (ddof=1) are of V. Do not clip or floor V.
- `observables` are functions of **V**, not Y: evaluate `phi(1.0/Y)` at the start and end of each
  step and accumulate the trapezoid integral. Return them as `path_integrals`.
- `functionals = {"inv_var_mean": mean(Y_T), "inv_var_variance": var(Y_T, ddof=1)}` — compute from
  `1/V_T` as returned (identical to Y_T up to roundoff). Also return `functional_se` for both:
  `std(Y_T)/sqrt(M)` for the mean and a delta-method SE for the variance
  (`sqrt((m4 - s2**2)/M)` with `m4` the central fourth moment).
- Bias after revision: the drift sub-step (backward Euler on the linear drift, first order) carried the mean bias;
  with the exponential treatment `inv_var_mean` bias fell from -0.60% to -0.27% (200k paths; se 0.13%).
  The variance bias (about -2.9%, sampling se 0.43%) is unchanged: it is carried by the noise sub-step, the
  Milstein step, which is weak order 1 for the second moment (dropped O(dt^2) Ito-Taylor terms in E[Y^2]); that
  is the floor for a Milstein-type step and raising it needs a weak-order-2 CIR scheme (Alfonsi/Ninomiya-Victoir),
  not attempted. The old note below ("-0.3%") applied to the prior scheme and was wrong (-0.6% measured).
- Prior bias note: the mean recursion is exactly backward Euler for `dm/dt = A - B m`
  (`E[Y_{n+1}] = (E[Y_n] + A dt)/(1 + B dt)`), giving roughly -0.3% relative bias on
  `inv_var_mean` at dt = 0.004, well inside 5%. MC relative SE at 200k paths is ~0.13% (mean) and
  ~0.43% (variance), so the gates are bias-dominated and comfortably met.
- No exact transition: problem.md requires a discretised scheme stepped at the given `dt`;
  sampling the noncentral chi-squared law of 1/V is forbidden. This plan steps the equation and
  consumes every supplied increment, so `exact_sampling_components` is not declared.
- No variance reduction: the graded quantities are moments, not a payoff, and the tolerances are
  bias-dominated. Two contract calls at 200k and 50k paths with the same seed naturally give
  different, consistent estimates.
- Heavy tails: V has an infinite fourth moment, so the V-moment and the strong-order readout may be
  noisy or `unresolved`; that is an estimator property and costs nothing.
- numpy only; no work at import time.

## Results

Run: `solve_sde(num_paths=200000, dt=0.004, T=0.1, seed=42)` (Nt = 25), exponential-drift Milstein in Y = 1/V.

| paths | mean(V) | var(V, ddof=1) | inv_var_mean (exact 11.622786) | inv_var_variance (exact 45.235106) |
|---|---|---|---|---|
| 200000 | 0.129100 | 0.013930 | 11.5912 (-0.27%, se 0.0148) | 43.9406 (-2.86%, se 0.188) |
| 50000 | 0.128928 | 0.013907 | 11.5880 (-0.30%, se 0.0295) | 43.5463 (-3.73%, se 0.377) |

All terminal V finite, min 0.01578. Both hooks (explicit `dW`, `observables`) verified.

## Evaluation

<metrics>
kind: sde
score: 9
certified: false
provenance: manufactured_partial
estimated_rel_error: 8.250e-03
error_is_estimate: true
observed_order: 0.9132
observed_order_se: 0.0721
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0336
strong_rel_err_se: 1.993e-03
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 2.4971
invariant_worst_headroom: 0.4040
functional_name: inv_var_variance
functional_rel_tol: 0.1000
functional_rel_error: 0.0150
functional_bias_rel: 6.331e-03
functional_se_rel: 8.667e-03
functional_limited_by: both
moment_bias_binding: variance
moment_bias_frac_tol: 3.4670
moment_bias_actionable: true
order_check: true
mc_se_rel: 0.0311
resolved: false
dynkin_z: 1.8365
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 5e886e374f727f74b90e32821e3a72664999c1620c65f2c75786654b95f3eb40
solve_time_s: 0.1010
wall_time_s: 3.7000
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Certified: false. Bound by the rubric and the certification cap together, both at 9 (no surrogate, one circularity break). No `agent_cap` applied. `solver.py` matches `SOLUTION.md`: exponential-drift Milstein step in Y = 1/V, minus sign on the supplied dW, squared-form numerator, no clip, `exact_sampling_components` correctly not declared.

### Numerical Accuracy
- provenance:              manufactured_partial  (reference route: none. `surrogate_ok` unavailable; attempted: moment_ode "no moment ODE, or it does not close exactly", kolmogorov "no kolmogorov.bounds declared", stationary_density "no normalizable support declared". `provenance_as_expected: false` against the spec's `self_convergence`; diagnostic only, not scored.)
- mean_rel_err:            not_run (`moments_ok` unavailable: no reference for V's moments, deliberately, since E[V^4] is infinite). Context only: Richardson mean of V at the graded dt is 2.90% below its extrapolation (0.12911 vs 0.13296), shift 12.2 se (se 3.2e-4, so +/- 2 x se = 6.3e-4). Not graded.
- variance_rel_err:        not_run, same reason. Context only: graded variance of V 0.01427 vs extrapolated 0.02185, 34.7% shift, 2.89 se (se 2.6e-3, +/- 2 x se = 5.2e-3); `richardson_stable` is false for the variance statistic, which is heavy-tail noise on ungraded V.
- mc_se_rel:               0.0311 (variance of V, 50 000 paths)   resolved: unavailable ("no reference variance to resolve against"). This is NOT an MC-inconclusive 6; there is nothing to resolve against.
- functional_rel_error:    0.0150 against functional_rel_tol 0.1000 (bias 6.331e-03 + sampling 8.667e-03 -> limited by both, binding functional inv_var_variance). Both gated functionals clean on the ladder (20 000 paths, dt 0.004/0.002/0.001): inv_var_mean error 1.9e-05 vs tol 0.05 (its raw order reading of 0.074 is on differences of ~2e-4 on a value of 11.6, i.e. at the noise floor, not a convergence problem); inv_var_variance error 6.3e-03 vs tol 0.10, order 1.017. Contract call at 50 000 paths: inv_var_mean 11.5880 (-0.30%, se 0.0295, so +/- 2 x se = 0.059), inv_var_variance 43.546 (-3.73%, se 0.377, +/- 2 x se = 0.75). Both inside 5% / 10%.
- observed_order:          0.913 +/- 0.072 (expected 1.0, one-sided below the declared floor); median-based order 1.010. 1.2 se below the floor, so `orders_ok: true`. Clearly above EM's 0.5: dW is consumed with the right sign.
- weak_order:              0.906 (x), 0.999 (tanh), x^2 reading 0.51 is noise on a heavy-tailed state (se 9.5e-4 on w1 2.4e-3); not a finding. `weak_order_out_of_band: false`.
- dynkin:                  ok. Replicated: median z over 3 seeds = 1.748 (seeds 1.836 / 1.748 / 0.922) against family-wise bar 2.428; first seed landed 0.592 from the bar, inside the 0.7 margin, so `dynkin_replicated: true`. Pooled z 2.60 "does not agree" with the median decision; noted, not scored. Per function z: 1/X -1.84 (order assumed 1, extrapolation abstained on its sub-noise finer difference), 1/X^2 -1.14 (measured order 1.02), tanh +1.48 (order 1.01).
- terminal_law:            not declared.
- shape:                   skewness 5.02 +/- 0.20, excess kurtosis 46.2 +/- 3.9 (of V, 50 000 paths); consistent with the infinite-fourth-moment note.
- constraints:             finite true (drift 0); positivity true (drift -0.0, no `gate_violation`); martingale (1/X, 1/X^2, gated) true, drift 2.497 against bar 6.420 (headroom 0.41 decades); estimator_stability true (0.00394 against 0.01, headroom 0.40). `invariants_ok: true`.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric -- no surrogate: the orders, Dynkin and the constraints all hold and the Richardson moments are stable across the ladder. Certification cap also 9 (one circularity break, D1 against a validated operator; no Tier-B evidence).

Skip vocabulary: `moments_ok`, `variance_ok`, `resolved`, `surrogate_ok`, `cross_check_ok`, `cross_plan_agreement` are `unavailable` (inputs do not exist). Not passes, not failures. `accuracy_seed_study` did not run (not requested).

### What holds this at 9
1. No reference route for V's moments (spec/kernel limitation, below). `certified: false` follows from that, not from any measured defect.
2. Placement inside the band (quality 0.471, headroom 0.21 decades) is set by the functional error 0.0150 against tol 0.10, split bias 6.3e-03 and sampling 8.7e-03.

### Feedback for solver
- Nothing is broken; no defect to fix. The step consumes dW (strong order 0.91 +/- 0.07, median 1.01), keeps Y positive structurally and passes Dynkin, constraints and both gated functionals.
- `functional_limited_by: both`, so neither lever alone suffices to improve placement. Bias: the remaining bias is on the variance (inv_var_variance -2.9% to -3.7% at the contract call, 0.63% on the ladder) and sits in the noise sub-step, not the drift: the drift is already exact in the mean through `exp(-B dt)`, so the earlier suggestion of a Crank-Nicolson or exponential drift treatment is already implemented and offers nothing more. A lower bias needs a weak-order-2 CIR step (Alfonsi-type) or a smaller internal sub-step, but the contract requires the given dt and R20 forbids exact sampling, so check that against the problem text first. Sampling: 8.7e-03 at 200 000 paths is a fixed cost of the contract path count; there is no variance-reduction handle on a variance functional.
- Do not declare `exact_sampling_components`; the step consumes dW and a near-zero order would be a real defect.
- Documentation only: the Implementation Notes still carry the superseded "roughly -0.3% bias" backward-Euler paragraph; delete it so the notes describe the exponential scheme alone.

### Formulator note (not a solver defect)
The spec itself records that Y = 1/V is an exactly closed CIR moment system (E[1/V_T] = 11.622786, Var = 45.235106, to 1e-13), and these are the graded quantities. `moment_ode.mean_from/variance_from` compare only against moments of `terminal_paths` (= V), so the spec left `moment_ode: null` and the run lands on `manufactured_partial`, capped at 9, with the exact values reaching the kernel only as two gated `martingale` invariants. A route to a transformed-state reference (or a `functional_references` comparison with a CI) would make this a Path-A-like problem. This is a recoverable surrogate the spec had no field to declare; it cannot be fixed from the solver.

</review>
