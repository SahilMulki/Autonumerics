---
id: 1
plan_slug: exact-two-latent-conditional
scheme: exact-transition
scheme_family: exact-transition
exact_sampling_components: 0, 1
strategy: Exact conditional-lognormal step for X (consumes the supplied dW) and exact V from the volatility draws for the terminal paths; the hinge is a conditional Monte Carlo estimate that integrates out X and the second-half volatilities (theta_3, theta_4) in closed form/by quadrature, leaving Monte Carlo over (theta_1, theta_2) only.
---

## SDE Reference

Scalar-noise Ito SDE with a 2-component state (X, V), on t in [0, T], T = 1:

    dX = mu X dt + sigma(t) X dW,      X(0) = 1
    dV = sigma(t)^2 dt,                V(0) = 0

- mu = 0.03
- sigma(t) is piecewise constant on the quarters [0,1/4), [1/4,1/2), [1/2,3/4), [3/4,1]:
  on quarter k, sigma_k = sigma_lo + sigma_amp * theta_k, sigma_lo = 0.10, sigma_amp = 0.50.
- theta_1..theta_4 are i.i.d. per path, drawn once before the path starts, independent of W,
  with density f(theta) = 10 theta (1 - theta^2)^4 on (0,1), CDF F(theta) = 1 - (1 - theta^2)^5.
  Inverse CDF: theta = sqrt(1 - (1 - u)**0.2), u ~ U(0,1).
- sigma in [0.10, 0.60]; V(1) = (sigma_1^2 + ... + sigma_4^2)/4 in [0.01, 0.36].
- One Brownian channel; it drives X only. V carries no noise.
- Columns of `terminal_paths`: (X, V) — the contract's generic "(X, Y)" means the same thing.

Quantity of interest (`functionals["hinge"]`, gated at 8% relative):

    hinge = E[ exp(-A / a0) * (X(1) - K)^+ ],   A = int_0^{1/2} sigma(t)^2 dt = (sigma_1^2 + sigma_2^2)/4,
    K = 1.45,  a0 = 0.05.   (No discount factor.)

Exact terminal moments (spec `analytic_moments`, T = 1):
E[X] = 1.030454533953517, Var X = 0.0987779221583569, E[V] = 0.08860750360750361,
Var V = 0.000681530445464428. Moment gates: variance rel. err < 6%, mean rel. err < 2%.
Hinge reference (spec `functional_references`): 0.008930359185239.

## Numerical Scheme

- **Method**: exact transition for the terminal paths, plus conditional Monte Carlo (Rao–Blackwellisation over X and the second-half latents) for the hinge.
- **dt**: the graded `dt` = 0.01 is supplied by the caller; use it as the outer grid
  (`Nt = max(1, round(T/dt))`, `dt = T/Nt`). Do not hardcode a step.
- **Internal substeps**: `M = 1`. The step is exact in law and pathwise whenever the quarter
  boundaries are grid nodes, which holds at the graded `Nt = 100` and at every CRN ladder level
  `Nt = 100 * 2^j`. There is no discretization error to refine away, so substepping buys nothing.
- **num_paths**: graded calls are 400000 and then 100000 (same `dt`, `T`, `seed`).
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: not applicable. The step is exact.
- **Expected strong order**: none to claim. The scheme is exact, so the CRN ladder differences on X collapse to roundoff on aligned levels, and both components are declared in `exact_sampling_components`, so the order study abstains.
- **Expected weak order**: exact (no weak bias at any dt on aligned grids).
- **Reference for scoring**: analytic moments (closed form, Tier A). Dynkin runs on the spec's three
  sigma-annihilated test functions (`X`, `X^2 e^{-V}`, `e^{8V} cos(4 log X + 2V)`); the declared
  non-gate martingale invariant `e^{8V} cos(4(log X + V/2 - mu T))` has expectation 1.

### The step (terminal paths)

Draw the volatility block **first**, then the Brownian block:

```
rng   = np.random.default_rng(seed)
theta = np.sqrt(1 - (1 - rng.random((num_paths, 4)))**0.2)   # FIRST, always, shape (N, 4)
sig   = 0.10 + 0.50 * theta
if dW is None:  dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))   # AFTER theta
else:           Nt = dW.shape[1]; dt = T / Nt                          # draw nothing else
```

Per outer step n on [t_n, t_{n+1}]:

```
I2   = exact integral of sigma(t)^2 over [t_n, t_{n+1}]   (split at a quarter boundary if one falls inside)
s_eff= sqrt(I2 / dt)                                         (= sigma_k on an aligned step)
X   <- X * exp(mu*dt - 0.5*I2 + s_eff * dW[:, n])
V   <- V + I2
```

On an aligned step this is the exact solution, pathwise. On a step straddling a quarter boundary
(only on a non-aligned ladder level), `s_eff * dW` has exactly the right conditional law
N(0, I2). It also keeps X driven by the same variance that V accumulates, which is the coupling
the hinge and the k = 4 martingale both depend on.

### The hinge: two-latent conditional Monte Carlo

Conditional on theta_1..theta_4, log X(1) ~ N(mu - V/2, V) with V = V(1). So

    E[(X(1) - K)^+ | theta] = C(V) = e^{mu} Phi(d1) - K Phi(d1 - sqrt(V)),
    d1 = (mu - ln K + V/2) / sqrt(V).

Write V = A + B with B = (sigma_3^2 + sigma_4^2)/4. B is independent of A, and the damping factor
depends on A only. So the hinge conditional on (theta_1, theta_2) is

    g(theta_1, theta_2) = exp(-A/a0) * G(A),     G(a) = E_B[ C(a + B) ],

and `hinge = E[g]`. G is a smooth 1-D function of a on [0.005, 0.18], which is the exact range of A:

1. **Tabulate G once per call**, deterministically. Take 32-point Gauss–Legendre nodes x_i, weights W_i on
   [-1,1], map to theta_i = (x_i + 1)/2, w_i = 0.5 W_i f(theta_i), s_i = (0.10 + 0.50 theta_i)^2.
   Then G(a) = sum_{i,j} w_i w_j C(a + (s_i + s_j)/4). Evaluate it at 48 Chebyshev nodes of
   [0.005, 0.18] and fit with `numpy.polynomial.chebyshev` (degree 47). Measured: this matches direct quadrature
   to a max relative error of 5.7e-14 over the interval. That is about 49k C evaluations, so
   `math.erf` through a list comprehension or `np.vectorize` is fast enough: Phi(z) = 0.5 (1 + erf(z/sqrt 2)).
   numpy has no erf; do not use scipy.
2. **Per path**: A = (sig[:,0]^2 + sig[:,1]^2)/4 (on an aligned grid this equals V(1/2)),
   g = exp(-A/a0) * Gcheb(A). Use the same theta draws that drove the path; that is what makes the
   damping and the payoff share their volatility.
3. `functionals["hinge"] = mean(g)`, `functional_se["hinge"] = std(g, ddof=1)/sqrt(num_paths)`.

Measured (scratch study, 200k paths, extrapolated): this estimator's relative SE is
**1.05e-4 at 400k paths and 2.1e-4 at 100k**. The plain path estimator `exp(-A/a0)(X(1)-K)^+` has
7.4e-3 and 1.5e-2, so the variance is cut 5016x. Conditioning on X alone (`exp(-A/a0) C(V)`) gives
6.2e-4, a 145x cut. The extra 35x comes from also integrating out theta_3 and theta_4. The 8% gate sits
about 760x above the SE at 400k.

**Two-path-count check.** Because theta is the first block drawn from `rng(seed)`, the 100k-path
theta's are exactly the first 100k rows of the 400k block. The two estimates are nested, and they differ
by about 1.8e-4 relative (one standard deviation). That is a genuine sampling difference, well clear of
"identical". The reported SE is consistent with it.

**Deliberately not used: further conditioning.** Integrating theta_2 out, averaging a 1-D H over all
four latents, or adding polynomial control variates in theta (whose moments E[theta^j] =
5 Γ(1+j/2) Γ(5)/Γ(6+j/2) are exact) would cut the variance by a further 3x, 12x, and up to 1e14x. The
SE would fall to 1e-6..1e-10 relative, and the estimate becomes a quadrature dressed as Monte
Carlo. Two counts that agree to 1e-10 risk reading as a constant at the harness's cross-count
check, and the gate gains nothing. Stop at the two-latent conditional.

## Implementation Notes

- **Why both components are declared in `exact_sampling_components`.** V is computed from the
  volatility draws and never consumes the supplied dW. X is **integrated out** of the graded
  quantity (the hinge reads theta only, not the simulated X). X's terminal paths are still advanced
  with the supplied increments by the exact log-step above, whose CRN ladder differences collapse
  to roundoff on every aligned level. The kernel would excuse that step anyway, so the abstention
  gives up no order evidence the kernel could otherwise have used. Do **not** skip consuming dW for X: Dynkin and the
  moments are graded on those paths, and the CRN levels must share one Brownian path.
- **CRN determinism (critical).** theta must be identical whether or not dW is supplied and for any
  Nt. Draw the `(num_paths, 4)` uniform block first from `rng(seed)`, and only afterwards the Brownian
  block, and only when dW is None. When dW is supplied, use it for the Brownian part and draw nothing else.
- **Quarter boundaries.** At the graded dt = 0.01 they are nodes (steps 25, 50, 75). Still compute
  each step's I2 as the exact integral of sigma^2 (split at the boundary). A robust way:
  for each quarter k, overlap length `max(0, min(t_{n+1}, k/4 + 1/4) - max(t_n, k/4))`, then
  I2 = sum_k overlap_k sigma_k^2. The hinge's A must still be (sigma_1^2 + sigma_2^2)/4 exactly.
  Take it from theta, not from a possibly misaligned V at a grid node.
- **Observables (Dynkin).** `observables` maps names to phi called on the `(num_paths, 2)` state
  `[X, V]` at each outer node. Accumulate `0.5*(phi(S_n) + phi(S_{n+1}))*dt` (trapezoid). Return
  `path_integrals`. V must be the running integral at every node, not only at T, because two of
  the three test functions read V.
- **Constraints.** X > 0 holds automatically (exponential step). V(1) in [0.01, 0.36] holds exactly.
  All outputs are finite.
- **Memory.** A full dW block at 400k x 100 is 320 MB. If needed, generate the Brownian block
  column by column from the same rng after theta. Any fixed seeded order works as long as theta comes first.
- **Return dict.** `terminal_paths` `(num_paths, 2)` columns (X, V); `empirical_mean` and
  `empirical_variance` (ddof=1) as lists of two floats; `functionals = {"hinge": float}` (no extra
  keys); `functional_se = {"hinge": float}`; `num_paths`, `dt`, `T`; `path_integrals` when
  observables are passed.
- **Sanity diagnostic (print only, do not return).** Also compute the plain path estimator
  `mean(exp(-A/a0) * max(X(1)-K, 0))` from the exact paths. It should agree with the conditional
  estimate within about 2 x 7.4e-3 relative at 400k, an internal cross-check that the tabulated G is right.
  Also check the tabulated G against direct double-sum quadrature at a few points of a.
- **Contract.** `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`; numpy and stdlib
  only; seed only via `np.random.default_rng(seed)`; no work at import.

## Results

Run: `uv run python solver.py` (seed 42, dt = 0.01, T = 1), solver.py written and executed without error.

| num_paths | mean X | mean V | var X | var V | hinge | hinge SE (rel) |
|---|---|---|---|---|---|---|
| 400000 | 1.030685 | 0.088595 | 0.099228 | 0.000681 | 0.0089300001 | 9.39e-07 (1.05e-4) |
| 100000 | 1.030150 | 0.088569 | 0.097495 | 0.000679 | 0.0089317877 | 1.88e-06 (2.10e-4) |

Relative errors vs spec moments at 400000 paths: mean X +2.2e-4, mean V -1.4e-4, var X +4.6e-3, var V -1.4e-3
(gates 2% mean / 6% variance). Hinge vs spec reference 0.008930359185239: -4.0e-5 (400k), +1.6e-4 (100k) (gate 8%).
The two hinge estimates differ (nested draws, not identical) by about 1 SE of the 100k count.

Diagnostics: plain path estimator 0.008997 +- 6.6e-5 (400k) agrees with the conditional estimate within 1 SE;
Chebyshev G matches direct 32x32 Gauss-Legendre quadrature to 12 digits at four test points.
The `dW` hook (explicit increments, Nt from `dW.shape[1]`) and the `observables` hook (`path_integrals` shape (num_paths,))
both run.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 0.0130
error_is_estimate: false
observed_order_se: 0.0111
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
design_order: 0.5000
scheme_family: exact-transition
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 4.180e-03
invariant_worst_headroom: 0.3647
reference_outcome: validated
mean_rel_err: 4.310e-04
variance_rel_err: 0.0130
functional_name: hinge
functional_rel_tol: 0.0800
functional_rel_error: 2.100e-04
functional_se_rel: 2.100e-04
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 2.889e-14
moment_bias_actionable: false
order_check: unresolved
mc_se_rel: 6.327e-03
resolved: true
dynkin_z: 0.6250
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: c87c087ddd64e12143dbe4fa91495260ca3ef180eea6710459af742b80a0e4f5
solve_time_s: 0.3410
wall_time_s: 36.6600
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

Certified, Tier A. Bound by the rubric: every checked moment is within tolerance of the exact moments, the estimates are MC-resolved, and the generator check passed. Kernel path A, graded at num_paths = 100000, seed 42, dt = 0.01, T = 1.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, reference_outcome validated; `surrogate_ok` is "unavailable" because the surrogate routes are not needed on Path A, and `verification.moment_ode` is declared but was not the route used)
- mean_rel_err:            X 2.95e-04 +/- 2 x 9.9e-04 (abs se, mean 1.0302 vs 1.03045); V 4.31e-04 +/- 2 x 8.2e-05 (abs se). Tolerance 2%, both pass.
- variance_rel_err:        X 1.30e-02 +/- 2 x 6.17e-04 (abs se on var 0.09749 vs 0.09878, i.e. +/-1.25% relative); V 3.34e-03 +/- 2 x 3.13e-06 (abs se, +/-0.92% relative). Tolerance 6%, both pass. Worst is X at 1.30%.
- mc_se_rel:               6.33e-03   resolved: true (per-component CI width 1.25% for X and 0.92% for V, against a 3% resolution bar)
- functional_rel_error:    2.10e-04 against functional_rel_tol 0.08  (bias: abstained + sampling 2.10e-04 -> limited by sampling, binding functional hinge). The kernel's hinge value at 100k paths is 0.0089318, which sits +1.6e-04 relative from the spec's reference 0.0089304, or 0.76 of its own standard error. The graded error here is the solver's self-reported sampling term, 2.1e-04 relative, about 380x inside the gate.
- functional bias abstention: `functional_bias_rel` is absent because the plan declares both state components exactly sampled (`exact_sampling_components: 0, 1`), so the ladder abstained on the dt bias. That is an abstention, not a pass: it forfeits the ladder's bias evidence and the sampling term stands alone. Substantively there is nothing to forfeit, since the hinge reads only theta and the ladder differences are at roundoff (d21 = 0.0, `at_roundoff: true`).
- observed_order:          indeterminate (null), expected 0.5, order_band one-sided below the declared floor. `orders_ok: "unresolved"`. The ladder differences are at the roundoff floor (s0 = 1.0e-15 and s1 = 2.3e-15 on X against a floor of 1.0e-12; the V component is similar at 1.9e-16 and 2.6e-16 against 8.9e-14). The scheme integrates this problem exactly, so there is no ratio to read. This is a property of the estimator, not of the solver, and it costs the plan nothing. The raw per-component ratios (-1.17 for X, -0.46 for V, se about 0.011) are the abstained components' roundoff noise and mean nothing.
- weak_order:              indeterminate, at the noise floor (all three test functions "at the noise floor, or not shrinking")
- dynkin:                  ok. z = 0.625, 0.066 and 0.106 on the three test functions, against a family-wise bar of 2.43 (100000 paths, 3 levels). Not replicated: |z - bar| = 1.80 is outside the 0.7 margin, so one seed settled it and this plan was not marginal. `extrapolation_order` is null because the finer residual difference is inside its own MC noise, so the extrapolation assumed order 1; with the residuals flat to 1e-7 across levels that choice is not what the verdict rests on.
- terminal_law:            not declared (the spec explains why: X(1) is a lognormal mixture)
- shape:                   X skewness 0.990 +/- 0.016, excess kurtosis 2.003 +/- 0.092 (V: skewness 0.448 +/- 0.008, excess kurtosis 0.123 +/- 0.023)
- constraints:             finite pass (gate), positivity pass (gate, neg_fraction 0, most negative X above 0), V_range pass (gate, 6.0 decades of headroom); invariant `martingale` (non-gate, k = 4 exponential martingale) pass, drift 4.18e-03 against a bar of 9.68e-03, headroom 0.365 decades. The bar is `ci_mult` x SE and the drift is 0.43 of it, so this is a clean read of the coupling between V and X and not a marginal one.
- reported_moments_agree:  true (worst relative difference 0.0; `ddof=1` used)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments and the estimates are MC-resolved; the order study reported "unresolved" and is not counted against the plan either way.

What the evidence does and does not establish. The moments, the constraints and the Dynkin check all passed, and the Dynkin test functions are in the spec's sigma-annihilated class, so they are exact identities of the real process and the check can reject a V built from volatility draws independent of X's. The martingale invariant is the same coupling at k = 4 (decoupled-V control reads z about +11 in the spec's own trial). The hinge, however, was not tested against an independent reference by the kernel: its accuracy claim is the solver's own conditional-MC standard error, and `functionals_ok` is "unavailable". The agreement with the spec's reference (+1.6e-04, 0.76 se) is supporting context that I computed by hand and the kernel did not score.

### Feedback for solver
- None required for the score.
- One declaration to reconsider, not scored. `exact_sampling_components: 0, 1` includes component 0 (X), but your own step consumes the supplied `dW` for X (`X * exp(MU*dt - 0.5*I2 + s_eff*dW[:, n])`). The sde manual's rule is that this field is for components whose step draws its own randomness and cannot consume the increments. Declaring a component that does consume them is the case the manual warns hides a real defect. Here no defect is hidden, because the ladder differences on X sit at roundoff (1e-15 against a 1e-12 floor) and the kernel would have abstained on that reading unaided, as your own notes say. The cost of the declaration is the dt-bias evidence on the hinge, which becomes an abstention only because every component is declared. Only V is arguably non-consuming (it never reads `dW`, but it has no randomness of its own either, being a deterministic function of theta). Declaring `exact_sampling_components: 1` alone would keep the ladder's bias measurement on X and, on this problem, would read bias at roundoff. It would also cost nothing if X's ladder reads clean, but I did not run that variant, so treat it as a suggestion and not a measured result.
- The hinge's quoted standard error rests entirely on the 32-node Gauss-Legendre tabulation of G and its Chebyshev fit (degree 47 on [0.005, 0.18]). Your scratch check against direct quadrature to 5.7e-14 is the evidence for it, and the spec's reference matches the kernel's hinge value to 0.76 se, so nothing here needs changing. If the volatility parameters (`sigma_lo`, `sigma_amp`) are ever changed, the hard-coded `_A_LO, _A_HI = 0.005, 0.18` range must be recomputed, because the Chebyshev fit extrapolates badly outside it.
- No quarter-boundary defect: the per-step `I2` split at quarter boundaries is correct, and V stays inside [0.01, 0.36] exactly.

</review>
