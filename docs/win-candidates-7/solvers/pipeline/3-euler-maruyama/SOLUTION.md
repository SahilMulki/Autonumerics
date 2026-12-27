---
id: 3
plan_slug: euler-maruyama
scheme: euler-maruyama
scheme_family: euler-maruyama
exact_sampling_components: 1
strategy: Euler-Maruyama on X with M = 8 Brownian-bridge substeps per graded step consuming the supplied increments, V integrated exactly from the per-path volatility draws, and the hinge estimated from the simulated paths. This is the baseline control.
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
- Columns of `terminal_paths`: (X, V).

Quantity of interest (`functionals["hinge"]`, gated at 8% relative):

    hinge = E[ exp(-A / a0) * (X(1) - K)^+ ],   A = int_0^{1/2} sigma(t)^2 dt = (sigma_1^2 + sigma_2^2)/4,
    K = 1.45,  a0 = 0.05.   (No discount factor.)

Exact terminal moments (T = 1): E[X] = 1.030454533953517, Var X = 0.0987779221583569,
E[V] = 0.08860750360750361, Var V = 0.000681530445464428. Gates: variance rel. err < 6%, mean
rel. err < 2%. Hinge reference: 0.008930359185239.

## Numerical Scheme

- **Method**: Euler–Maruyama on X; V exact.
- **dt**: the graded `dt` = 0.01 is supplied by the caller and is the outer grid
  (`Nt = max(1, round(T/dt))`, `dt = T/Nt`). Do not hardcode a step.
- **Internal substeps**: fixed **M = 8** per outer step, h = dt/M. Use a fixed count, not a cap on h.
- **num_paths**: graded calls are 400000 and then 100000 (same `dt`, `T`, `seed`).
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none (EM).
- **Expected strong order**: 0.5 (spec `expected_strong_order`; multiplicative noise)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (closed form, Tier A). Dynkin runs on the spec's three
  sigma-annihilated test functions; the non-gate martingale invariant
  `e^{8V} cos(4(log X + V/2 - mu T))` has expectation 1.

### The step

```
rng   = np.random.default_rng(seed)
theta = np.sqrt(1 - (1 - rng.random((num_paths, 4)))**0.2)   # FIRST, always
sig   = 0.10 + 0.50 * theta
if dW is None:  dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))
else:           Nt = dW.shape[1]; dt = T / Nt
h = dt / M
# per outer step n:
Z   = sqrt(h) * rng.standard_normal((num_paths, M))
sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n+1] / M   # rows sum to dW[:, n]
for j in range(M):
    I2 = exact integral of sigma(t)^2 over the substep; s = sqrt(I2 / h)
    X  = X * (1 + mu*h + s*sub[:, j])
    V  = V + I2
```

### Choice of M, measured

Bias against the exact conditional-lognormal step on the same Brownian path (CRN), 400k paths,
dt = 0.01:

| M | mean rel. bias | variance rel. bias | hinge rel. bias |
|---|---|---|---|
| 1 | +5e-7 | -1.29e-3 | -6.2e-3 |
| 2 | -9e-6 | -6.8e-4 | -3.2e-3 |
| 4 | -6e-6 | -3.6e-4 | -1.7e-3 |
| 8 | -2e-6 | -1.5e-4 | -8.1e-4 |

At M = 1 the hinge bias (6.2e-3) is about as large as the path estimator's sampling SE (7.4e-3 at 400k).
It halves with each doubling of M, as expected for the weak order of 1 that Euler–Maruyama has on this kinked payoff. M = 8 puts it at
about 1/9 of the SE. The moments are far inside their gates at every M. The solver should confirm on
its own code that going from M to 2M moves the hinge by less than about 1e-3 relative.

### The hinge

From the simulated paths:

```
A = (sig[:,0]**2 + sig[:,1]**2) / 4        # from theta; equals V(1/2) on an aligned grid
y = np.exp(-A / a0) * np.maximum(X_T - K, 0.0)
functionals["hinge"]   = mean(y)
functional_se["hinge"] = std(y, ddof=1) / sqrt(num_paths)
```

Expected relative SE: about 7.4e-3 at 400k and 1.5e-2 at 100k, against the 8% gate. The two counts are
nested (theta drawn first), so they differ by a genuine sampling amount.

## Implementation Notes

- **`exact_sampling_components: 1`**. V never consumes dW. X is stepped with the supplied increments
  and is not declared. Its strong order (0.5) is what the order study measures, and a reading near
  0 means dW is not consumed or theta changes between levels.
- **CRN determinism (critical).** theta must be identical whether or not dW is supplied and for any
  Nt. Draw the `(num_paths, 4)` uniform block first. The only other randomness when dW is supplied is
  the bridge normals, drawn after theta.
- **Quarter boundaries.** Aligned at the graded dt. Still compute I2 per substep as the exact
  integral of sigma^2, splitting at a boundary if one falls inside, and drive X with s = sqrt(I2/h).
- **Positivity.** An EM factor `1 + mu h + s w` goes negative only for w < -(1 + mu h)/s. With
  s <= 0.6 and h = 1.25e-3 that is about 47 standard deviations, so it never happens. A failure here is a bug.
- **Observables (Dynkin).** phi on the `(num_paths, 2)` state `[X, V]` at each outer node;
  trapezoid accumulation; return `path_integrals`. V must be the running integral at every node.
- **Cost.** 800 substeps x 400k paths is roughly 5–10 s in numpy. Generate the bridge normals one outer
  step at a time and do not allocate the full substep array.
- **Return dict.** `terminal_paths` `(num_paths, 2)` columns (X, V); `empirical_mean`,
  `empirical_variance` (ddof=1) as lists; `functionals = {"hinge": float}`; `functional_se`;
  `num_paths`, `dt`, `T`; `path_integrals` when observables are passed.
- **Contract.** `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`; numpy and stdlib
  only; seed only via `np.random.default_rng(seed)`; no work at import.

## Results

`solver.py` implements the plan as written: theta drawn first from `default_rng(seed)`, EM on X with M = 8
Brownian-bridge substeps per outer step (rows of the bridge sum exactly to the supplied `dW[:, n]`), V
integrated exactly (per-substep exact integral of sigma^2, so non-aligned quarter boundaries are handled),
hinge from the simulated paths with `A = (sigma_1^2 + sigma_2^2)/4`. `dW` and `observables` hooks both
work; V and theta are bit-consistent across Nt (max |V_100 - V_50| = 4e-16).

Run: `solve_sde(400000, 0.01, 1.0, seed=42)`

| quantity | empirical | exact |
|---|---|---|
| mean X | 1.030683 | 1.030455 |
| mean V | 0.0885950 | 0.0886075 |
| variance X | 0.0992113 | 0.0987779 |
| variance V | 0.000680594 | 0.000681530 |
| hinge | 0.00898994 (SE 6.64e-05, rel. 7.4e-3) | 0.008930359 |

Run: `solve_sde(100000, 0.01, 1.0, seed=42)`: mean (1.030150, 0.0885693), variance (0.0974802, 0.000679256),
hinge 0.00887609 (SE 1.29e-04). The two hinge values differ and agree within sampling noise.

Relative errors at 400k: mean X 2.2e-4, variance X 4.4e-3, variance V 1.4e-3, hinge +0.66% (gate 8%).
The "M to 2M moves the hinge by less than 1e-3" check was not re-run; the plan's tabulated CRN bias
(8.1e-4 at M = 8) is taken as given.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 0.0131
error_is_estimate: false
observed_order: 0.4935
observed_order_se: 0.0111
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 5.462e-03
strong_rel_err_se: 3.768e-05
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 3.955e-03
invariant_worst_headroom: 0.3888
reference_outcome: validated
mean_rel_err: 4.310e-04
variance_rel_err: 0.0131
functional_name: hinge
functional_rel_tol: 0.0800
functional_rel_error: 0.0147
functional_bias_rel: 1.503e-04
functional_se_rel: 0.0146
functional_limited_by: sampling
order_check: unresolved
mc_se_rel: 6.318e-03
resolved: true
dynkin_z: 0.6289
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 5ef5d7d91c26fb3d03e5e3aaf14826bf5d84f023f68677f6cc49b83e76eb3f61
solve_time_s: 1.5050
wall_time_s: 69.8500
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (analytic_moments, reference validated against the spec's own generator; moment ODE not needed)
- mean_rel_err:            4.31e-04 (V, binding) and 2.95e-04 (X), tol 2e-2; +/- 2.0 x se (9.9e-04 on E[X], 8.2e-05 on E[V]) at 100000 paths
- variance_rel_err:        1.31e-02 (X, binding) and 3.34e-03 (V), tol 6e-2; X variance 0.097480 +/- 2.0 x 6.16e-04 against exact 0.098778
- mc_se_rel:               6.32e-03   resolved: true (CI widths 1.25e-02 on X and 9.2e-03 on V against a 3e-02 bar)
- functional_rel_error:    1.47e-02 against functional_rel_tol 8.0e-02  (bias 1.50e-04 + sampling 1.456e-02 -> limited by sampling, binding functional hinge). Hinge 0.008876 at 100k against reference 0.0089304 (true error 0.61%, well inside both the gate and its own 1.5% standard error). The sampling term is the whole of it; the dt bias is two orders below the gate
- observed_order:          0.4935 +/- 0.0111 on component 0 (X), expected 0.5, one-sided band below the declared floor. The shortfall of 0.0065 is under one standard error and the component's own verdict is pass
- order_check:             headline `orders_ok: unresolved`. This is the abstention on component 1 (V), which the plan declares exactly sampled and which does not consume dW; its ladder differences sit at the roundoff scale (1.9e-16 / 2.6e-16 against a 9e-14 floor), so there is no ratio to take. Property of the estimator, not of the solver, and not counted against the plan. Component 0 stands on its own at orders_ok: true. Not a pass of V's order, just the forfeit of that evidence
- weak_order:              indeterminate, at the noise floor (all three observables w0, w1 within noise, none used)
- dynkin:                  ok. z = 0.63 against family-wise bar 2.43 on the worst of three sigma-annihilated test functions (z = 0.11, 0.07, 0.63); extrapolation order 0.92 measured on the third. dynkin_replicated: false, the plan was not marginal (|z - bar| = 1.80, outside the 0.7 margin), one seed settled it. Not established by this check: the generator is built from the spec's own drift and diffusion with sigma frozen at its RMS value, which is exact only on the sigma-annihilated test class used here
- terminal_law:            not declared (X is a lognormal mixture, no implemented law applies)
- shape:                   skewness 0.987 +/- 0.016, excess kurtosis 1.99 +/- 0.09 on X; skewness 0.448 +/- 0.008, excess kurtosis 0.123 +/- 0.023 on V. Reported, not graded
- constraints:             finite pass, positivity pass, V_range pass (all gates, headroom 6.0 decades, neg_fraction 0); non-gate martingale invariant pass, drift 3.96e-03 against bar 9.68e-03, worst headroom 0.39 decades. This is the tightest margin in the run and it is the coupling check (V built from the same sigma that drives X); it passes
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved (the order study reported 'unresolved' and is not counted against the plan either way)

Skips and vocabulary: `surrogate_ok: unavailable` and `cross_plan_agreement: unavailable` are not failures (Path A, closed form used; no sibling plan to compare). `cross_check_ok: unavailable` (spec declares no ordering). The accuracy seed study and refinement did not run (`not_run`): the graded error 0.01314 already clears its own resolution bar of 0.01264. `reported_moments_agree` is true (worst relative difference 1.1e-14). No agent cap applied: `SOLUTION.md` describes Euler-Maruyama with 8 Brownian-bridge substeps and `solver.py` implements exactly that (rows of the bridge sum to the supplied `dW[:, n]`, theta drawn before any Brownian block, V integrated exactly), and the declaration of `exact_sampling_components: 1` is on the component that is genuinely not stepped with the supplied increments.

### Feedback for solver
- None

</review>
