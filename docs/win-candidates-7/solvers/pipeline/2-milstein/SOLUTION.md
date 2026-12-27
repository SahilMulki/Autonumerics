---
id: 2
plan_slug: milstein
scheme: milstein
scheme_family: milstein
exact_sampling_components: 1
strategy: Scalar Milstein on the X component, with M = 2 Brownian-bridge substeps per graded step consuming the supplied increments, V integrated exactly from the per-path volatility draws, and the hinge estimated directly from the simulated paths as an independent discretised route to the graded price.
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
- One Brownian channel; it drives X only. V carries no noise. There is no Lévy area, so the noise is trivially commutative.
- Columns of `terminal_paths`: (X, V).

Quantity of interest (`functionals["hinge"]`, gated at 8% relative):

    hinge = E[ exp(-A / a0) * (X(1) - K)^+ ],   A = int_0^{1/2} sigma(t)^2 dt = (sigma_1^2 + sigma_2^2)/4,
    K = 1.45,  a0 = 0.05.   (No discount factor.)

Exact terminal moments (T = 1): E[X] = 1.030454533953517, Var X = 0.0987779221583569,
E[V] = 0.08860750360750361, Var V = 0.000681530445464428. Gates: variance rel. err < 6%, mean
rel. err < 2%. Hinge reference: 0.008930359185239.

## Numerical Scheme

- **Method**: Milstein (scalar correction on X only); V exact.
- **dt**: the graded `dt` = 0.01 is supplied by the caller and is the outer grid
  (`Nt = max(1, round(T/dt))`, `dt = T/Nt`). Do not hardcode a step.
- **Internal substeps**: fixed **M = 2** per outer step, h = dt/M. Use a fixed count, not a cap on h,
  so the order ladder stays alive.
- **num_paths**: graded calls are 400000 and then 100000 (same `dt`, `T`, `seed`).
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: X component only, `0.5 * sigma^2 * X_n * (w^2 - h)`, where w is the
  substep increment. V gets none. dg/dX = sigma(t).
- **Expected strong order**: 1.0 (spec `expected_strong_order_milstein`)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (closed form, Tier A). Dynkin runs on the spec's three
  sigma-annihilated test functions; the non-gate martingale invariant
  `e^{8V} cos(4(log X + V/2 - mu T))` has expectation 1.

### The step

Draw the volatility block **first**, then the Brownian block:

```
rng   = np.random.default_rng(seed)
theta = np.sqrt(1 - (1 - rng.random((num_paths, 4)))**0.2)   # FIRST, always
sig   = 0.10 + 0.50 * theta
if dW is None:  dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))
else:           Nt = dW.shape[1]; dt = T / Nt
h = dt / M
```

Per outer step n, split the supplied increment by a Brownian bridge so the substeps sum back to it
exactly:

```
Z   = sqrt(h) * rng.standard_normal((num_paths, M))        # note the sqrt(h) scaling
sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n+1] / M  # rows sum to dW[:, n]
for j in range(M):
    I2 = exact integral of sigma(t)^2 over the substep; s = sqrt(I2 / h)   # = sigma_k when aligned
    w  = sub[:, j]
    X  = X * (1 + mu*h + s*w + 0.5*s*s*(w*w - h))           # Milstein, uses X_n
    V  = V + I2
```

With M = 1 there is no bridge: use `w = dW[:, n]` directly.

### Choice of M, measured

Bias against the exact conditional-lognormal step on the same Brownian path (CRN), 400k paths,
dt = 0.01:

| M | mean rel. bias | variance rel. bias | hinge rel. bias |
|---|---|---|---|
| 1 | -4.0e-6 | -6.4e-4 | -1.0e-3 |
| 2 | -2.0e-6 | -3.2e-4 | -5.1e-4 |
| 4 | -1.0e-6 | -1.6e-4 | -2.6e-4 |
| 8 | -5.0e-7 | -8.0e-5 | -1.3e-4 |

The moments stop moving within a small fraction of their gates already at M = 1. The M = 1 to M = 2 change is
0.5% of the 6% variance gate and 0.6% of the 8% hinge gate. M = 2 is chosen so that the hinge bias
(5e-4) sits at about 1/14 of the plain path estimator's sampling SE (7.4e-3 relative at 400k). The
binding error is then sampling, not dt. The solver should rerun at M, 2M, 4M on its own code and
confirm that the variance and the hinge move by less than about 1e-3 relative.

### The hinge

Estimate it **from the simulated paths**, so this plan is an independent discretised route to the
graded price:

```
A = (sig[:,0]**2 + sig[:,1]**2) / 4        # from theta; equals V(1/2) on an aligned grid
y = np.exp(-A / a0) * np.maximum(X_T - K, 0.0)
functionals["hinge"]   = mean(y)
functional_se["hinge"] = std(y, ddof=1) / sqrt(num_paths)
```

Expected relative SE: about 7.4e-3 at 400k and 1.5e-2 at 100k, against the 8% gate. The 100k theta block
is the first 100k rows of the 400k block, so the two estimates are nested and differ by about
1.3e-2 relative. That is genuine sampling noise, consistent with the reported SE.

## Implementation Notes

- **`exact_sampling_components: 1`**. V is computed from the volatility draws and never consumes the
  supplied dW, so its CRN differences are zero and it carries no strong order to measure. X **is**
  stepped with the supplied increments and is not declared. The order study must see X's strong
  order of 1.0. A reading near 0.5 means the Milstein correction is wrong (sign, or using X_{n+1}).
  A reading near 0 means dW is not being consumed or theta changes between levels.
- **CRN determinism (critical).** theta must be identical whether or not dW is supplied and for any
  Nt. Draw the `(num_paths, 4)` uniform block first, before any normal. When dW is supplied, the only
  extra randomness is the bridge normals, drawn after theta from the same rng.
- **Quarter boundaries.** At the graded dt = 0.01 and M = 2 they are substep nodes. Still compute each
  substep's I2 as the exact integral of sigma^2, split at a boundary if one falls inside, using
  overlap lengths `max(0, min(t_b, k/4 + 1/4) - max(t_a, k/4))`. Drive X with s = sqrt(I2/h)
  so V stays consistent with the volatility that drove X.
- **Positivity.** The Milstein factor for GBM equals `0.5 (s w + 1)^2 + 0.5 + mu h - 0.5 s^2 h`,
  which is strictly positive for s^2 h < 1. So X > 0 without any guard. Do not add a clip.
- **Observables (Dynkin).** phi is called on the `(num_paths, 2)` state `[X, V]` at each **outer**
  node. Accumulate `0.5*(phi(S_n) + phi(S_{n+1}))*dt` and return `path_integrals`. V must be the
  running integral at every node.
- **Constraints.** X > 0, V(1) in [0.01, 0.36] exactly, all finite.
- **Cost.** 200 substeps x 400k paths is a few seconds in numpy. Generate the bridge normals one outer
  step at a time.
- **Return dict.** `terminal_paths` `(num_paths, 2)` columns (X, V); `empirical_mean`,
  `empirical_variance` (ddof=1) as lists; `functionals = {"hinge": float}`; `functional_se`;
  `num_paths`, `dt`, `T`; `path_integrals` when observables are passed.
- **Contract.** `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`; numpy and stdlib
  only; seed only via `np.random.default_rng(seed)`; no work at import.

## Results

Run: `uv run python workspace/sde_variance_damped_call/plans/2-milstein/solver.py` (seed 42, dt = 0.01, T = 1, M = 2 substeps).

| num_paths | mean X | var X | mean V | var V | hinge (SE) |
|---|---|---|---|---|---|
| 400000 | 1.030682 | 0.099197 | 0.088595 | 6.8059e-4 | 8.9927e-3 (6.64e-5) |
| 100000 | 1.030148 | 0.097464 | 0.088569 | 6.7926e-4 | 8.8754e-3 (1.29e-4) |
| exact | 1.030455 | 0.098778 | 0.088608 | 6.8153e-4 | 8.9304e-3 |

At 400k paths: mean X rel. err 2.2e-4, var X rel. err 4.2e-3, mean V 4.4e-4, var V 1.5e-3, hinge 6.9e-3. At 100k: var X 1.3e-2, hinge 6.3e-3. All inside gates (6% var, 2% mean, 8% hinge). The two hinge values differ and agree within sampling noise.

Checks: X > 0 (min 0.22), V(1) in [0.016, 0.239] within [0.01, 0.36], all finite. `dW` hook works (Nt and dt taken from dW.shape[1], including Nt not divisible by 4). `observables` hook works (returns `(num_paths,)` arrays). Local CRN ladder (20k paths, Nt = 100/200/400/800, shared dW) gives successive RMS differences 9.5e-5 / 4.8e-5 / 2.4e-5, i.e. strong order 0.995 and 1.006, consistent with Milstein order 1.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 0.0133
error_is_estimate: false
observed_order: 0.9725
observed_order_se: 0.0110
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 1.277e-04
strong_rel_err_se: 9.630e-07
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 4.392e-03
invariant_worst_headroom: 0.3431
reference_outcome: validated
mean_rel_err: 4.310e-04
variance_rel_err: 0.0133
functional_name: hinge
functional_rel_tol: 0.0800
functional_rel_error: 0.0147
functional_bias_rel: 1.267e-04
functional_se_rel: 0.0146
functional_limited_by: sampling
moment_bias_binding: mean
moment_bias_frac_tol: 1.134e-12
moment_bias_actionable: false
order_check: unresolved
mc_se_rel: 6.326e-03
resolved: true
dynkin_z: 0.6226
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 735cbf25b130283e8e983d1da7729b3fdc244fb8b683619f38c68ae0552a2d85
solve_time_s: 0.6960
wall_time_s: 64.7400
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

Certified, Tier A (`analytic`, reference validated). Bound by the rubric; the certification cap is also 10. Kernel path A at 100000 paths, dt = 0.01, seed 42, `ci_mult` 2.0.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, `reference_outcome: validated`; `surrogate_ok` is `unavailable` because Path A never needs a surrogate, so it is not a skip of anything required)
- mean_rel_err:            X 2.97e-4 +/- 2.0 x 9.6e-4 ; V 4.31e-4 +/- 2.0 x 9.3e-4  (gate 2%; both are far inside their own interval)
- variance_rel_err:        X 1.33e-2 +/- 2.0 x 6.2e-3 ; V 3.34e-3 +/- 2.0 x 4.6e-3  (gate 6%; binding is X at 1.33e-2, which is 22% of the gate)
- mc_se_rel:               6.33e-3   resolved: true  (X CI width 1.25e-2 and V CI width 9.2e-3 against a 3.0e-2 bar)
- functional_rel_error:    1.47e-2 against functional_rel_tol 8.0e-2  (bias 1.27e-4 + sampling 1.46e-2 -> limited by sampling, binding functional `hinge`). The solver's own hinge at 100k is 8.875e-3 against the reference 8.930e-3; the kernel's ladder value is 9.039e-3. The ladder reads hinge order 0.993, so the bias term is a measured quantity here, not an abstention. The plan declares only V exact, so the bias is charged in full, and it is 0.16% of the gate.
- observed_order:          0.9725 +/- 0.0110 on X (expected 1.0, one-sided below the declared floor; the median-pair reading is 0.951 +/- 0.0125 and the family-wise reverse-triangle bound used 0.949). `order_check: unresolved` is the overall verdict, and it comes from the V component alone (see below), not from X. X's own per-component `orders_ok` is true.
- weak_order:              0.959 on the pooled reading (expected 1.0, in band; the per-component X reading is mostly "at the noise floor, or not shrinking", so treat it as indeterminate rather than as evidence)
- strong error:            1.28e-4 +/- 9.6e-7 relative on X at the graded dt (reverse-triangle bound 1.81e-4); no strong-error gate is declared, so it is context only
- dynkin:                  ok, z = 0.62 against the family-wise bar 2.43, single seed. `dynkin_replicated: false`: the plan was not marginal, since |z - bar| is 1.8, so one seed settled it. The three declared test functions are all in the sigma-annihilated class, so this is an exact identity of the real process. It covers the coupling of V to the same sigma that drives X.
- terminal_law:            not declared by the spec (X(1) is a lognormal mixture), so `unavailable`, not a pass
- shape:                   X skewness 0.989 +/- 0.016, excess kurtosis 2.00 +/- 0.092 at 100k (V: 0.448 +/- 0.008 and 0.123 +/- 0.023). The spec's note estimates 2.43 for the kurtosis; 2.00 is a heavy-tailed sample statistic and is reported, not scored.
- constraints:             finite pass, positivity pass, V_range pass (all gate: true; drifts 0.0 against bars 1e-8 / 1e-10 / 1e-8, no `gate_violation`, `neg_fraction` 0). Non-gate invariant `martingale` passes with drift 4.39e-3 against its bar 9.68e-3 (headroom 0.34 decades), i.e. about 45% of its bar, and its purpose is exactly to catch a V built from volatility draws other than the ones driving X.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. "every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved (the order study reported 'unresolved' and is not counted against the plan either way)". The certification cap is 10 (Tier A, closed form validated against the spec's own operator, IC and BC).

Skip vocabulary, stated explicitly so none of it is read as a pass:
- `orders_ok: unresolved` is an estimator abstention, not a solver defect and not a failure. `detail.orders_ok.abstained` is on component 1 (V). V is integrated exactly and consumes no Brownian increment, so its CRN pathwise differences are 1.0e-15 and 9.3e-16 against a roundoff floor of 8.9e-14: the scheme integrates that component exactly, and the ratio of two roundoff numbers is not a rate. It costs the plan nothing by design. The strong order of the component that does carry a scheme, X, was measured and cleared: 0.9725 +/- 0.0110, which separates Milstein (1.0) from Euler-Maruyama (0.5) by a wide margin. The Milstein claim in `SOLUTION.md` is therefore corroborated by the source and by the ladder, and no `milstein_claim` cap applies.
- `cross_check_ok`, `cross_plan_agreement`, `terminal_law_ok`, `cross_moment_ok`, `temporal_ok`: `unavailable`, since nothing in the spec or the pool gave them inputs. Not failures.
- `accuracy_seed_study` and `accuracy_refine`: `not_run`, because the graded error (0.0133) already resolved against its own bar (0.01265), so there was nothing for more seeds to decide.

### Feedback for solver
- None required for the score; it is 10. Three observations, none of which changes it.
- `exact_sampling_components: 1` is correct but not load-bearing. V takes no part in the step's randomness, so the kernel would have abstained on it from the roundoff test alone. Keep it: the declaration is accurate, since V never reads `dW`, and X, the component that is actually stepped with the supplied increments, is rightly left undeclared, which is why its order was measured.
- The hinge is sampling-limited (functional SE 1.46e-2 of the 8e-2 gate, bias 1.3e-4), so M = 2 substeps are not buying accuracy: the plan's own table puts the M = 1 hinge bias at 1.0e-3 against the 8e-2 gate. If cost ever matters, M = 1 gives the same graded result and halves the work, and the unconditional `rng.standard_normal` bridge draw is then not needed. This is optional and not a defect.
- If a later plan wants to tighten the hinge rather than only meet the gate, the lever is variance, not `dt`: `A` and the volatility draws are known before the Brownian block is used, so conditioning on theta (a Black-Scholes price per path) removes the X sampling leg entirely. That is a different plan, not a fix to this one.

</review>
