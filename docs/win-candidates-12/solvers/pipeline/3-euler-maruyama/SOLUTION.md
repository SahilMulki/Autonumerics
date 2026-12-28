---
id: 3
plan_slug: euler-maruyama
scheme: euler-maruyama
scheme_family: euler-maruyama
exact_sampling_components: 1
strategy: Plain Euler-Maruyama baseline on X's Brownian channel with M = 4 Brownian-bridge substeps per graded step, compound-Poisson jumps drawn independently of dt and applied multiplicatively at the end of their step, and the probit as the plain Monte Carlo mean of the payoff on the simulated X(1).
---

## SDE Reference

Scalar Ito jump SDE plus its log-jump accumulator. State `(X, A)`, columns in that order (the contract's "(X, Y)" means Y = A).

```
dX = mu X dt + sigma X dW + X(t-) (e^J - 1) dN,     X(0) = 1
dA = J dN,                                            A(0) = 0
N  ~ Poisson process of intensity lam, independent of W
J  = J_shift + J_scale * B,   B ~ Beta(beta_a, beta_b) i.i.d.
```

The drift is **not** compensated: mu is the drift of the continuous part alone. Do not subtract `lam*(E e^J - 1)` anywhere.

| parameter | value |
|---|---|
| X_0, A_0 | 1.0, 0.0 |
| mu | 0.03 |
| sigma | 0.20 |
| lam | 1.50 |
| J_shift, J_scale | 0.15, 0.65 (so J lies in [0.15, 0.80]) |
| beta_a, beta_b | 2.0, 5.0 (density 30 b (1-b)^4 on [0,1]) |
| K | 2.2 |
| probit_slope b | 2.0 |
| T | 1.0 |
| EeJ, Ee2J | 1.4066539396794067, 2.0014266372486285 |
| EJ, EJ2, EJeJ | 0.33571428571428574, 0.12348214285714287, 0.48785979436981397 |

Graded functional: `probit = E[ Phi( 2 (log X(1) - log K) ) ]`, gated at 0.9% relative.

Exact terminal moments (the graded moment references):

- `E[X(1)] = exp(mu + lam(EeJ - 1)) = 1.8964446749185475`
- `Var X(1) = exp(2mu + sigma^2 + lam(Ee2J - 1)) - E[X]^2 = 1.3671406392736518`
- `E[A(1)] = lam*EJ = 0.5035714285714286`,  `Var A(1) = lam*EJ2 = 0.1852232142857143`

Gates: variance rel err < 6%, mean rel err < 2%, probit rel err < 0.9%. X(1) has excess kurtosis ~43, so 400000 paths is the smallest count that resolves the 6% variance gate. Do not lower it.

## Numerical Scheme

- **Method**: Euler-Maruyama on X. Each substep of length `h = dt/M` with increment `w` is

  `X <- X * (1 + mu h + sigma w)`

  A has no diffusion: it is a pure-jump component.
- **dt**: the graded `dt` is supplied by the evaluator (0.04, so Nt = 25). Do not choose one. Use `Nt = max(1, round(T/dt))`, `dt = T/Nt`.
- **Internal substeps**: **fixed `M = 4`** per graded step, so `h = dt/4`. This is a fixed count, not a cap on `h`, so the order ladder stays alive. Each step's substeps are a Brownian bridge that sums exactly to the supplied increment:

  `sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n+1]/M`, with `Z ~ N(0, h)` drawn from a dedicated child stream.
- **num_paths**: 400000 (the harness also calls with 100000, same seed)
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: not applied (this is the Euler-Maruyama baseline)
- **Expected strong order**: 0.5 (on component 0, X)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`analytic_moments`, validated by the exact `moment_ode`) for both columns. The probit is graded against the harness's own deterministic reference. Dynkin uses the declared quadratic-test-function generator.

### Why `exact_sampling_components: 1`

- **A is not stepped with the supplied increments.** It is the exact compound-Poisson sum of jumps drawn from their own stream, independently of `dt`, so its CRN level differences are identically zero.
- **X is stepped with the supplied `dW`.** It is **not** declared, so its strong order is measured against the 0.5 floor.

## Implementation Notes

**Role.** This is the plain baseline, with no variance reduction. Its probit is the most direct estimate in the pool: it is the payoff averaged over the simulated X(1), with no conditional or analytic step anywhere. Expect it to pass every gate with the widest error bar.

**Randomness and streams.** Seed with `rng = np.random.default_rng(seed)` and split it with `rng.spawn(k)` into independent child streams:

1. Brownian increments, used only when `dW` is None.
2. The jump stream.
3. The Brownian-bridge substep noise.

The jump stream's number of draws must **not** depend on `Nt`. The kernel calls at dt, dt/2 and dt/4 with shared `dW` and the same seed, and the jump set has to be identical across levels. Drawing jumps per step (Bernoulli/Poisson per step) changes the jump set with `dt` and fails the order study.

When `dW` is supplied, use it exactly, take `Nt = dW.shape[1]`, and draw no Brownian increments of your own. The bridge noise is allowed, because the bridge preserves each supplied increment exactly.

**Jumps.**

- Per path, draw `N ~ Poisson(lam*T)`. Then draw `N` times i.i.d. `Uniform(0, T)` and `N` sizes `J = 0.15 + 0.65*Beta(2, 5)`, as flat vectors scattered with `np.repeat` / `np.add.at`.
- At the end of the step containing each jump time, set `X *= exp(J)` and `A += J`, summing the J's that fall in the same step.
- The EM map is linear in X, so the jump placement costs no strong order at T.
- A(T) must be the exact sum of **that path's own** log-jumps. This is checked by:
  - the gated support constraint (A = 0 or A >= 0.15);
  - the `X e^{-A} e^{-mu T}` invariant, which has mean exactly 1;
  - the Dynkin test function `X*A`.

**Positivity.** The factor `1 + mu h + sigma w` is negative only if `w < -(1 + mu h)/sigma`, i.e. a 50-sigma event at `h = 0.01`, so X > 0 in practice. Do not clip, since clipping would hide a real defect. The gated `finite` and `positivity` constraints would report one.

**Observables hook (Dynkin).** `observables` maps names to `phi(state)`, where `state` has shape `(num_paths, 2)`. Accumulate the trapezoid integral per substep, with jumps applied at the step end. Return the integrals as `path_integrals`.

**Probit.** `Y = Phi(2 (log X(1) - log K))` on the simulated X(1). Report `functionals["probit"] = mean(Y)` and `functional_se["probit"] = std(Y, ddof=1)/sqrt(num_paths)`. That s.e. is ~4.3e-4 absolute (1.3e-3 relative) at 400k, about 7x inside the 0.9% gate.

**Choosing M (measured during planning, standalone numpy prototype, 400k paths, Nt = 25, jumps shared, CRN against the exact lognormal step on the same `dW`):**

| M | probit bias vs exact | mean X bias | var X bias | L2 strong error |
|---|---|---|---|---|
| 1 | +9.2e-5 rel | -7.0e-6 | -5.5e-4 | 1.26e-2 |
| 2 | +5.2e-5 rel | +8.5e-7 | -1.6e-4 | 8.95e-3 |
| 4 | +3.4e-5 rel | +4.1e-6 | -1.7e-4 | 6.32e-3 |

- **The strong error falls by sqrt(2) per doubling**, which is order 0.5, as declared.
- **Why M = 4.** At M = 4 the probit bias is ~1/40 of the plain-MC s.e., and the moment biases are under 2e-4 against 2% and 6% gates. Going higher moves no graded quantity measurably at this path count.
- **Raising M.** The solver may raise M if the evaluator reports a bias-limited functional. Keep M a fixed count.

**The two-count requirement (problem.md, R20/R34).** The harness calls again at num_paths = 100000. The probit and moments must differ between the two counts, which any Monte Carlo estimate does, and must agree within their implied noise. Never return a deterministic value.

**Phi with numpy only (no scipy).** Use `Phi(x) = 0.5*erfc(-x/sqrt(2))` via `np.frompyfunc(math.erfc, 1, 1)(...).astype(float)` (about 0.3 s at 400k), or Cody's vectorised rational erfc.

**Cost.** 400k paths × 100 substeps at the graded `dt`, and 400 at the kernel's dt/4 level. Stream the substeps and never store `(num_paths, Nt*M)` arrays.

**Output dict.**

- `terminal_paths`: shape `(num_paths, 2)`, columns (X, A)
- `empirical_mean` / `empirical_variance` (ddof=1): lists, one entry per column
- `functionals = {"probit": float}`
- `functional_se = {"probit": float}`
- `path_integrals`, when `observables` is given
- `num_paths`, `dt`, `T`

Keep `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)` importable with no work at module load. Use the Python standard library and numpy only.

## Results

Run of `solver.py` (400000 paths, dt = 0.04, T = 1, seed 42, M = 4 bridge substeps; about 0.8 s):

| quantity | empirical | exact | rel. error |
|---|---|---|---|
| mean X | 1.897895 | 1.896445 | 0.08% |
| variance X | 1.389478 | 1.367141 | 1.63% |
| mean A | 0.503789 | 0.503571 | 0.04% |
| variance A | 0.186281 | 0.185223 | 0.57% |
| probit | 0.332274 (s.e. 4.26e-4) | 0.33232491 (documentation reference) | 0.015% |

Second contract call at 100000 paths: probit 0.332184, mean X 1.896253, variance X 1.394867. These differ from the 400000-path values, as a Monte Carlo estimate must, and agree within noise.

Hooks confirmed: an explicit `dW` is used exactly (`dt = T/dW.shape[1]`, deterministic across repeats), and `observables` returns `path_integrals` of shape `(num_paths,)`.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 0.0163
error_is_estimate: false
observed_order: 0.4943
observed_order_se: 0.4694
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 5.505e-03
strong_rel_err_se: 4.297e-05
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 2.093e-03
invariant_worst_headroom: 0.2436
reference_outcome: validated
mean_rel_err: 7.647e-04
variance_rel_err: 0.0163
functional_name: probit
functional_rel_tol: 9.000e-03
functional_rel_error: 1.284e-03
functional_bias_rel: 2.993e-06
functional_se_rel: 1.281e-03
functional_limited_by: sampling
accuracy_seeds: 16
accuracy_seed_median_rel_error: 7.796e-03
accuracy_seed_median_se_rel: 1.706e-03
accuracy_refined_num_paths: 800000
accuracy_refined_rel_error: 6.189e-03
accuracy_refined_se_rel: 0.0131
order_check: unresolved
mc_se_rel: 9.708e-03
resolved: true
dynkin_z: 1.5008
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: a037afdb4b920183efdbac51491f5d4a0854141783a3914d346b2420c6c8acd5
solve_time_s: 0.9190
wall_time_s: 229.2200
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's moment_ode; Path A, so `surrogate_ok: unavailable` is expected and not a gap)
- mean_rel_err:            X 7.65e-04 +/- 2.0 x 1.86e-03 (abs se); A 4.32e-04 +/- 2.0 x 6.82e-04. Tolerance 2%. Passes.
- variance_rel_err:        X 1.63e-02 +/- 2.0 x 1.35e-02 (abs se, ~0.97% relative); A 5.71e-03 +/- 2.0 x 5.06e-04. Tolerance 6%. Passes. The X error is inside its own noise.
- mc_se_rel:               9.71e-03   resolved: true (CI half-width bar 0.03; X ci_width_rel 1.97e-02, A 5.5e-03). The 400000 paths resolve the 6% variance gate.
- functional_rel_error:    1.28e-03 against functional_rel_tol 9.0e-03  (bias 2.99e-06 + sampling 1.281e-03 -> limited by sampling, binding functional probit). The graded error is about 7x inside its gate. The bias is negligible, so the M = 4 bridge substeps are more than enough. The only lever left is paths, and none is needed. The sampling term is the solver's own reported `functional_se`, divided by the value. This kernel pass does not compare the probit against `functional_references` (0.33232491), so I checked it by hand: the solver's 0.332274 is 1.5e-4 relative off the reference, well inside 1.3e-3. This is context, not a scored check.
- observed_order:          component 0 (X): 0.4943 +/- 0.0127 (expected 0.5, one-sided below the declared floor), so the scheme achieves its claimed strong order and the supplied `dW` is consumed. The top-level `observed_order_se` of 0.4694 is the abstaining component's, not X's. Pathwise strong error 5.5e-03 +/- 4.3e-05 (bound 7.76e-03).
- orders_ok:               "unresolved", from component 1 (A) only. A is declared in `exact_sampling_components: 1`, its CRN differences are identically zero (4e-19 against a 5e-13 roundoff floor), so no ratio exists. That is the correct reading for a pure-jump leg with jumps drawn independently of dt. It is a property of the estimator and not a solver defect. The per-component record for X is `strong_ok: true`. The abstention costs this plan nothing, and the rubric's 10 row does not count it against it.
- weak_order:              indeterminate, at the noise floor. The weak differences (X: 4.7e-05 -> 5.3e-06 against se 2.3e-05) cannot be separated from zero.
- dynkin:                  ok. z = 1.09 / 1.50 / 1.30 on X, X*A, A^2 (worst is X*A at 1.50) against the family-wise bar 2.43. Extrapolation order measured at 0.988-0.996, so the residual falls at first order, as the sub-step jump placement predicts. `dynkin_replicated: false`, because |z - bar| = 0.93 is outside the 0.7 margin and one seed settled it, so the plan was not marginal. The check is built from the spec's own generator, so it would not catch a drift transcribed wrongly from `problem.md`. That mis-transcription is excluded by the exact analytic moments, which the same run matches.
- terminal_law:            not declared (the spec sets `terminal_law: null`)
- shape:                   skewness 3.85 +/- 0.13, excess kurtosis 35.7 +/- 3.9 for X (exact 42.9, 1.8 s.e. below, which fits the heavy tail at this sample size). A: skewness 0.936 +/- 0.005, excess kurtosis 0.954 +/- 0.026.
- constraints:             finite, positivity, log_jump_sum_support, shape (all gated): pass, drift 0 and headroom 6.0 decades each. martingale invariant (non-gate): pass, drift 4.7e-04 against bar 8.3e-04. estimator_stability: pass, 2.1e-03 against 0.01. `neg_fraction` 0, no state clipping, and no gate violation.
- reported_moments_agree:  true (worst relative difference 1.2e-12, so `ddof=1` is used correctly)
- accuracy seed study:     16 seeds, median graded variance error 7.80e-03 +/- 1.71e-03 (p10 3.6e-03, p90 1.61e-02, worst 2.25e-02) against the 6% gate. The 2x-path re-measure read 6.19e-03 +/- 1.31e-02, which is unresolved, as expected for a variance at this kurtosis. It is consistent with the graded figure.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments, the estimates are MC-resolved, and `dynkin_ok` is True. The order study abstained and is not counted against the plan. Tier A: quality 0.311, headroom 0.89 decades (fraction 0.71).

The one thin margin is the martingale invariant at 0.24 decades of headroom. It passes, and the drift is within sampling noise for a kurtosis-43 variable at 400000 paths. It reflects the heavy tail and not a defect in how A is accumulated, since X*A and the support constraint are both clean.

### Feedback for solver
- None

</review>
