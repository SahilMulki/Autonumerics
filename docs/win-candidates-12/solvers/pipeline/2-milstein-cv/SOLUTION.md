---
id: 2
plan_slug: milstein-cv
scheme: milstein
scheme_family: milstein
exact_sampling_components: 1
strategy: Scalar Milstein on the single Brownian channel of X with M = 4 Brownian-bridge substeps per graded step, compound-Poisson jumps drawn independently of dt and applied multiplicatively at the end of their step, and the probit estimated from the simulated X(1) with a control variate on exact-mean, scheme-independent quantities (W_T, A, and their low-order products).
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

- **Method**: Milstein on X's single Brownian channel, with no Lévy area (one channel). Each substep of length `h = dt/M` with increment `w` is

  `X <- X * (1 + mu h + sigma w + 0.5 sigma^2 (w^2 - h))`

  This uses the pre-step X. It is the spec's correction `0.5*sigma**2*X_n*(dW**2 - dt)`. A has no diffusion: it is a pure-jump component.
- **dt**: the graded `dt` is supplied by the evaluator (0.04, so Nt = 25). Do not choose one. Use `Nt = max(1, round(T/dt))`, `dt = T/Nt`.
- **Internal substeps**: **fixed `M = 4`** per graded step, so `h = dt/4`. This is a fixed count, not a cap on `h`, so the order ladder stays alive. Each step's substeps are a Brownian bridge that sums exactly to the supplied increment:

  `sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n+1]/M`, with `Z ~ N(0, h)` drawn from a dedicated child stream.
- **num_paths**: 400000 (the harness also calls with 100000, same seed)
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: `0.5*sigma**2*X_n*(dW**2 - dt)` on X only. A has no correction.
- **Expected strong order**: 1.0 (on component 0, X)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`analytic_moments`, validated by the exact `moment_ode`) for both columns. The probit is graded against the harness's own deterministic reference. Dynkin uses the declared quadratic-test-function generator.

### Why `exact_sampling_components: 1`

- **A is not stepped with the supplied increments.** It is the exact compound-Poisson sum of jumps drawn from their own stream, independently of `dt`, so its CRN level differences are identically zero.
- **X is stepped with the supplied `dW`.** It is **not** declared, so its strong order is measured and held to the Milstein floor of 1.0.

## Implementation Notes

**Randomness and streams.** Seed with `rng = np.random.default_rng(seed)` and split it with `rng.spawn(k)` into independent child streams:

1. Brownian increments, used only when `dW` is None.
2. The jump stream.
3. The Brownian-bridge substep noise.

The jump stream's number of draws must **not** depend on `Nt`. The kernel calls at dt, dt/2 and dt/4 with shared `dW` and the same seed, and the jump set has to be identical across levels. Drawing jumps per step (Bernoulli/Poisson per step) changes the jump set with `dt` and fails the order study.

When `dW` is supplied, use it exactly, take `Nt = dW.shape[1]`, and draw no Brownian increments of your own. The bridge noise is allowed, because the bridge preserves each supplied increment exactly.

**Jumps.**

- Per path, draw `N ~ Poisson(lam*T)`. Then draw `N` times i.i.d. `Uniform(0, T)` and `N` sizes `J = 0.15 + 0.65*Beta(2, 5)`, as flat vectors scattered with `np.repeat` / `np.add.at`.
- Precompute, per outer step, the per-path summed log-jump in that step, either as a `(num_paths, Nt)` float32/float64 array or by sorting the jump records by step index.
- At the end of each step, set `X *= exp(sum of that step's J)` and `A += sum of that step's J`.
- The Milstein map is linear in X, so the jump placement costs no strong order at T.
- A(T) must be the exact sum of **that path's own** log-jumps. This is checked by:
  - the gated support constraint (A = 0 or A >= 0.15);
  - the `X e^{-A} e^{-mu T}` invariant, which has mean exactly 1;
  - the Dynkin test function `X*A`.

**Positivity.** At `h = 0.01` the Milstein factor `1 + mu h + sigma w + 0.5 sigma^2 (w^2 - h)` is a quadratic in `w` with positive minimum (`1 + mu h - 0.5 sigma^2 h - 0.5 > 0`), so X > 0 always. Do not clip.

**Observables hook (Dynkin).** `observables` maps names to `phi(state)`, where `state` has shape `(num_paths, 2)`. Accumulate the trapezoid integral per substep, with jumps applied at the step end. Return the integrals as `path_integrals`.

**Probit, and its control variate.**

- **Raw payoff.** `Y = Phi(2 (log X(1) - log K))` from the **simulated** X(1). Plain MC s.e. is ~4.3e-4 absolute (1.3e-3 relative) at 400k.
- **Controls.** Use quantities whose means are exact **whatever the scheme does**, so the control variate introduces no discretisation bias of its own:
  - `W_T = dW.sum(axis=1)`, mean 0
  - `A - lam*EJ`
  - `A^2 - (lam*EJ2 + (lam*EJ)^2)`
  - `W_T * A`, mean 0, since W and A are independent
  - `W_T^2 - T`
- **Optional extension.** You may extend to cubic terms (`A^3`, `W_T A^2`, `W_T^2 A`, `W_T^3`) using the exact compound-Poisson moments (cumulants `lam T E[J^k]`) and Gaussian moments.
- **Do not use `X(1)` itself as a control.** Its exact mean is known but the scheme's X(1) carries an O(h) weak bias, which the control would inject into the estimate.
- **Fit.** Least squares **with an intercept column**. In-sample coefficients are acceptable here: the O(p/N) coefficient bias is far below this estimator's s.e. Report `functional_se["probit"] = std(residual, ddof=p+1)/sqrt(N)`.
- **Scope.** The control variate applies to the probit only. `terminal_paths`, `empirical_mean` and `empirical_variance` stay the plain, unweighted simulated values.

**Choosing M (measured during planning, standalone numpy prototype, 400k paths, Nt = 25, jumps shared, CRN against the exact lognormal step on the same `dW`):**

| M | probit bias vs exact | mean X bias | var X bias | L2 strong error |
|---|---|---|---|---|
| 1 | -8.5e-6 rel | -1.8e-5 | -3.8e-4 | 6.26e-4 |
| 2 | -4.3e-6 rel | -8.9e-6 | -1.9e-4 | 3.14e-4 |
| 4 | -2.1e-6 rel | -4.5e-6 | -9.7e-5 | 1.58e-4 |

- **The strong error halves per doubling**, which is order 1.0, as declared.
- **The control variate.** The degree-2 control variate above gave a variance-reduction factor of 26, for a probit s.e. of ~8.3e-5 absolute (2.5e-4 relative) at 400k.
- **Why M = 4.** At M = 4 the probit bias is ~1/100 of that s.e. The moment biases are under 1e-4 against 2% and 6% gates. Going to M = 8 would not move any graded quantity.
- **Raising M.** The solver may raise M if the evaluator reports a bias-limited functional. Keep M a fixed count.

**The two-count requirement (problem.md, R20/R34).** The harness calls again at num_paths = 100000. The probit and moments must differ between the two counts, which any Monte Carlo estimate does, and must agree within their implied noise. Report an honest `functional_se`. Never return a deterministic value.

**Phi with numpy only (no scipy).** Use `Phi(x) = 0.5*erfc(-x/sqrt(2))` via `np.frompyfunc(math.erfc, 1, 1)(...).astype(float)` (about 0.3 s at 400k), or Cody's vectorised rational erfc.

**Cost.** 400k paths × 100 substeps at the graded `dt`, and 400 at the kernel's dt/4 level. Stream the substeps step by step and never store `(num_paths, Nt*M)` arrays.

**Output dict.**

- `terminal_paths`: shape `(num_paths, 2)`, columns (X, A)
- `empirical_mean` / `empirical_variance` (ddof=1): lists, one entry per column
- `functionals = {"probit": float}`
- `functional_se = {"probit": float}`
- `path_integrals`, when `observables` is given
- `num_paths`, `dt`, `T`

Keep `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)` importable with no work at module load. Use the Python standard library and numpy only.

## Results

Run: `solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)`, about 1 s.

| quantity | empirical | exact | rel err |
|---|---|---|---|
| mean X(1) | 1.8979137 | 1.8964447 | 7.7e-4 (gate 2%) |
| var X(1) | 1.3896852 | 1.3671406 | 1.65e-2 (gate 6%) |
| mean A(1) | 0.5037890 | 0.5035714 | 4.3e-4 |
| var A(1) | 0.1862813 | 0.1852232 | 5.7e-3 |

Empirical mean `[1.8979137316, 0.5037889940]`, empirical variance `[1.3896852323, 0.1862812612]` (ddof=1).

Probit (control variate): `0.33235956`, `functional_se = 3.41e-05`. Plain MC from the same paths: `0.33227028 +- 4.26e-04`. Formulator reference 0.33232491, so the CV error is 3.5e-5 absolute (1.0e-4 relative against the 0.9% gate), about 1 s.e.

Second contract call at `num_paths=100000`: probit `0.33242627 +- 7.41e-05`, mean `[1.89625, 0.50417]`, variance `[1.39504, 0.18584]`. The two counts differ and agree within noise.

Deviation from the plan: the control variate uses the optional cubic extension, i.e. all `W^i A^j` with `1 <= i+j <= 3` (9 controls, with an intercept), centred at their exact means (A's raw moments come from the cumulants `lam T E[J^k]`). It is the same estimator class as the planned degree-2 set, and a strict superset of it. `functional_se` uses `ddof` = number of fitted parameters. `X(1)` is never used as a control.

Checks run (not part of the grading):
- 12 seeds at 400k paths: z-scores of the CV probit against the reference have rms 0.99, so the reported s.e. is honest.
- CRN ladder (dt = 0.04, 0.02, 0.01 from one Brownian path, 20k paths): X strong-error ratio gives order 1.06. A differs across levels only at float round-off (4e-16).
- `X e^{-A} e^{-mu T}` mean 0.99953; A support constraint holds; min X = 0.44 (positive without clipping).
- `dW` hook and `observables` hook both run (`dt` is taken from `dW.shape[1]`, `path_integrals` has shape `(num_paths,)`).

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 0.0165
error_is_estimate: false
observed_order: 0.9854
observed_order_se: 0.4694
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 6.976e-05
strong_rel_err_se: 5.917e-07
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 2.093e-03
invariant_worst_headroom: 0.2473
reference_outcome: validated
mean_rel_err: 7.746e-04
variance_rel_err: 0.0165
functional_name: probit
functional_rel_tol: 9.000e-03
functional_rel_error: 1.032e-04
functional_bias_rel: 5.928e-07
functional_se_rel: 1.026e-04
functional_limited_by: sampling
accuracy_seeds: 16
accuracy_seed_median_rel_error: 7.854e-03
accuracy_seed_median_se_rel: 1.709e-03
accuracy_refined_num_paths: 800000
accuracy_refined_rel_error: 6.252e-03
accuracy_refined_se_rel: 0.0131
order_check: unresolved
mc_se_rel: 9.713e-03
resolved: true
dynkin_z: 1.5002
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 2e63408a1d7187caa92fc0a99d6ba4644928fdc7efd35cd411e52422d76e0061
solve_time_s: 1.0500
wall_time_s: 231.7800
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's own generator; Tier A, certified: true; surrogate_ok is unavailable because the closed form made a surrogate unnecessary)
- mean_rel_err:            7.75e-04 (component X; the kernel's mean 1.8979 +/- 2.0 x 1.86e-03 against exact 1.8964), tolerance 2.0e-02
- variance_rel_err:        1.65e-02 +/- 2.0 x 9.71e-03 (se_variance 1.35e-02 on 1.390 against exact 1.367), tolerance 6.0e-02. Component A: mean 0.50379 +/- 6.8e-04 vs 0.50357; variance 0.18628 +/- 5.1e-04 vs 0.18522
- mc_se_rel:               9.71e-03   resolved: true (400000 paths; X(1) excess kurtosis is 35.7 +/- 3.9, so the variance is the hard moment)
- functional_rel_error:    1.03e-04 against functional_rel_tol 9.0e-03  (bias 5.9e-07 + sampling 1.03e-04 -> limited by sampling, binding functional probit). Two orders inside the gate. The control variate is what buys it: the plain estimator's se is ~1.3e-03 relative against a reported 1.0e-04
- accuracy seed study:     16 seeds, median graded variance error 7.85e-03 +/- 1.71e-03 (p10 3.6e-03, p90 1.61e-02); re-measured at 800000 paths: 6.25e-03 +/- 1.31e-02. The single-seed 1.65e-02 is within the noise of a quantity whose own se is 9.7e-03
- observed_order:          0.985 +/- 0.469 (expected 1.0, one-sided below the declared floor). order_check is "unresolved": the estimator abstained. Component 1 (A) is declared exactly sampled, so its CRN differences are zero, and the interval on the remaining reading (+/- 0.47, so 2 x se = 0.94) is wider than the band it would be judged against. Component 0 (X) is not declared and its strong error reads 6.98e-05 +/- 5.9e-07 (bound 9.03e-05 at order 0.944), a Milstein-consistent reading. This is a property of the estimator, not of the solver, and it costs the plan nothing
- weak_order:              indeterminate, at the noise floor. The probit ladder reads 0.26 with d21 = 2.0e-07 and d10 = 2.4e-07 (flagged order_rejected). Both differences sit three orders below the sampling term, so the bias is negligible rather than mis-measured
- dynkin:                  ok, z = 1.50 against bar 2.43, single seed (dynkin_replicated: false: this plan was not marginal, |z - bar| = 0.93 is outside the 0.7 margin, so one seed settled it). What it does not establish: the generator is built from the spec's own drift and diffusion, so a drift mis-transcribed from problem.md would fool it
- terminal_law:            not declared (unavailable)
- shape:                   X(1) skewness 3.849 +/- 0.128, excess kurtosis 35.74 +/- 3.89; A(1) skewness 0.936 +/- 0.005, excess kurtosis 0.954 +/- 0.026
- constraints:             constraints_ok true. positivity, finite, log_jump_sum_support and shape drift 0.0 against bars 1e-10 / 1e-8; no gate violated, no state_clip warning
- invariants:              martingale drift 4.70e-04 against bar 8.30e-04 (tightest headroom, 0.247 decades); estimator_stability 2.09e-03 against 1.0e-02 (0.68). Both pass. The martingale margin is a single-seed sampling quantity, not a structural defect
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments, the estimates are MC-resolved, Dynkin passed, and the abstained order study is not counted against the plan. Quality 0.607, headroom 0.88 decades (fraction 0.71)
- cost:                    solve_time_s 1.05 (cpu), peak 1024 MB, wall 231.8 s for the whole evaluation. Diagnostic only, it does not enter the selection

### Notes on what the kernel could and could not settle
- `orders_ok: "unresolved"` is the estimator declining, not a defect. No different scheme is being requested.
- `exact_sampling_components: 1` is the right declaration: A is the compound-Poisson sum drawn from its own jump stream and cannot consume `dW`, while X is stepped with the supplied `dW` and is correctly left undeclared. The declaration hides nothing. Because X is discretised, the kernel measured the graded functional's bias (5.9e-07) rather than abstaining on it.
- No agent cap applied. `solver.py` implements what SOLUTION.md describes: Milstein on the pre-step X with M = 4 Brownian-bridge substeps summing exactly to the supplied increment, dt-independent jumps, and a probit control variate built only from exact-mean, scheme-independent terms (W_T, A and their products, with an intercept), which injects no bias.

### Feedback for solver
- None required for the score. Two notes, neither a defect:
  - The 1.65e-02 variance error is a single-seed fluctuation (se 9.7e-03, kurtosis 36); the 16-seed median is 7.9e-03. If more margin on the 6% gate were ever wanted, the lever is paths or variance reduction on the variance estimate, not `dt`.
  - The control-variate fit is in-sample, which is sound at 19 coefficients and 400000 paths; the 16-seed study agrees.

</review>
