---
id: 1
plan_slug: exact-conditional-stratified-cv
scheme: exact-transition
scheme_family: exact-transition
exact_sampling_components: 0, 1
strategy: Exact lognormal step for X and exact compound-Poisson draw for A for the terminal paths; the probit is estimated by integrating the Brownian leg out in closed form given A, enumerating the Poisson count with exact weights over an optimally allocated stratified sample, and applying a per-count polynomial control variate on S_n with exact moments.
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

- **Method**: exact transition. This is not a discretisation. There are three parts.
  - **X, terminal paths.** Per outer step, apply the exact lognormal factor `exp((mu - sigma^2/2) h + sigma dW_n)`. This consumes the supplied `dW` when it is given.
  - **A, and X's jumps.** Draw the compound-Poisson jumps exactly, independently of `dt`. Each jump multiplies X by `e^J` and adds `J` to A.
  - **Graded probit.** Use conditional Monte Carlo on the Brownian leg, Poisson-count enumeration with exact weights, and a per-count polynomial control variate.
- **dt**: the graded `dt` is supplied by the evaluator (0.04, so Nt = 25). Do not choose one. Use `Nt = max(1, round(T/dt))`, `dt = T/Nt`.
- **Internal substeps**: `M = 1`. The lognormal factor is exact at any step, so substepping buys nothing. The X column carries no discretisation error at any `dt`.
- **num_paths**: 400000 (the harness also calls with 100000, same seed)
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: not applicable (exact step)
- **Expected strong order**: none claimed. The exact-transition family carries no order. With CRN, X's level differences collapse to roundoff and A's are identically zero.
- **Expected weak order**: none claimed (no discretisation bias)
- **Reference for scoring**: analytic moments (`analytic_moments`, validated by the exact `moment_ode`) for the means and variances of both columns. The probit is graded against the harness's own deterministic reference. Dynkin uses the declared quadratic-test-function generator.

### Why `exact_sampling_components: 0, 1`

- **Component 1 (A)** is drawn from its own jump stream and never consumes `dW`.
- **Component 0 (X)** has its graded functional integrated out entirely given A (conditional Monte Carlo, sde_manual rule 0b). Its terminal column is the exact lognormal transition, so no component carries any discretisation.
- Declaring both lets the functional's dt-bias term abstain, which is accurate here.

## Implementation Notes

**Randomness and streams.** Seed with `rng = np.random.default_rng(seed)` and split it with `rng.spawn(k)` into independent child streams:

1. Brownian increments, used only when `dW` is None.
2. The jump stream for the terminal paths.
3. The pilot sample for the probit.
4. The main stratified sample for the probit.

The number of draws on streams 2–4 must **not** depend on `Nt`. The kernel calls at dt, dt/2 and dt/4 with shared `dW` and the same seed, and the jump set has to be identical across those levels. When `dW` is supplied, use it exactly, take `Nt = dW.shape[1]`, and draw no Brownian randomness of your own.

**Terminal paths (graded moments, constraints, Dynkin).**

- Per path, draw `N ~ Poisson(lam*T)`. Then draw `N` times i.i.d. `Uniform(0, T)` and `N` sizes `J = 0.15 + 0.65*Beta(2, 5)`, all in single flat vectors (use `np.repeat` / `np.add.at` / `np.bincount` to scatter them).
- Map each jump to the step containing its time and apply it at the end of that step. Because the SDE is linear, X(T) depends on the jumps only through `prod e^{J_i}`, so this placement costs nothing at T.
- A(T) must be the exact sum of **that path's own** log-jumps. The declared invariant `X e^{-A} e^{-mu T}` (mean exactly 1) checks this, as do the gated support constraint (A = 0 or A >= 0.15) and the Dynkin test function `X*A`.
- Positivity is automatic, so no clipping is needed.
- The terminal paths must be natural draws from the true law, not stratified ones. The harness recomputes the mean and variance from `terminal_paths` unweighted.

**Observables hook (Dynkin).** `observables` maps names to `phi(state)`, where `state` has shape `(num_paths, 2)`; the test functions read `X[:, 0]` and `X[:, 1]`. Accumulate the trapezoid integral `0.5*(phi(prev) + phi(next))*h` per step, with the step's jumps applied to `next`. The O(dt) timing error this leaves is what the kernel's ladder extrapolates out. Return the integrals as `path_integrals`. Avoid allocating `(num_paths, Nt)` arrays beyond the supplied `dW`.

**The probit estimator.** These are math facts from the spec.

- `log X(1) - A(1) = m + sigma W_1`, with `m = (mu - sigma^2/2)T = 0.01`, and this Gaussian part is independent of A.
- Hence `E[Phi(b(log X - log K)) | A] = g(A) = Phi((m + A - log K) / s_eff)`, with `s_eff = sqrt(sigma^2 T + 1/b^2) = sqrt(0.29)`.
- Given `N = n`, `A = S_n`, the sum of n i.i.d. J. So `probit = sum_n p_n E[g(S_n)]` with `p_n = e^{-lam T}(lam T)^n/n!`.

Steps:

1. **Count 0.** `S_0 = 0` exactly, so stratum 0 contributes `p_0 g(0)` with zero variance.
2. **Truncate at n_max = 20.** The tail mass `P(N > 20)` is about 1e-17, which is negligible.
3. **Exact moments of S_n.** Compute `E[S_n^k]` for k ≤ D exactly:
   - J's raw moments are `E[J^k] = sum_j C(k,j) 0.15^{k-j} 0.65^j E[B^j]`, with `E[B^j] = prod_{r<j} (2+r)/(7+r)`.
   - Convolve n times with the binomial rule `E[(S+J)^k] = sum_j C(k,j) E[S^j] E[J^{k-j}]`.
4. **Conditioning.** Work in the centred, scaled variable `z = (S_n - n EJ)/(0.1 sqrt(n))` and convert the exact moments to `E[z^k]` by the binomial expansion. Raw monomials in `S_n` are ill-conditioned by degree 5 or so. For D > 7, use Legendre polynomials on `[0.15 n, 0.80 n]` or a QR of the design.
5. **Per-stratum control variate.** For each n ≥ 1, set `Y = g(S_n)` and use the controls `z^k - E[z^k]`, k = 1..D.
   - Fit the coefficients **on the independent pilot sample**, by least squares **with an intercept column**.
   - Then apply the fixed coefficients to the main sample: `est_n = mean(Y - C @ beta)` and `var_n = var(Y - C @ beta, ddof=1) / N_n`.
6. **Allocation.** Allocate the main sample `N_n ∝ p_n * sd_n`, where `sd_n` is the CV residual standard deviation from the pilot. Normalise so that `sum N_n = num_paths`, and floor each `N_n` at `D + 3`.
7. **Report.** `probit = p_0 g(0) + sum_n p_n est_n` and `functional_se["probit"] = sqrt(sum_n p_n^2 var_n)`. Keep the pilot size fixed, e.g. 4000 per stratum.

**Measured during planning** (a standalone numpy prototype, not harness-graded; the reference is the spec's documented 0.33232491421766):

| estimator | rel s.e. at 400k |
|---|---|
| plain MC on exact paths | ~1.3e-3 |
| conditional + stratified, no CV (D = 0) | 3.1e-4 |
| + per-count CV, D = 1 | 3.3e-5 |
| D = 3 | 1.6e-6 |
| D = 5 | 9.2e-8 |
| D = 7 | 9.0e-9 |
| D = 9 | 1.1e-9 |

- **The coefficients must come from the pilot.** Fitting them in-sample was biased at high degree: D = 7 at 100k paths read 6.4 s.e. from the reference. With pilot-fitted coefficients, z rms over 8 seeds × 2 counts was 0.98 / 1.03 / 0.87 at D = 3 / 5 / 7.
- **D = 9 is past what the reference can certify.** Its z rms was 1.72, with |z| up to 5.6. At that level (abs s.e. ~4e-10) the estimator is at the reference's own documented agreement floor (~1e-10) and near float conditioning, so a deviation there cannot be attributed to the estimator.
- **Use D = 7.** Choose the degree from the pilot's own residual variance, never by comparing to a reference.
- **Allocation.** Optimal allocation beat proportional allocation by ~1.4x in s.e. at D = 7. A post-stratified natural sample is an acceptable fallback, but use the optimal allocation.

**The two-count requirement (problem.md, R20/R34).** The harness calls again at num_paths = 100000 and requires the two probit values (and the moments) to **differ** and to agree within the noise the two counts imply.

- The estimator above is a genuine Monte Carlo estimate whose main sample scales with `num_paths`, so it differs between counts by construction.
- It agrees within noise **only if its reported s.e. is honest**. That is why the coefficients must be pilot-fitted rather than in-sample: an O(1/N) coefficient bias that is invisible at one count can separate the two counts by several of their tiny s.e.
- Never return a deterministic quadrature or series value as the probit. It is identical at both counts and fails.

**Phi with numpy only (no scipy).**

- Use `Phi(x) = 0.5*erfc(-x/sqrt(2))` via `np.frompyfunc(math.erfc, 1, 1)(...).astype(float)`, or Cody's vectorised rational erfc. Both are accurate to ~1e-16, which the D = 7 control variate needs, since its s.e. is ~3e-9 absolute.
- Use erfc, not `1 + erf`, to avoid cancellation in the lower tail.

**Output dict.**

- `terminal_paths`: shape `(num_paths, 2)`, columns (X, A)
- `empirical_mean` / `empirical_variance` (ddof=1): lists, one entry per column
- `functionals = {"probit": float}`
- `functional_se = {"probit": float}`
- `path_integrals`, when `observables` is given
- `num_paths`, `dt`, `T`

Keep `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)` importable with no work at module load. Use the Python standard library and numpy only.

## Results

Run of `solver.py` (seed 42, dt = 0.04, T = 1; Nt = 25):

| num_paths | mean (X, A) | variance (X, A) | probit | functional_se |
|---|---|---|---|---|
| 400000 | 1.8979219457, 0.5037889940 | 1.3898168932, 0.1862812612 | 0.332324913592 | 3.31e-09 |
| 100000 | 1.8962590984, 0.5041715137 | 1.3951809386, 0.1858388410 | 0.332324916708 | 5.90e-09 |

Relative errors at 400000 paths against the analytic moments: mean 7.8e-4 (X), 4.3e-4 (A); variance 1.66e-2 (X), 5.7e-3 (A). Gates are 2% mean and 6% variance. The probit sits 1.9e-9 relative from the documented reference 0.33232491421766 (0.57 s.e.; 7.5e-9 at 100000 paths), against a 0.9% gate. The two counts differ and agree well inside their s.e.

Implementation as specified: four spawned streams (Brownian, jumps, pilot, main); jumps drawn once and independent of dt; exact lognormal step per outer step consuming `dW`; per-count control variate with degree chosen from {3, 5, 7} on held-out pilot residual variance, coefficients fitted on the independent pilot with an intercept; allocation N_n proportional to p_n * sd_n. Checks: with a shared `dW` the terminal paths at dt = 0.04 and 0.01 agree to 2e-14 and the probit is identical; the `observables` hook returns `(num_paths,)` integrals and the Dynkin residual for E[X] is -1.8e-3, -1.6e-3, -1.6e-3 at dt = 0.04, 0.02, 0.01 (200000 paths, MC s.e. of order 2e-3). Runtime under 1 s per call.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 0.0166
error_is_estimate: false
observed_order_se: 0.0122
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
design_order: 0.5000
scheme_family: exact-transition
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 2.093e-03
invariant_worst_headroom: 0.2514
reference_outcome: validated
mean_rel_err: 7.790e-04
variance_rel_err: 0.0166
functional_name: probit
functional_rel_tol: 9.000e-03
functional_rel_error: 9.959e-09
functional_se_rel: 9.959e-09
functional_limited_by: sampling
moment_bias_binding: mean
moment_bias_frac_tol: 2.874e-15
moment_bias_actionable: false
accuracy_seeds: 16
accuracy_seed_median_rel_error: 7.855e-03
accuracy_seed_median_se_rel: 1.707e-03
accuracy_refined_num_paths: 800000
accuracy_refined_rel_error: 6.348e-03
accuracy_refined_se_rel: 0.0131
order_check: unresolved
mc_se_rel: 9.713e-03
resolved: true
dynkin_z: 1.5339
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 19c074b3603aa520cfab807c67eb6aee9d613d1da07a440691c347a5e1f89682
solve_time_s: 0.6170
wall_time_s: 117.7300
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's moment ODE; `surrogate_ok` unavailable because Path A needs no surrogate)
- mean_rel_err:            X 7.79e-04 +/- 2 x 1.86e-03 (se; relative se 9.8e-04); A 4.32e-04 +/- 2 x 6.82e-04 (gate 2%)
- variance_rel_err:        X 1.66e-02 +/- 2 x 1.35e-02 (absolute se; 0.99% relative); A 5.71e-03 +/- 2 x 5.06e-04 (gate 6%)
- mc_se_rel:               9.71e-03   resolved: true (X ci_width_rel 0.0197, A 0.0055, against bar 0.03). Not a solver bug if it had failed; it did not.
- functional_rel_error:    9.96e-09 against functional_rel_tol 9.0e-03  (bias abstained + sampling 9.96e-09 -> limited by sampling, binding functional probit). The bias term abstained because the plan declares both state components exactly sampled, so there is no discretization error to measure; an abstention is not a pass, and the ladder's bias evidence is forfeited. The 9.96e-09 is the solver's own reported s.e. and is not an independent check against the spec's reference (`functionals_ok: unavailable`, ladder outcome `unresolved`). For context, the solver's value 0.33232491359 sits 1.9e-9 relative from the formulator's documented reference 0.33232491422, which is consistent with that s.e.
- observed_order:          not measured (`orders_ok: unresolved`), expected 0.5, one-sided band. Abstained: components 0 and 1 are declared exactly sampled, and the ladder's pathwise differences for X are at the roundoff floor (s0 ~ 9e-16, s1 ~ 1e-15 against a floor of 1.9e-12). This is a property of the estimator, not a solver defect, and the abstention costs the plan nothing.
- weak_order:              indeterminate (at the noise floor; X, X^2 and tanh differences are 0.0 at dt, dt/2 and dt/4)
- dynkin:                  ok. z = (1.10, 1.53, 1.32) for (X, X*A, A^2), family-wise bar 2.43, one seed. Not replicated: |z - bar| = 0.894 is outside the 0.7 margin, so the verdict was not seed-sensitive.
- terminal_law:            not declared (spec has `terminal_law: null`)
- shape:                   skewness 3.85 +/- 0.13 (X), 0.936 +/- 0.005 (A); excess kurtosis 35.7 +/- 3.9 (X), 0.954 +/- 0.026 (A). Heavy-tailed X is why 400000 paths is the smallest count that resolves the 6% variance gate.
- constraints:             finite, positivity, log_jump_sum_support and shape all pass (headroom 6.0 decades each, no gate violation, no state clip in the source). martingale invariant X e^{-A} e^{-mu T} drift 4.66e-04 against bar 8.31e-04 (headroom 0.25 decades, pass: A is the log-jump sum of the same path's own jumps). estimator_stability 2.09e-03 against bar 1e-02, pass.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments, the estimates are MC-resolved, Dynkin reached a verdict, and the order study's abstention is not counted against the plan. Tier A, validated closed form; D1 clean.

Other notes:
- `exact_sampling_components: 0, 1` is declared. The terminal-path step does consume `dW`, but the Brownian leg of the graded probit is integrated out and A draws its own stream. Both columns were found at the roundoff floor (X level differences ~1e-15; terminal paths at dt = 0.04 and 0.01 agree to 2e-14), so the declaration is consistent with what the ladder measured. It is not hiding a real defect.
- The 16-seed accuracy study puts the median variance error at 7.9e-03 +/- 1.7e-03 (p10 3.5e-03, p90 1.6e-02, worst seed 2.24e-02) against the 6% gate. The graded-seed 1.66e-02 is in the upper part of that spread but about 3.6x inside the gate. The 2x refinement (800000 paths) read 6.3e-03 +/- 1.3e-02, which is unresolved at that width and is not accuracy evidence either way.
- Cap check: SOLUTION.md describes exact transition plus a conditional, stratified, control-variate probit, and `solver.py` implements that. The documented reference 0.33232491421766 appears only in the `__main__` demo block, not in `solve_sde`. No `agent_cap` applied.

### Feedback for solver
None. The score is 10, certified, and every check that ran came back clean.

Two remarks that are not defects:
- The variance error (1.7% at the graded seed, 0.8% median over 16 seeds) is plain Monte Carlo noise on a kurtosis-36 variable at 400000 paths, and it is the only moment with a visible gap to its gate. It is not a bias (`moment_bias_frac_tol` 2.9e-15), and more paths would be the only fix if the gate ever tightened. The probit estimator is not what limits this plan.
- The probit's tiny s.e. (1e-8 relative) is only as good as its honesty. It is the solver's self-report and no kernel check compares it to a deterministic reference here. The plan's pilot-fitted coefficients, the degree selected on held-out pilot residuals and the near-agreement at both path counts (0.332324913592 and 0.332324916708) are the evidence it is honest.

</review>
