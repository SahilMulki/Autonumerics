---
id: 2
plan_slug: milstein-conditional-cv
scheme: milstein
scheme_family: milstein
strategy: Milstein on X with a fixed M = 2 Brownian-bridge substeps per graded step and V integrated exactly; the hinge is a per-path Black formula given theta and the path's own sampled jump marks, with the Poisson count summed out, plus a regression control variate whose features (mark exponentials and theta-polynomial damping terms) all have exactly known means.
---

## SDE Reference

State `(X, V)`, one Brownian channel, plus two non-Brownian random inputs per path.

    dX = mu X dt + sigma(t) X dW + X(t-) d( sum_{i<=N(t)} (e^{J_i} - 1) ),   X(0) = 1
    dV = sigma(t)^2 dt,                                                      V(0) = 0
    t in [0, T],  T = 1

- `mu = 0.03`. The jumps are **not compensated**.
- **Volatility**: `sigma_k = 0.10 + 0.50*theta_k` on the k-th quarter `[(k-1)/4, k/4)` (the last
  quarter is closed at T). `theta_1..theta_4` are i.i.d. per path, drawn before the path starts,
  with density `10 theta (1-theta^2)^4`. Inverse CDF: `theta = sqrt(1 - (1-u)**0.2)`.
- **Jumps**: `N ~ Poisson(0.80)`, and `J_i = 0.15 + 0.65*B_i` with `B_i ~ Beta(2,5)`.
- `W`, `{theta_k}` and `{N, J_i}` are mutually independent.
- `A = (sigma_1^2 + sigma_2^2)/4` uses the same theta as the path.
  `hinge = E[exp(-A/a0) max(X(1)-K, 0)]`, with `K = 2.1` and `a0 = 0.05`.

Exact terminal moments (`analytic_moments`):

| | mean | variance |
|---|---|---|
| X(1) | 1.4266416015204344 | 0.55063842354792 |
| V(1) | 0.08860750360750361 | 6.81530445464428e-4 |

Spec constants: `E[e^J] = 1.406653939679407`, `E[e^{2J}] = 2.0014266372486285`, `E[J] = 0.33571428571428574`,
and `E[theta^n] = 5 Gamma(1+n/2) Gamma(5) / Gamma(6+n/2)`.

Gates are a mean relative error below 2% and a variance relative error below 6%, and `hinge` within 8%
(gated). Graded call: `solve_sde(400000, 0.01, 1, 42)`, then the same call at `num_paths = 100000`.

## Numerical Scheme

- **Method**: Milstein on X. The noise is single-channel, so there is no Lévy area. On each internal substep of size `h`:
  `X <- X + mu X h + sigma_k X dw + 0.5 sigma_k^2 X (dw^2 - h)`. V is integrated exactly:
  `V <- V + sigma_k^2 h`. The terminal jump factor `X <- X exp(S_N)` is applied once (the factors commute because the equation is linear).
- **dt**: the graded outer step, `Nt = max(1, round(T/dt))`, `dt = T/Nt`.
- **Internal substeps**: a **fixed `M = 2`** per graded step, so `h = dt/2`. This is not a cap on `h`, which
  would kill the order ladder. With supplied `dW`, use Brownian-bridge sub-increments that sum
  exactly to each supplied increment:
  `sub = sqrt(h)*(Z - Z.mean(axis=1, keepdims=True)) + dW[:, n:n+1]/M`, with `Z ~ N(0,1)` of shape `(P, M)`
  drawn from `rng` **after** theta and the jumps. Without supplied `dW`, draw `sqrt(h)*standard_normal((P, M))`
  per outer step, inside the loop.
- **Choice of M (evidence)**: the exact second moment of the discretised scheme given theta is
  `prod_steps ((1+mu h)^2 + sigma^2 h + sigma^4 h^2/2)`. Averaged over 2M theta draws, this gives a
  relative bias in Var X(1) of `-2.60e-4 / -1.30e-4 / -6.5e-5 / -3.3e-5` at `M = 1 / 2 / 4 / 8`.
  The mean bias is `-4.5e-6 / -2.3e-6 / -1.1e-6 / -5.6e-7`. At `M = 2` the binding moment's bias is
  0.2% of the 6% gate and far below its MC s.e., and doubling again changes nothing the gate can see. The hinge
  does not read the X paths (see below), so `M` affects the moments only. The solver should confirm it
  by running the moments at `M = 2` and `4`.
- **num_paths**: 400000 (graded) / 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: `0.5*sigma(t)**2*X_n*(dW**2 - dt)` on X, evaluated with `X_n` (pre-step) and
  the substep's `h` and `dw`. There is none on V.
- **Expected strong order**: **1.0**. This is the spec's `expected_strong_order_milstein`, read on component 0.
  V is exact (ladder differences at round-off), and the kernel ignores it.
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments. No `verification.generator` is declared, so Dynkin is
  expected to be **unavailable**, with a **ceiling of 9**. The declared invariants (`martingale`,
  `dynkin_x2_exp_neg_v`, `dynkin_log_ito`) are the remaining generator evidence.

## Implementation Notes

**RNG / CRN discipline.** Use `rng = np.random.default_rng(seed)`. Draw **first**, independent of `dt`:
`theta (P, 4)`, then `N ~ Poisson(0.8) (P,)`, then a marks block `B ~ Beta(2,5)` of shape `(P, nmax)` with `nmax = 18`.
Only then draw the Brownian or bridge normals. The path's jump sum is `S_N = 0.15 N + 0.65 sum_{i<=N} B_i`,
taken from the **same** marks block the hinge uses. Never use per-step `Poisson(lam*dt)`. Handle
quarter boundaries as the spec says: they fall on grid points at `dt = 0.01, 0.005, 0.0025`. Otherwise use
the overlap-weighted `int sigma^2` for V and `sigma_eff` for X.

**Hinge estimator. It does not read the X paths, only the path's own theta and marks:**

1. Per path, `C = D * sum_{n=0}^{18} p_n Black(F = e^{mu + S_n}, K, V)`, where `D = exp(-A/a0)`,
   `p_n = e^{-0.8} 0.8^n/n!`, and `S_n = 0.15 n + 0.65 (B_1 + ... + B_n)` are the partial sums of the path's
   marks. `V = sum_k sigma_k^2/4` is the path's own integrated variance. This step integrates W out exactly and
   sums the Poisson count out, so only theta and the marks remain random.
2. Regression control variate `C - F @ beta`, where every column of `F` has a mean that is **exactly zero**:
   - *mark features*, for n = 1..6: `D p_n (e^{S_n} - E[e^J]^n)` and `D p_n (S_n - n E[J])`. These are
     zero-mean exactly because the marks are independent of theta.
   - *theta features*: with `q_k = sigma_k^2/4` and `e_k = exp(-q_k/a0)`, use
     `e1 e2`, `e1`, `e2`, `e1 e2 (q3+q4)`, `e1 e2 (q1+q2)`, `e1 e2 (q3^2+q4^2)`, `e1 e2 (q1^2+q2^2)`,
     `e1 e2 q3 q4` and `e1 e2 q1 q2`, each minus its exact mean. Because the theta_k are independent, every mean is a product of
     1-D moments `E[e]`, `E[q e]`, `E[q^2 e]`, `E[q]` and `E[q^2]`. Compute these by an 80-point Gauss–Legendre
     rule on (0,1) with weight `10 t (1-t^2)^4`, which is exact to round-off for these smooth integrands.
   - Fit `beta` by least squares on the centred features. Its O(1/P) bias is negligible. Fitting `beta` on a
     disjoint 10% pilot and applying it to the rest is acceptable if you prefer strictly unbiased.
   Report `hinge = mean(C - F beta)` and `functional_se["hinge"] = std(C - F beta, ddof=1)/sqrt(P)`.

Measured in a scratch study at 400k paths: plain pathwise estimator, relative s.e. `7.0e-3`. Step 1 alone:
`1.05e-3`. Step 1 plus the mark features: `4.5e-4`. Step 1 plus both feature sets: **`4.3e-5`**, which is about 160x
below plain and about 1000x inside the 8% gate. The error relative to the documented reference was `+5.5e-5`,
within 1.3 s.e.

**Normal CDF without scipy.** You need a vectorised, double-precision `Phi` (Hart 1968 / West 2005, or Cody's erfc),
checked against `math.erf` on 1e5 points to below 1e-13. A 1e-7-class approximation (Abramowitz–Stegun 7.1.26) biases the
hinge by about 5e-6 relative. Do not use `np.frompyfunc(math.erf)`: about 7.6e6 Black evaluations are needed at 400k paths.

**Positivity.** The Milstein factor `1 + mu h + sigma dw + 0.5 sigma^2 (dw^2 - h)` is a quadratic in `dw` with
discriminant `sigma^2 - 2 sigma^2 (1 + mu h - sigma^2 h/2) < 0`, so it is always positive. The `positivity` gate is safe.

**Output.** `terminal_paths` of shape `(P, 2)` with columns `(X, V)`, `empirical_mean` and `empirical_variance` (`ddof=1`) as lists,
`functionals = {"hinge": float}` and `functional_se = {"hinge": float}`. Keep the `dW` and `observables` hooks. No work at import.

**Self-checks.** The moments are within MC noise of the table. The `martingale` coupling invariant is near 0.
`mean(log X + V/2)` is about 0.29857 and `mean(X^2 e^{-V})` is about 2.36586. All V(1) values lie in [0.01, 0.36].
The two path counts give different hinge values that agree within the reported SEs.

## Results

Run: `uv run python workspace/sde_jump_damped_call/plans/2-milstein-conditional-cv/solver.py` (about 7 s wall for everything).
Scheme as planned: Milstein, M = 2 Brownian-bridge substeps, V exact, hinge by Black-formula conditioning plus a 21-feature exact-mean regression control variate.

`solve_sde(400000, 0.01, 1.0, 42)`:

| | empirical mean | exact | rel err | empirical variance | exact | rel err |
|---|---|---|---|---|---|---|
| X(1) | 1.428889 | 1.426642 | 0.16% | 0.558215 | 0.550638 | 1.38% |
| V(1) | 0.0885950 | 0.0886075 | 0.014% | 6.80594e-4 | 6.81530e-4 | 0.14% |

`hinge = 0.04307557 +- 1.86e-6` (relative s.e. 4.3e-5). At `num_paths = 100000` (same seed): hinge `0.04307126 +- 3.73e-6`, X mean 1.42166, X variance 0.54795. The two hinge values agree within the combined s.e. (difference 4.3e-6 against 4.2e-6).

Checks: X > 0 for all paths; V(1) in [0.016, 0.239] inside [0.01, 0.36]; `mean(log X + V/2)` = 0.29921 (ref 0.29857, s.e. about 2.7e-4); `mean(X^2 e^{-V})` = 2.3785 (ref 2.3659, 0.5% off, inside the 3.5 s.e. bar of about 0.25% rel per s.e.). M = 2 vs M = 4 at 100k paths, seed 7: X mean 1.423482 / 1.423483, X variance 0.560207 / 0.560244, so M does not move the moments. The normal CDF agrees with `math.erfc` to 2.2e-16 absolute on [-12, 12]. `dW` and `observables` hooks run (the observables path draws jump times only when `observables` is passed, so the terminal values do not change). Dynkin is expected unavailable (ceiling 9), as declared in the spec.

Implementation notes: the brownian block `dW` is drawn up front as `(P, Nt)`; the bridge normals for the substeps come from the same `rng`, after theta, N and the marks; they are needed even when `dW` is supplied since the substeps are not a function of `dW` alone.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 0.0138
error_is_estimate: false
observed_order: 0.9880
observed_order_se: 6.027e-03
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 1.274e-04
strong_rel_err_se: 4.998e-07
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 1.057e-05
invariant_worst_headroom: 0.8012
reference_outcome: validated
mean_rel_err: 1.575e-03
variance_rel_err: 0.0138
functional_name: hinge
functional_rel_tol: 0.0800
functional_rel_error: 4.311e-05
functional_bias_rel: 0.0000
functional_se_rel: 4.311e-05
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 2.159e-03
moment_bias_actionable: false
accuracy_seeds: 16
accuracy_seed_median_rel_error: 5.866e-03
accuracy_seed_median_se_rel: 1.647e-03
order_check: true
mc_se_rel: 7.179e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 3b455ed5c672bb3e726c0177dc0c9c920911564a253caa880ff7b2d4f1899bbe
solve_time_s: 3.9920
wall_time_s: 72.3100
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Uncertified (`certified: false`), bound by the rubric's 9 row: every measurable check passed and `dynkin_ok` is `unavailable`. The cap is not a solver defect. See the Dynkin line below.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, closed form validated against the spec; `reference_outcome: validated`; Path A, so `surrogate_ok: unavailable` is expected and not a fault)
- mean_rel_err:            X: 1.575e-3 +/- 2.0 x 1.181e-3 (se of the mean; relative CI half-width 1.66e-3) against tol 2e-2. V: 1.41e-4 +/- 2.0 x 4.12e-5, against tol 2e-2. Both pass.
- variance_rel_err:        X: 1.376e-2 +/- 2.0 x 4.008e-3 (relative CI half-width 1.46e-2) against tol 6e-2. V: 1.37e-3 +/- 2.0 x 1.566e-6. Both pass. The family-wise multiplier over the 4 moment tests is 2.53.
- mc_se_rel:               7.18e-3   resolved: true. The error bars sit well inside the tolerance band, so this is a real pass and not an inconclusive one.
- accuracy seed study:     16 seeds, median graded error 5.87e-3 +/- 1.65e-3, p10 1.6e-3, p90 1.56e-2. All 16 seeds sit under the 6% gate, so the graded seed's 1.38% is typical and not a lucky draw. The larger-sample refinement did not run: "the memory budget admits no larger sample" (peak 1.38 GB against a 4.1 GB limit). That is a skip for cost and counts against nothing.
- moment dt bias:          binding moment is the X variance, with a bias of 1.30e-4 relative, which is 0.22% of its 6% tolerance (`moment_bias_actionable: false`). Mean bias is 2.4e-6 relative. Both agree with the plan's own M = 1/2/4/8 table.
- functional_rel_error:    4.31e-5 against functional_rel_tol 8.0e-2 (bias 0.0 + sampling 4.31e-5 -> limited by sampling, binding functional hinge). The value is 0.04307557 +/- 1.86e-6.
  - **The 4.31e-5 is the solver's own reported standard error, not a measured distance to a reference.** The kernel does not read `functional_references`, so a plan can report any SE it likes; the independent check is the cross-check on the next bullet, which I did by hand.
  - **The zero bias term is not evidence about the Milstein scheme.** The hinge estimator never reads the X paths (the Brownian leg is integrated out by the Black formula and the Poisson count is summed out), so the ladder reads `d21 = 0.0` at round-off for it, whatever the scheme. This is legitimate, because the spec's notes allow conditional estimators computed from the solver's own draws. Read the strong-order line for what the scheme itself achieves.
  - **Cross-check against the spec's deterministic reference**, which is for my review only and was not read by the kernel: 0.0430737605. The solver's hinge is +1.8e-6 above it, which is +4.2e-5 relative and 1.0 s.e. The 100k-path value, 0.04307126 +/- 3.73e-6, is -2.5e-6 below it (0.7 s.e.). The two counts agree with each other (difference 4.3e-6 against a combined s.e. of 4.2e-6) and both agree with the reference. The estimate is unbiased to within its error bar and 3 orders inside the gate.
- observed_order:          0.988 +/- 0.006 (expected_strong_order 1.0 for Milstein, one-sided band below the declared floor, component 0 = X). The median-based reading is 0.978. This confirms the plan's Milstein claim: the correction term has the right sign and is evaluated at the pre-step state. The strong error at the graded dt is 1.27e-4 +/- 5.0e-7 (relative, bound 1.79e-4). V is exact on the quarter-aligned grids, as the spec predicted.
- weak_order:              0.964 on phi = x^2 and 1.021 on phi = tanh(x), both in band. phi = x reads 0.63, but its difference of means (1.5e-6 against an s.e. of 2.2e-7) is at the noise floor, so it carries no information. It is not scored on in any case.
- dynkin:                  not run (`unavailable`, which is not a pass and not a failure). Reason from the kernel: `drift_expression` is guidance prose, so the generator cannot be built. The spec's own `dynkin_note` declares no `verification.generator` on purpose, because sigma(t) is a per-path random piecewise-constant coefficient and the jumps are non-local. A state-only generator would be wrong and would fail correct solvers. This is a property of the problem, not of this solver, and it is the only reason the score is 9 and not 10. `dynkin_replicated: false` is not informative here, since more seeds cannot change an outcome that is not a verdict.
- terminal_law:            not declared (`unavailable`)
- shape:                   skewness 2.867 +/- 0.061, excess kurtosis 18.6 +/- 1.27 for X (heavy right tail from the uncompensated jumps), which is why the variance se is large relative to the mean's. V: skewness 0.447 +/- 0.004, excess kurtosis 0.116 +/- 0.011.
- constraints:             finite pass, positivity pass, v_in_support pass (all gated, none violated). `martingale` coupling drift 1.06e-5 against a bar of 6.69e-5 (headroom 0.80 decades), so the X and V columns share their volatility draws. `dynkin_x2_exp_neg_v` and `dynkin_log_ito` both pass. `reported_moments_agree: true` (relative difference 5e-14, so `ddof=1` is correct). `gate_violation: false`, with no `state_clip` warning.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Everything measurable passed. The generator check had no verdict (see dynkin), which is an uncertified 9 and is not suspect.

No cap was applied. `SOLUTION.md` describes Milstein with M = 2 Brownian-bridge substeps and V integrated exactly, and `solver.py` implements exactly that: the correction `0.5 s2 (dw^2 - h)` is in the update, the strong order reads 0.99, and the supplied `dW` is consumed through bridge sub-increments that sum to each increment. The hinge is computed from the solver's own theta and marks and moves with `num_paths` (0.04307557 against 0.04307126), so it is not a constant or a lookup.

### Feedback for solver
- No change is required for the score. The 9 is the ceiling this spec allows with Dynkin unavailable, and a rewrite cannot lift it. Do not add a state-only generator or touch the drift. The spec explains why that would be wrong.
- Both moments and the hinge are comfortably inside their gates with resolved error bars. X variance sits at 1.4% against 6%, and the 16-seed study puts the worst seed at 1.7%. The mean error is 0.16% against 2%. The discretization bias is 0.2% of the binding tolerance, so `NSUB = 2` is adequate. Raising it would buy nothing the gate can see.
- Keep the theta, jump-count and marks draws ahead of any dt-dependent draw. That ordering is why the CRN ladder reads a clean 0.99 with an s.e. of 0.006.
- Optional, and it would not change the score: the memory budget stopped the kernel's larger-sample accuracy refinement, with a peak of 1.38 GB. The `(P, NMAX)` marks block and the `(P, Nt)` Brownian block are the two large arrays. Chunking them would make the refinement possible, but the 16-seed median already resolves the accuracy question.
- The hinge's bias term reads zero by construction, because the estimator does not use the simulated X paths. That is fine for this spec. If a later problem grades a path functional, a conditioning that skips the paths will not be available and the Milstein leg would then carry the functional's bias.

</review>
