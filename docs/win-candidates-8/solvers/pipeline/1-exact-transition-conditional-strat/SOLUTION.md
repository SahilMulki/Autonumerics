---
id: 1
plan_slug: exact-transition-conditional-strat
scheme: exact-transition
scheme_family: exact-transition
strategy: Log-exact GBM step on X (consuming the supplied dW) with V integrated exactly for the moments; the hinge is a deep conditional estimator, with W integrated out by the Black formula, the Poisson count summed, the jump marks convolved, the (theta_3, theta_4) pair integrated by quadrature, and (theta_1, theta_2) sampled by 2-D jittered stratification in 16 independent replicates.
---

## SDE Reference

State `(X, V)`, one Brownian channel, plus two non-Brownian random inputs per path.

    dX = mu X dt + sigma(t) X dW + X(t-) d( sum_{i<=N(t)} (e^{J_i} - 1) ),   X(0) = 1
    dV = sigma(t)^2 dt,                                                      V(0) = 0
    t in [0, T],  T = 1

- `mu = 0.03`. The jumps are **not compensated**, so the drift is `mu` whether or not a jump occurs.
- **Volatility**: piecewise constant on the quarters `[0,1/4), [1/4,1/2), [1/2,3/4), [3/4,1]`,
  where `sigma_k = 0.10 + 0.50*theta_k` and `theta_1..theta_4` are i.i.d. per path, drawn before
  the path starts, with density `10 theta (1-theta^2)^4` and CDF `1-(1-theta^2)^5`.
  Inverse CDF: `theta = sqrt(1 - (1-u)**0.2)`. Equivalently `theta^2 ~ Beta(1,5)`.
- **Jumps**: `N ~ Poisson(lam)` on [0,1] with `lam = 0.80`, and `J_i = 0.15 + 0.65*B_i`,
  `B_i ~ Beta(2,5)` (density `30 b (1-b)^4`), independent of everything else.
- `W`, `{theta_k}` and `{N, J_i}` are mutually independent.
- Functional: `A = int_0^{1/2} sigma^2 dt = (sigma_1^2 + sigma_2^2)/4`, and
  `hinge = E[ exp(-A/a0) * max(X(1) - K, 0) ]` with `K = 2.1` and `a0 = 0.05`. `A` uses the
  **same** theta draws as X and V.

Exact terminal moments (`problem_spec.json -> analytic_moments`, validated against an exact moment ODE):

| | mean | variance |
|---|---|---|
| X(1) | 1.4266416015204344 | 0.55063842354792 |
| V(1) | 0.08860750360750361 | 6.81530445464428e-4 |

Constants from the spec: `E[e^J] = 1.406653939679407`, `E[e^{2J}] = 2.0014266372486285`,
`E[J] = 0.33571428571428574`.

Gates are a mean relative error below 2% and a variance relative error below 6% on both columns,
and `hinge` within 8% relative (gated). Graded call: `solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)`,
then again at `num_paths=100000`. The two hinge values must differ and agree within their sampling noise.

## Numerical Scheme

- **Method**: exact transition. On each outer step `[t_n, t_n+dt]` inside one quarter,
  `X <- X * exp((mu - sigma_k^2/2) dt + sigma_k dW_n)` and `V <- V + sigma_k^2 dt`. The
  terminal jump factor `X <- X * exp(S)` with `S = sum_{i<=N} J_i` is applied once. Because the
  X equation is linear, the per-step factors commute, so applying it at the end gives exactly the
  terminal law. Jump times are not needed.
- **dt**: the graded outer step, `Nt = max(1, round(T/dt))`, `dt = T/Nt`. There is **no internal
  substep** (`M = 1`): the step is exact at any `h`, so refining it buys nothing.
- **num_paths**: 400000 (graded), and 100000 on the second call
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: not applicable (exact step)
- **Expected strong order**: none. The scheme carries no discretization error, so the CRN ladder
  differences on X are at round-off and the kernel's order study abstains (`unresolved`). That is
  the outcome the spec's `strong_order_note` predicts, and it is not a failure. V is exact on any
  grid that contains the quarter boundaries.
- **Expected weak order**: none (exact). The spec's generic 1.0 applies only to discretised plans.
- **Reference for scoring**: analytic moments (`analytic_moments.has_analytic_solution = true`). The
  spec deliberately declares **no** `verification.generator`, because the coefficient is random and
  the jump generator is non-local. Dynkin is therefore expected to come back **unavailable**, which
  caps the score at **9**. The generator evidence that remains is the three declared invariants
  (`martingale` coupling, `dynkin_x2_exp_neg_v`, `dynkin_log_ito`).

## Implementation Notes

**Frontmatter decision: no `exact_sampling_components`.** X is stepped with the supplied increments
(a log-exact step consumes `dW` exactly), and V is deterministic given theta. The order study
therefore abstains automatically, because the differences are at round-off. Declaring a component
that is stepped with `dW` would only hide a real defect if one appeared. The hinge integrates W out
analytically, but it is a functional, not a state column, and it does not depend on `dt` or `dW`
at all. Its ladder bias is identically zero, so there is nothing for an abstention to excuse.

**RNG / CRN discipline (decisive for the order study).** Use `rng = np.random.default_rng(seed)`.
Draw **first**, and in a `dt`-independent way, all of the following:
1. the theta uniforms, with the stratified layout described below for `(theta_1, theta_2)` and
   i.i.d. draws for `(theta_3, theta_4)`;
2. `N ~ Poisson(0.8)` per path and its marks (a fixed `(P, nmax_marks)` Beta(2,5) block, of which
   the first `N` are used).

Only **after** that, draw `dW` if it was not supplied. When `dW` is supplied, take `Nt = dW.shape[1]`
and `dt = T/Nt`, and consume it as is. **Never** draw jumps per step as `Poisson(lam*dt)`. On the graded
call (`dW is None`), generate `sqrt(dt)*rng.standard_normal(P)` **one step at a time** inside the loop
rather than as a `(P, Nt)` block (320 MB at 400k paths). If a `dt` does not divide 1/4, use the
overlap-weighted `int sigma^2` over the straddling step for V and `sigma_eff = sqrt(int sigma^2 / dt)`
for X on that step. At `dt = 0.01, 0.005, 0.0025` the quarter boundaries fall on grid points.

**The hinge estimator. Each layer is exact given the next one out:**

1. *Integrate W out.* Given theta and the jump sum `S`, `log X(1) ~ N(mu - V/2 + S, V)`, so
   `E[(X-K)^+ | theta, S] = Black(F = e^{mu+S}, K, V) = F Phi(d1) - K Phi(d1 - sqrt V)`, where
   `d1 = (log(F/K) + V/2)/sqrt V`.
2. *Sum the Poisson count out.* `E[. | theta] = sum_{n=0}^{nmax} p_n E[Black(e^{mu+S_n}, K, V)]`, with
   `p_n = e^{-0.8} 0.8^n / n!` and `S_n = 0.15 n + 0.65 (B_1+...+B_n)`. Take `nmax = 18`: `p_n e^{0.8 n}`
   makes the tail below 1e-8 relative.
3. *Convolve the marks.* Tabulate `G(v) = sum_n p_n g_n(v)`, where `g_n(v) = int Black(e^{mu+0.15n+0.65b}, K, v) f_n(b) db`
   and `f_n` is the n-fold self-convolution of the Beta(2,5) density. Compute `f_n` by FFT on a
   uniform grid in `b` (trapezoid mass weights, zero-padded to twice the length to prevent wrap-around).
   Evaluate `G` at about 65 Chebyshev–Lobatto nodes in `v in [0.01, 0.36]` and fit a Chebyshev
   series. The grid error is `O(db^2)`. Measured: `db = 2e-3 / 1e-3 / 5e-4` give a fully integrated
   value with relative error `-1.38e-5 / -3.43e-6 / -8.42e-7`, a clean factor of four. Use **Richardson on `db = 1e-3` and `5e-4`**,
   `(4 I(db/2) - I(db))/3`, which leaves about 1e-8.
4. *Integrate the second-half pair out.* `Q = (sigma_3^2 + sigma_4^2)/4` does not enter the damping.
   Precompute `Gt(a) = E_Q[G(a + Q)]` by a 40–60 point Gauss–Legendre rule in each of
   `theta_3, theta_4` on (0,1), with weight `10 t (1-t^2)^4`. Tabulate `Gt` on `a in [0.005, 0.18]`
   (Chebyshev or a very fine grid), and confirm that doubling the nodes moves it by less than 1e-9 relative.
5. *Sample the first-half pair, stratified.* The per-path value is now a smooth function of two
   uniforms only: `h(u1,u2) = exp(-A/a0) * Gt(A)`, with `A = (sigma_1^2 + sigma_2^2)/4`. Sample
   `(u1,u2)` by **2-D jittered stratification in R = 16 independent replicates**. Set
   `m = floor(sqrt(P/R))`, and in each replicate use `u1 = (i + U)/m` and `u2 = (j + U')/m` over the
   full `m x m` grid. These `R*m^2` theta draws (399,424 at P = 400k, 99,856 at 100k) **are** the
   `theta_1, theta_2` of the first `R*m^2` paths. The leftover paths get i.i.d. `theta_1, theta_2` and
   are not used in the hinge. Report `hinge = mean of the R replicate means` and
   `functional_se["hinge"] = std(replicate means, ddof=1)/sqrt(R)`. **Never** use `std/sqrt(P)` on
   stratified points. It overstates the error by about 60x.

Measured in a scratch study at 400k (scipy used only for checking): plain pathwise estimator, relative s.e. `7.0e-3`.
After layer 1, `5.4e-3`. After layer 2 with marks sampled, `1.05e-3`. After layer 3 with theta
i.i.d., `4.45e-4`. After layer 4, `4.24e-4`, since nearly all of the remaining variance is the damping in `A`.
After layer 5, **`5.6e-6`–`7.7e-6`** over three seeds. That is about 1000x below the plain estimator and
about 150x below layer 2.

**Constant hazard.** The estimate is computed from the solver's own `theta_1, theta_2` draws and
moves with `seed` and `num_paths`. Expect a difference of order 1e-5 relative between the 400k and
100k values. A fully deterministic 2-D quadrature over `(theta_1, theta_2)` can be computed in the
`__main__` block as a **diagnostic only**. It must **never** be returned as `hinge`: the harness fails a value that is
identical at both counts.

**Normal CDF without scipy.** `scipy` is not allowed and numpy has no `erf`. You need a **vectorised,
double-precision** `Phi`, such as Hart's 1968 rational approximation (West 2005 form) or Cody's erfc. Check
it against `math.erf` on 1e5 points to below 1e-13. An Abramowitz–Stegun 7.1.26 (1.5e-7) is **not**
acceptable: it biases the hinge by about 5e-6 relative, which is the size of this plan's whole
sampling error. Do **not** wrap `math.erf` with `np.frompyfunc`: about 2e7 evaluations are needed.

**Cost.** Tabulation needs about 2e7 Black evaluations per `db` level (65 nodes × about 2.7e5 b-points),
which takes a few seconds vectorised. Trim the b-grid to points with mass above 1e-20. The path loop is
100 steps of 400k. The whole solve should take well under a minute.

**Output.** `terminal_paths` of shape `(P, 2)` with columns `(X, V)`, `empirical_mean` and `empirical_variance` (`ddof=1`)
as lists, `functionals = {"hinge": float}` and `functional_se = {"hinge": float}`. Also keep the `dW` and
`observables` hooks (trapezoid path integrals). No work at import.

**Self-checks before reporting.** (a) The moments are within MC noise of the table above. (b) The
`martingale` coupling invariant `mean((log X + V/2)(V - E V))` is near 0, which confirms X and V share theta.
(c) `mean(log X + V/2)` is about 0.29857, and `mean(X^2 e^{-V})` is about 2.36586. (d) All V(1) values
lie in [0.01, 0.36]. (e) The hinge differs between 400k and 100k by an amount consistent with the two reported SEs.

## Results

Run: `uv run python .../solver.py` (tabulation about 1 s once, then under 1 s per solve at 400k paths).

Graded call `solve_sde(400000, 0.01, 1.0, seed=42)`:

| | empirical | exact | rel. diff |
|---|---|---|---|
| mean X(1) | 1.426797 | 1.426642 | 1.1e-4 |
| var X(1) | 0.547684 | 0.550638 | 0.54% |
| mean V(1) | 0.0886070 | 0.0886075 | 5e-6 |
| var V(1) | 6.8224e-4 | 6.8153e-4 | 0.10% |

- `hinge` = 0.0430741107, `functional_se` = 2.89e-7 (6.7e-6 relative; the s.e. is the spread of the 16 stratification replicate means, not std/sqrt(P)).
- Second call, `num_paths=100000`: moments mean X 1.425137, var X 0.539489, mean V 0.0884536, var V 6.7887e-4; `hinge` = 0.0430749486, `functional_se` = 7.86e-7. The two hinge values differ by 8.4e-7 against a combined s.e. of 8.4e-7.
- Deterministic 2-D quadrature of the same conditional integrand (diagnostic only, never returned): 0.0430737614. The 400k and 100k estimates sit 1.2 and 1.5 s.e. from it. It agrees with the spec's two independent reference routes (0.04307376135 and 0.04307376049) to about 1e-9, which checks the tabulation (FFT convolution, Richardson, Chebyshev, Hart normal CDF at 2e-16 against `math.erf`).
- Plain pathwise estimator on the solver's own paths (diagnostic): 0.043205 +- 3.0e-4 at 400k, consistent with the conditional value.
- Self-checks: V(1) in [0.01725, 0.24137], inside [0.01, 0.36]; `mean(log X + V/2)` = 0.298734 (0.298571); `mean(X^2 e^-V)` = 2.36367 (2.36586, 0.09% low); martingale coupling -9.9e-6 (0).
- Hooks: with a supplied `dW`, the `dt` and `dt/2` runs agree to 1.4e-14 on X and 1.7e-15 on V (exact step, CRN consistent); a rerun with the same `dW` is bit-identical. With `observables`, trapezoid path integrals are returned and the terminal paths match the no-observable run to 3e-14. Dynkin check for phi = X, using jumps placed at the end of their step: `E[X(T)]` = 1.42660 against `1 + c E[int X ds]` = 1.42644, `c = mu + lam(E e^J - 1)`.

Re-run after the evaluator's review (score 9, no correctness feedback): the graded numbers are bit-identical to the table above (400k: mean `[1.4267974, 0.0886070]`, variance `[0.547684, 6.8224e-4]`, `hinge` 0.0430741107, `functional_se` 2.889e-7; 100k: `hinge` 0.0430749486, `functional_se` 7.858e-7). One hygiene fix only: with `observables` passed and `dW=None`, the jump times were drawn from the main stream before the per-step Brownian draws and so shifted them (the `__main__` check read a 4.49 terminal mismatch against the no-observable run). They now come from their own stream `default_rng([seed, 1])`; the same check reads 4.4e-15, and no graded output moved. The `dW`-supplied path (what the evaluator uses) never consumed the main stream for Brownian draws, so it is unaffected apart from which jump times the Dynkin observables see. I did not touch the frontmatter `scheme_family`, which is the plan-creator's field; the review's optional relabel to `other` is left to the conductor.

Implementation decisions: no `exact_sampling_components` declared (X consumes the supplied `dW`). Non-Brownian draws (stratified theta1/theta2, theta3/theta4, N, marks, and jump times only when `observables` is given) come first from `default_rng(seed)`, independent of `dt`. The stratified `theta1/theta2` points are shuffled across path positions so that path order carries no stratum structure. On a step that straddles a quarter boundary (for example dt = 0.02) the law-preserving `sigma_eff` is used, which is exact in law but not pathwise; aligned grids (0.01, 0.005, 0.0025) are pathwise exact. The `diagnostics` key in the returned dict is extra and carries the plain estimator.

## Evaluation

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 5.365e-03
error_is_estimate: false
observed_order_se: 5.912e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
design_order: 0.5000
scheme_family: exact-transition
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 9.929e-06
invariant_worst_headroom: 0.8253
reference_outcome: validated
mean_rel_err: 1.092e-04
variance_rel_err: 5.365e-03
functional_name: hinge
functional_rel_tol: 0.0800
functional_rel_error: 6.708e-06
functional_bias_rel: 0.0000
functional_se_rel: 6.708e-06
functional_limited_by: sampling
accuracy_seeds: 16
accuracy_seed_median_rel_error: 6.331e-03
accuracy_seed_median_se_rel: 1.228e-03
accuracy_refined_num_paths: 2400000
accuracy_refined_rel_error: 1.320e-03
accuracy_refined_se_rel: 6.669e-03
order_check: unresolved
mc_se_rel: 7.076e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: ca15c685720fd8cefb932e97ac033b9fd99ba07dfe5467306c38d886fe4e8247
solve_time_s: 2.2760
wall_time_s: 54.5400
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**  (certified: false; bound by the rubric's Dynkin-unavailable row, not by any solver defect)

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's moment ODE; `surrogate_ok` unavailable because it was never needed on Path A)
- mean_rel_err:            1.09e-04 +/- 2 x 1.64e-03 relative (se of mean X 1.17e-03 on 1.4266); mean V is 5e-6 off. Inside the 2% gate.
- variance_rel_err:        5.37e-03 +/- 2 x 7.04e-03 relative (se of var X 3.88e-03 on 0.5506), against the 6% gate. The 16-seed median is 6.33e-03 +/- 1.23e-03 (p10 2.2e-03, p90 1.13e-02), so the graded seed is typical. The 6x refinement (2.4M paths) reads 1.32e-03 +/- 6.67e-03 and is `resolved: false`: the error is already below what that re-measurement can separate from zero. That is not a defect.
- mc_se_rel:               7.08e-03   resolved: true. MC-resolved at 400,000 paths.
- functional_rel_error:    6.7e-06 against functional_rel_tol 8.0e-02  (bias 0.0 + sampling 6.7e-06 -> limited by sampling, binding functional hinge). `functional_bias_rel` is exactly 0: the ladder differences on the hinge are at roundoff (`d21 = 0`, `at_roundoff: true`) because the estimator integrates W out and does not depend on dt or dW. That is a measured zero over three levels, not an abstention. The 6.7e-6 is the solver's own reported s.e. (stratification-replicate spread), since the kernel does not read `functional_references`. Cross-check done by hand against the spec's independent reference 0.0430737605: solver hinge 0.0430741107 differs by 3.5e-7 absolute (8.1e-6 relative), 1.2 reported s.e. (s.e. 2.89e-7), so the self-reported s.e. is credible.
- observed_order:          not measured. `orders_ok: "unresolved"`, `observed_order` is null (expected 0.5, one-sided band). Both pathwise ladder differences are at roundoff (4.74e-16 against a floor of 1.43e-12): the log-exact step integrates this problem exactly on a grid containing the quarter boundaries. This is the estimator abstaining, not a solver failure, and it costs the plan nothing.
- weak_order:              indeterminate, at the noise floor (all three test functions read 0 to roundoff)
- dynkin:                  unavailable. `drift_expression` is prose (SyntaxError on evaluation), so no generator can be built. Replication not applicable (more seeds cannot turn `unavailable` into a verdict).
- terminal_law:            not declared
- shape:                   skewness 2.817 +/- 0.061, excess kurtosis 18.03 +/- 1.31 (X); skewness 0.446 +/- 0.004, excess kurtosis 0.117 +/- 0.012 (V)
- constraints:             finite, positivity, v_in_support all pass (gated). Invariants: martingale coupling drift 9.9e-06 against a bar of 6.6e-05 (0.83 decades of headroom), `dynkin_x2_exp_neg_v` and `dynkin_log_ito` both true. `cross_check_ok` unavailable (none declared). neg_fraction 0.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance and the MC is resolved, but the generator check could not run, so the score is 9 and uncertified rather than 10.

### Reading the kernel's skip vocabulary
- **`dynkin_ok: unavailable` is why this is a 9, and no solver change can alter it.** It is not a Dynkin failure (that would be 3) and not a pass. What it does not establish: exact terminal moments cannot show that the paths came from this SDE, and the one check that could is unbuildable here because the spec's coefficients are a per-path random piecewise-constant sigma(t) plus non-local jumps. The three declared invariants stand in for it and all pass. The martingale coupling is the only terminal check that the X and V columns share one volatility path, and it holds. The spec's own `dynkin_note` predicted this ceiling.
- **`orders_ok: unresolved`** is the roundoff abstention described above, not `unavailable` (the ladder ran cleanly at all three levels).
- **`undeclared_exact_sampling` is present and does not apply to this solver. Do not act on it as written.** The warning fires because the plan declares `scheme_family: exact-transition`, a family whose step draws its own randomness. This solver does not: the X step at `solver.py` lines 242-243 uses the supplied `dW` (`dWn = dW[:, n] ...; lx += MU*dt - 0.5*vs + sqrt(vs/dt)*dWn`). The order study did not read "near zero", it read roundoff on both differences (the warning's own trigger reads the order as non-finite). So the declaration the warning asks for (`exact_sampling_components`) would be false here and would blind the order check to a future edit that stopped consuming `dW`. The real inconsistency is the frontmatter label: the code is a log-exact step that consumes the increments, which is not the self-sampling family. Relabelling `scheme_family` (for example `other`) in `SOLUTION.md` is a labelling change and moves no score, since the plan is bound at 9 by Dynkin either way.

### Defects against the formulator and the spec (not the solver)
- `verification.functional_references.hinge` is declared (0.0430737605, two independent deterministic routes) and the kernel does not read it, so the hinge is graded on the solver's own s.e. rather than against a reference. This plan's s.e. is credible against the reference by hand check above, but a plan with a wrong s.e. would not be caught. A recoverable reference exists and the kernel is not using it. That is a kernel gap, not a spec omission.
- `drift_expression` / `diffusion_expression` are prose, so Dynkin is unavailable and 9 is the ceiling for every plan on this problem. The spec documents this and the argument for it is sound (any state-only generator would omit the uncompensated jump term and fail a correct solver).

### Feedback for solver
- None needed for correctness. X variance error 5.4e-03 against 6e-02, mean 1.1e-04 against 2e-02, hinge relative s.e. 6.7e-06 against 8e-02, all constraints and invariants clean. The X variance sitting 0.54% under the exact value is 0.76 s.e. on a kurtosis-18 variable (moment bias study reads about 2e-16 of tolerance), so it is sampling noise and not bias. `num_paths` is fixed by the spec.
- A 10 is not reachable from `solver.py`; the cap is `dynkin_ok: unavailable`.
- Do not add `exact_sampling_components` in response to the `undeclared_exact_sampling` warning (see above). If a cleaner report is wanted, fix the `scheme_family` label in the frontmatter, which belongs to the plan-creator and not to the solver.
- Keep the hinge computed from the solver's own theta draws so it moves with `seed` and `num_paths` (400k: 0.0430741107, 100k: 0.0430749486, differing by 8.4e-7 against a combined s.e. of 8.4e-7), which is what the two-count harness check requires. Never return the deterministic quadrature diagnostic as `hinge`.
- Current `solver.py` (sha ca15c685...) differs from the earlier scored copy `solver.scored.py` only in giving the observables jump times their own stream `default_rng([seed, 1])`. The graded numbers are unchanged and this pass scores the current file.

</review>
