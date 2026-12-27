---
id: 3
plan_slug: euler-maruyama-pathwise-cv
scheme: euler-maruyama
scheme_family: euler-maruyama
strategy: Euler–Maruyama on X with a fixed M = 4 Brownian-bridge substeps per graded step and V integrated exactly; the hinge is the pathwise payoff read off the discretised paths themselves, with a two-feature control variate (exp(-A/a0) X and exp(-A/a0) X^2, means known in closed form). This makes it the discretised cross-check whose hinge depends on the simulated X.
---

## SDE Reference

State `(X, V)`, one Brownian channel, plus two non-Brownian random inputs per path.

    dX = mu X dt + sigma(t) X dW + X(t-) d( sum_{i<=N(t)} (e^{J_i} - 1) ),   X(0) = 1
    dV = sigma(t)^2 dt,                                                      V(0) = 0
    t in [0, T],  T = 1

- `mu = 0.03`. The jumps are **not compensated**.
- **Volatility**: `sigma_k = 0.10 + 0.50*theta_k` on the k-th quarter. `theta_1..theta_4` are i.i.d. per
  path, drawn before the path starts, with density `10 theta (1-theta^2)^4` and inverse CDF
  `theta = sqrt(1 - (1-u)**0.2)`.
- **Jumps**: `N ~ Poisson(0.80)`, and `J_i = 0.15 + 0.65*B_i` with `B_i ~ Beta(2,5)`.
- `W`, `{theta_k}` and `{N, J_i}` are mutually independent.
- `A = (sigma_1^2 + sigma_2^2)/4` uses the same theta draws. `hinge = E[exp(-A/a0) max(X(1)-K, 0)]`, with
  `K = 2.1` and `a0 = 0.05`.

Exact terminal moments (`analytic_moments`):

| | mean | variance |
|---|---|---|
| X(1) | 1.4266416015204344 | 0.55063842354792 |
| V(1) | 0.08860750360750361 | 6.81530445464428e-4 |

Spec constants: `E[e^J] = 1.406653939679407` and `E[e^{2J}] = 2.0014266372486285`.

Gates are a mean relative error below 2% and a variance relative error below 6%, and `hinge` within 8%
(gated). Graded call: `solve_sde(400000, 0.01, 1, 42)`, then the same call at `num_paths = 100000`.

## Numerical Scheme

- **Method**: Euler–Maruyama on X, with update `X <- X + mu X h + sigma_k X dw` on each internal substep. V is
  integrated exactly: `V <- V + sigma_k^2 h`. The terminal jump factor `X <- X exp(S_N)` is applied once.
  The equation is linear, so the per-step factors commute and the placement of jumps in time does not
  change the terminal law.
- **dt**: the graded outer step, `Nt = max(1, round(T/dt))`, `dt = T/Nt`.
- **Internal substeps**: a **fixed `M = 4`** per graded step, so `h = dt/4`. This is not a cap on `h`. With
  supplied `dW`, use Brownian-bridge sub-increments that sum exactly to each supplied increment:
  `sub = sqrt(h)*(Z - Z.mean(axis=1, keepdims=True)) + dW[:, n:n+1]/M`, with `Z ~ N(0,1)` of shape `(P, M)`
  drawn from `rng` **after** theta and the jumps. Without supplied `dW`, draw `sqrt(h)*standard_normal((P, M))`
  per outer step, inside the loop.
- **Choice of M (evidence)**: the exact second moment of EM given theta is
  `prod_steps ((1+mu h)^2 + sigma^2 h)`. Averaged over 2M theta draws, this gives a relative bias in Var X(1) of
  `-5.1e-4 / -2.6e-4 / -1.3e-4 / -6.4e-5` at `M = 1 / 2 / 4 / 8`. The mean bias is `-4.5e-6 / -2.3e-6 / -1.1e-6 / -5.6e-7`.
  At `M = 4` the binding moment's bias is 0.2% of the 6% gate. The hinge here **is** read off the paths, so
  `M = 4` also keeps its weak bias far below its sampling error (relative s.e. of about 2.7e-3). The solver
  should confirm this by running the moments and the hinge at `M = 4` and `8`.
- **num_paths**: 400000 (graded) / 100000
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: none (EM)
- **Expected strong order**: **0.5**. This is the spec's `expected_strong_order`, read on component 0. V is exact.
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments. No `verification.generator` is declared, so Dynkin is
  expected to be **unavailable**, with a **ceiling of 9**. The declared invariants are the remaining generator evidence.

## Implementation Notes

**RNG / CRN discipline.** Use `rng = np.random.default_rng(seed)`. Draw **first**, independent of `dt`:
`theta (P, 4)`, then `N ~ Poisson(0.8)`, then a marks block `B ~ Beta(2,5)` of shape `(P, nmax)` with `nmax = 18`,
from which `S_N = 0.15 N + 0.65 sum_{i<=N} B_i`. Only then draw the Brownian or bridge normals. Never use
per-step `Poisson(lam*dt)`, which changes the jumps with `dt` and drives the CRN order to about 0. Quarter
boundaries fall on grid points at `dt = 0.01, 0.005, 0.0025`. Otherwise use the overlap-weighted `int sigma^2`
for V and `sigma_eff` for X.

**Hinge estimator (pathwise, from this plan's own X(1)):**

- `y = D * max(X(1) - K, 0)`, with `D = exp(-A/a0)` and `A = (sigma_1^2 + sigma_2^2)/4`.
- Control variates with exact means, using `q = sigma^2/4` and theta-moments from an 80-point Gauss–Legendre rule on (0,1)
  with weight `10 t (1-t^2)^4`:
  - `F1 = D X(1)`, with `E[F1] = e^{mu} (E[e^{-q/a0}])^2 exp(0.8 (E[e^J] - 1))`. The Brownian exponential has unit
    mean given theta.
  - `F2 = D X(1)^2`, with `E[F2] = e^{2 mu} (E[e^{q(1 - 1/a0)}])^2 (E[e^{q}])^2 exp(0.8 (E[e^{2J}] - 1))`. Given theta
    and S, `E[X^2] = e^{2mu + V + 2S}`.
  - Estimator: `y - (F - E[F]) @ beta`, with `beta` fitted by least squares on the centred features. Report
    `functional_se["hinge"] = std(residual, ddof=1)/sqrt(P)`.
- Measured in a scratch study at 400k paths with exact paths: plain relative s.e. `7.0e-3`, with `F1` only `4.85e-3`, and with
  `F1` and `F2` **`2.67e-3`**. Adding an antithetic `-dW` copy reaches `1.89e-3` at twice the path work. That is optional;
  if used, `terminal_paths` must still be the `+dW` run.
- The controls' exact means are those of the **exact** process. EM's weak bias in `F2` at `M = 4` is about 1e-4 relative,
  which injects a bias of `beta*(E_EM[F] - E[F])`, far below the s.e. That cost is accepted so the hinge stays a
  genuinely discretised, path-read estimate. This plan's value is that its hinge **depends on the simulated X**.
  Agreement with a conditional or exact estimator is therefore a cross-family check, not a self-check.

This plan is expected to rank **last** on the hinge's accuracy (about 2.7e-3 relative s.e., against 8% gated), because
it leaves the Brownian, jump and volatility variance all in place. It is the pool's discretised control.

**Positivity.** The EM factor `1 + mu h + sigma dw` is negative only for `dw < -(1+mu h)/sigma`. At `h = 0.0025` and
`sigma <= 0.6`, that is over 30 standard deviations, so the `positivity` gate is safe. Do not clip.

**Output.** `terminal_paths` of shape `(P, 2)` with columns `(X, V)`, `empirical_mean` and `empirical_variance` (`ddof=1`) as lists,
`functionals = {"hinge": float}` and `functional_se = {"hinge": float}`. Keep the `dW` and `observables` hooks. No work at import.

**Self-checks.** The moments are within MC noise of the table. The `martingale` coupling invariant is near 0.
`mean(log X + V/2)` is about 0.29857 and `mean(X^2 e^{-V})` is about 2.36586. All V(1) values lie in [0.01, 0.36].
The two path counts give different hinge values that agree within the reported SEs.

## Results

Run: `uv run python .../solver.py`, seed 42, dt = 0.01 (Nt = 100), M = 4 bridge substeps per step.

| num_paths | | X(1) | V(1) |
|---|---|---|---|
| 400000 | empirical mean | 1.428217 (exact 1.426642, rel err 1.10e-3) | 0.0885950 (exact 0.0886075, rel err 1.4e-4) |
| 400000 | empirical variance | 0.552629 (exact 0.550638, rel err 3.6e-3) | 6.80594e-4 (exact 6.81530e-4, rel err 1.4e-3) |
| 100000 | empirical mean | 1.424273 (rel err 1.7e-3) | 0.0885693 (rel err 4.3e-4) |
| 100000 | empirical variance | 0.558420 (rel err 1.4e-2) | 6.79256e-4 (rel err 3.3e-3) |

- **hinge** (pathwise, two-feature CV): 0.0431942 at 400k paths, `functional_se` 1.065e-4 (relative 2.5e-3);
  0.0430273 at 100k paths, `functional_se` 2.664e-4 (relative 6.2e-3). The two agree within their s.e.
  (difference 1.7e-4 against a combined s.e. of 2.9e-4). Both sit within 0.3% of the spec's deterministic reference
  0.04307376 (which the solver does not read).
- Constraints at 400k: min X = 0.214 (positive), V(1) in [0.0161, 0.2386] (inside [0.01, 0.36]), all finite.
- Invariants at 400k: martingale coupling 3.8e-5 (bar about 6.7e-5); mean(log X + V/2) = 0.29934 (target 0.29857);
  mean(X^2 e^-V) = 2.37168 (target 2.36586, +0.25%, inside the 3.5 s.e. predicate).
- M = 4 vs 8 at 400k: hinge 0.0431942 vs 0.0432473 (s.e. about 1e-4), so the substep count moves the hinge by
  about half a s.e. The Var X difference between the two (0.5526 vs 0.5471) is Monte Carlo noise, since the
  bridge normals differ between the two runs.
- Hooks: explicit `dW` (including a coarser Nt = 50 array, which gives dt = 0.02) and a one-entry `observables`
  dict both run. With `observables` set, jump times are drawn after the marks and applied on the outer grid, so
  the path integral sees the jumps in time. Without `observables` the jump factor is applied once at the end, and
  the default random stream is unchanged.
- Implementation: `n_sub=4` is an extra keyword argument with a default and does not change the required signature.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 3.615e-03
error_is_estimate: false
observed_order: 0.5009
observed_order_se: 5.677e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 7.510e-03
strong_rel_err_se: 2.654e-05
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 3.822e-05
invariant_worst_headroom: 0.2421
reference_outcome: validated
mean_rel_err: 1.104e-03
variance_rel_err: 3.615e-03
functional_name: hinge
functional_rel_tol: 0.0800
functional_rel_error: 2.705e-03
functional_bias_rel: 2.398e-04
functional_se_rel: 2.465e-03
functional_limited_by: sampling
accuracy_seeds: 16
accuracy_seed_median_rel_error: 6.148e-03
accuracy_seed_median_se_rel: 8.885e-04
accuracy_refined_num_paths: 2400000
accuracy_refined_rel_error: 1.029e-03
accuracy_refined_se_rel: 6.263e-03
order_check: true
mc_se_rel: 7.128e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 36243442fa6285a704b9ac0a78b3288e9cf4d4db53fc8fef13b264ecd95159e0
solve_time_s: 2.0080
wall_time_s: 56.8100
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**  (certified: false)

Path A (`analytic_moments`), graded at `solve_sde(400000, 0.01, 1, 42)`. Every measured check passed. The 9 is bound by the rubric's "Dynkin never reached a verdict" row. It is not an accuracy shortfall and the solver cannot lift it (see the feedback section). This pass re-ran the kernel on an unchanged `solver.py` (same sha256 as the previous pass) and every number below reproduced; only the `accuracy_refine` re-measurement differs, because its path-count factor is chosen from a wall-clock budget (5x then, 6x now).

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, `reference_outcome: validated`; `surrogate_ok: unavailable` is expected on Path A because the exact moments were the reference and the moment ODE was not needed)
- mean_rel_err:            X: 1.10e-3 +/- 2.0 x 8.24e-4 (rel s.e.), against tol 2%. V: 1.41e-4 +/- 2.0 x 4.66e-4, against tol 2%. Both pass; the family-wise multiplier over the 4 tests was 2.53.
- variance_rel_err:        X: 3.61e-3 +/- 2.0 x 7.15e-3 (rel s.e.), against tol 6%. V: 1.37e-3 +/- 2.0 x 2.30e-3, against tol 6%. Both pass.
- mc_se_rel:               7.13e-3   resolved: true. The variance CI half-width, relative, is 1.43e-2 on X and 4.6e-3 on V, both under the 3.0e-2 bar (0.5 x the 6% tolerance). This is not an MC-inconclusive run.
- functional_rel_error:    2.71e-3 against functional_rel_tol 8.0e-2 (bias 2.40e-4 + sampling 2.47e-3 -> limited by **sampling**, binding functional `hinge`). The gate is cleared about 30x over. `hinge` = 0.0431942 with a reported s.e. of 1.065e-4. The functional ladder's order was 0.40 against a floor of 0.25 (`functionals_ok: clean`). Cross-check, not read by the kernel: the spec's `functional_references.hinge` is 0.0430737605, so the estimate is +0.28%, or 1.1 reported s.e., from it. The 16-seed study read a median graded variance error of 6.15e-3 +/- 8.9e-4 (p10-p90 3.1e-3 to 9.9e-3), a fraction of the 6% gate.
- accuracy_refine:         the 6x re-measurement (2,400,000 paths) read 1.03e-3 +/- 6.26e-3 and was itself unresolved (`resolved: false`; the kernel wanted 15.6x). It cannot separate the plan from zero error and carries no negative signal.
- observed_order:          0.5009 +/- 0.0057 (median 0.4954), expected 0.5, order_band one-sided below the declared floor. Component 0 (X) is the measured component. The plan consumes the supplied `dW` (bridge sub-increments sum back to each supplied increment), so the order study reads a real number. Component 1 (V) abstained, `orders_ok: unresolved` at component level: both pathwise differences sit at roundoff because V is integrated exactly. That is a property of the problem and not of this solver, and the abstention costs nothing.
- strong_rel_err:          7.51e-3 +/- 2.7e-5 at dt0 (`graded_error_bound` 1.03e-2). The spec declares no `strong_rel_err_max`, so this is not gated.
- weak_order:              indeterminate, at the noise floor. All three test functions were filtered, and the bias there is tiny.
- moment_bias:             variance bias 2.1e-4 relative (0.36% of the 6% tol) and mean bias 3.9e-5 (0.20% of tol). Neither is real (shift 0.77 and 1.52 s.e.), and `moment_bias_actionable` is false. M = 4 substeps leaves no actionable `dt` bias.
- dynkin:                  **unavailable**, 1 seed, `dynkin_replicated: false`. Reason: "drift_expression does not evaluate as an expression in X (SyntaxError); it is guidance prose". The spec declares no `verification.generator` on purpose, because `sigma(t)` is a per-path random coefficient and the jump generator is non-local. Replication cannot change an "unavailable", so it did not run. This is the 9-not-10 row; it is not a failure.
- terminal_law:            not declared (`terminal_law_ok: unavailable`).
- shape:                   X: skewness 2.836 +/- 0.064, excess kurtosis 18.33 +/- 1.43 (heavy-tailed, which is why its variance s.e. is 7.2e-3). V: skewness 0.447 +/- 0.004, excess kurtosis 0.116 +/- 0.011.
- constraints:             finite pass, positivity pass (neg_fraction 0), v_in_support pass. No gate violation and no clipping: `solver.py` has no `np.maximum(X, 0)` statement. Non-gate invariants all pass: `martingale` drift 3.82e-5 against a bar of 6.67e-5 (headroom 0.24 decades, the thinnest of the six), and `dynkin_x2_exp_neg_v` and `dynkin_log_ito` both pass. Those two are the fixed-time generator identities the spec carries in place of the missing Dynkin ladder.
- reported_moments_agree:  true (worst relative difference 5.2e-14, so `ddof=1` is correct).
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. All measurable checks passed and the generator check could not run, so the result is uncertified and not suspect. Exact terminal moments cannot establish that the paths came from this SDE, which is why a 10 needs a Dynkin verdict. The certification tier itself (Tier A, closed form validated) would allow 10.

No agent cap applied. `SOLUTION.md` describes Euler-Maruyama with M = 4 bridge substeps and V integrated exactly, and `solver.py` implements exactly that. The jump factor is applied once to the terminal value, which is exact for this linear equation. The hinge is computed from the solver's own simulated X with an exact-mean control variate, and it moves with `num_paths`. Nothing is smuggled in.

### Feedback for solver
- No defect found and no change to `solver.py` is requested. Moments, the hinge, the strong order, the constraints and the invariants are all inside their bars. The hinge is sampling-limited at 2.5e-3 relative against an 8% gate, so more paths or antithetic pairs would only tighten an already-passing number. The `dt` bias is not the issue (2.4e-4 relative).
- The 9 ceiling is a spec property: `verification.generator` is absent and `drift_expression` is prose, so Dynkin cannot run. Nothing in `solver.py` removes it, and the solver should not change anything to chase a 10. For the conductor: the spec's own `dynkin_note` calls this deliberate and the reason is sound (the kernel's local generator cannot express a random piecewise-constant `sigma(t)` or the non-local jump integral). It is a formulator-side limitation, not a missed surrogate: Path A already has the exact moments, and the moment ODE route was not needed.
- `scheme_family: euler-maruyama` is correct for this plan and the ladder confirmed it (0.5009 +/- 0.0057). Do NOT add `exact_sampling_components`. The X leg is stepped from the supplied increments, so a near-zero order would be a real defect here and the declaration would hide it. V is exact, and the kernel already abstains on it without a declaration.
- Thinnest margin to watch if the scheme is ever changed: the `martingale` coupling invariant at 3.8e-5 against a 6.7e-5 bar. It passes, and it is the check that confirms X and V share the same theta draws. Keep drawing `theta` once and using it for both.

</review>
