---
id: 3
plan_slug: levy-free-milstein-reflected
scheme: milstein-levy-area-free (x-coordinate Milstein with the symmetric iterated-integral terms only, mirror reflection at the faces)
scheme_family: milstein
levy_area_treatment: omitted
boundary_treatment: reflection
strategy: Step the allele frequencies in the problem's own x-coordinates with the spec's 3-channel factorisation sigma_ik = (delta_ik - x_i) sqrt(x_k), adding the Milstein terms built from the symmetric part of the iterated integrals (computable from dW; the Levy areas are omitted, so strong order 0.5), with in-coefficient truncation and a mirror reflection across any face an increment overshoots.
---

## SDE Reference

Two-dimensional Ito system for the allele frequencies (x1, x2) of the first two of three alleles,
third frequency x3 = 1 - x1 - x2, on the simplex x1 >= 0, x2 >= 0, x1 + x2 <= 1:

```
dx_i = (theta_i - theta * x_i) / 2 dt + sum_j sigma_ij(x) dW_j,      i = 1, 2
sigma sigma^T = a,     a_ij(x) = x_i (delta_ij - x_j)
  a_11 = x1 (1 - x1),  a_22 = x2 (1 - x2),  a_12 = a_21 = -x1 x2
```

| parameter | value |
|---|---|
| theta_1 = theta_2 = theta_3 | 0.5 |
| theta = theta_1 + theta_2 + theta_3 | 1.5 |
| (x1(0), x2(0)) = (X_0, Y_0) | (0.05, 0.15), so x3(0) = 0.80 |
| T | 1.0 |
| noise_dimension (kernel `dW` channels) | 3 |

**Factorisation stepped with**: the spec's own 3-channel form,
`sigma_ik = (delta_ik - x_i) r_k`, `r_k = sqrt(x_k)`, k = 1..3, with x3 = 1 - x1 - x2.
`sigma sigma^T = a` exactly on the simplex. So the diffusion part of the step is
`sum_k sigma_ik dW_k = r_i dW_i - x_i (r . dW)`.

**Exact reference values at T = 1** (closed form from the exactly closing moment hierarchy):

| quantity | value |
|---|---|
| E[x1] | 0.199496143390046 |
| E[x2] | 0.246732798664147 |
| Var[x1] | 0.0492068384015501 |
| Var[x2] | 0.0632228803034971 |
| Cov(x1, x2) (`allele_covariance`) | -0.0134310411410518 |

## Numerical Scheme

- **Method**: Milstein without Levy areas, in x-coordinates. Per step, with `r_k = sqrt(max(x_k, 0))`
  (k = 1..3, x3 = 1 - x1 - x2) and the step's increments `dW_k`:

  ```
  rW   = sum_k r_k dW_k
  EM_i = x_i + 0.5 * (theta_i - theta * x_i) * dt + r_i dW_i - x_i rW

  # symmetric-part Milstein correction  C_i = sum_{j,k} (L^j sigma_ik) * S_jk,
  # S_jk = 0.5 (dW_j dW_k - delta_jk dt), L^j = sum_m sigma_mj d/dx_m. Closed form:
  Sii  = 0.5 * (dW_i**2 - dt)
  Sr_i = 0.5 * (dW_i * rW - r_i * dt)          # (S r)_i
  q    = 0.5 * (rW**2 - dt)                    # r^T S r, using |r|^2 = sum_k x_k = 1
  trS  = 0.5 * (sum_k dW_k**2 - 3 * dt)
  C_i  = 0.5 * Sii - 1.5 * r_i * Sr_i + 1.5 * x_i * q - 0.5 * x_i * trS

  x_i <- EM_i + C_i        for i = 1, 2;   then x3 = 1 - x1 - x2
  ```

  This uses `L^j sigma_ik = -(delta_ij - x_i) r_j r_k + 0.5 (delta_ik - x_i)(delta_jk - r_j r_k)`,
  which has no `1/r` singularity: the `delta_kj r_j / r_k` term collapses to `delta_kj`. The closed
  form was checked against the full `(i, j, k)` tensor contraction on 1000 random simplex states:
  maximum difference 6e-17, and `sum_i C_i = 0` to 3e-17, so the step preserves x1 + x2 + x3 = 1.
- **Why the correction matters here**: near a face, `x_i -> 0`, the correction reduces to
  `C_i -> (dW_i^2 - dt)/4`. With the drift `theta_i/2 dt = dt/4`, the step becomes
  `x_i' ~ (r_i + dW_i/2)^2`, the square of an Euler step in `sqrt(x_i)`. That is the coordinate in
  which the attainable face (local BESQ dimension 2 theta_i = 1, a reflected Brownian motion squared)
  is smooth. Plain Euler-Maruyama with the same reflection lacks this term, and measured
  (4 x 200000 paths) it lands at **+9.3% on E[x1] at dt = 0.025**, failing the 5% gate, with a bias
  shrinking only like sqrt(dt). **Do not "simplify" this plan to Euler-Maruyama.**
- **Face treatment (reflection)**: the correction does not make overshoot impossible. After each
  step, mirror the state back across every face it crossed, in the (x1, x2) chart, repeating until it
  is inside (corners can need two or three passes; cap at 10 and assert):
  - `x1 < 0`  ->  `x1 = -x1`
  - `x2 < 0`  ->  `x2 = -x2`
  - `x1 + x2 > 1`  ->  with `s = x1 + x2 - 1`: `x1 -= s`, `x2 -= s` (Euclidean mirror across x3 = 0)
- **dt**: 0.025 (the contract step; `Nt = max(1, round(T/dt))`, then `dt = T/Nt`, so Nt = 40)
- **num_paths**: 50000 (kernel evaluation count; the harness's scored call uses 200000, then repeats with 50000)
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: the symmetric part only, as above. **The Levy-area (antisymmetric) part of
  the iterated integrals is omitted**, since the noise is non-commutative and the contract supplies
  no `dW_sub`. Hence `levy_area_treatment: omitted` in the frontmatter, and the strong order below.
- **Expected strong order**: 0.5. Not 1: without the Levy areas a Milstein scheme on non-commutative
  noise is strong order 1/2. At attainable faces with local BESQ dimension 1, no method using
  equidistant Brownian increments exceeds L1 rate 1/2 in these coordinates (Hefter-Jentzen), so a
  pre-asymptotic ladder may read somewhat below 0.5. The spec's band floor is 0.5 - 0.4 = 0.1.
  The spec declares no `expected_strong_order_milstein`, so the kernel holds this plan to the 0.5
  floor, which is the right one for this scheme.
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments. `analytic_moments.has_analytic_solution == true`, closed
  forms for both means, both variances and the covariance. The spec expects provenance
  `analytic_unvalidated`, because the spec-time reference check cannot pair the per-component 2-D
  keys. The formulas were validated out of band. `allele_covariance` is gated at 10% relative
  (`functionals.allele_covariance`, gate true).

### Expected accuracy at the contract step

Measured during planning with exactly this step and reflection rule (4 x 100000 paths, relative
bias, with the standard error of the mean of the 4 runs in brackets):

| dt | E[x1] | Var[x1] | E[x2] | Var[x2] | Cov | reflected path-steps |
|---|---|---|---|---|---|---|
| 0.025 | +0.97% (0.26) | +2.6% (0.4) | +0.72% (0.09) | +2.3% (0.24) | -3.9% (0.35) | 2.9% |
| 0.0125 | +0.44% (0.11) | +1.25% (0.14) | +0.27% (0.13) | +1.1% (0.14) | -1.6% (0.7) | 1.6% |

The bias is first order in `dt`. It passes every gate at the contract step. The binding margin is
the covariance: a -3.9% bias plus the 200000-path `2 SE` of about 1.6% gives about 5.5% against the
10% tolerance, and about 7% at 50000 paths. This plan is bias-limited on the covariance and the
variances, unlike a sampling-limited scheme. Report the kernel's `functional_bias_rel` against
`functional_se_rel` in Results so that is visible. A covariance error well beyond about 6% at
200000 paths signals a wrong correction coefficient or a wrong reflection rule, not `dt`.

## Implementation Notes

- **Problem coordinates, deliberately.** This plan steps x directly with the factorisation the spec
  declares. Its value as a cross-check is that it shares no change of variables with any other route
  to the answer. Do not rewrite it into square-root or sphere coordinates: that would change what the
  plan establishes.
- **This is a time-stepping scheme driven by the supplied increments**, as `problem.md` requires.
  Every quantity in the step is computed from that step's `dW`. Do **not** declare
  `exact_sampling_components`.
- **In-coefficient truncation**: `r_k = np.sqrt(np.maximum(x_k, 0.0))`, inside the coefficient, as
  the spec's generator does. After the reflection the state is always in the simplex, so this guard
  acts only at roundoff. Keep `x3 = 1 - x1 - x2` recomputed from (x1, x2) every step rather than
  stepped separately.
- **The reflection is a state map, and the kernel's state-clip scan may warn on it.** It warns if it
  is written as `x = np.abs(x)` or similar. **Say in Results that this is a reflecting scheme**: the
  exact process is instantaneously reflected at every face, and the mirror is the scheme's discrete
  version of that reflection, not a clip that hides an excursion. Report the fraction of path-steps
  that reflected (expected about 2.9% at dt = 0.025) and confirm that no terminal state needed more
  than the capped number of passes. `np.where(x < 0, -x, x)` expresses the same map. Either way,
  declare it.
- **Floating-point simplex check**: the gated constraint is `X[:, 0] + X[:, 1] <= 1.0` in floating
  point. The mirror across x3 = 0 leaves `x1 + x2 = 1 - s < 1`. After the final step, assert
  `x >= 0` and `x1 + x2 <= 1` on the returned array, and report a violation if one occurs rather than
  clipping it away.
- **Kernel hooks** (`problem_spec.json` implementation_notes):
  - Signature: `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.
  - When `dW` is given it has shape `(num_paths, Nt, 3)`, already scaled by sqrt(dt). Use it
    exactly: take `Nt = dW.shape[1]`, `dt = T / Nt`, and step `n` uses `dW[:, n, :]`. All three
    channels feed both the diffusion and the correction. Draw no randomness of your own.
  - When `dW is None` (the harness calls), use `rng = np.random.default_rng(seed)` and draw
    `rng.standard_normal((num_paths, 3)) * sqrt(dt)` **per step**. Do not pre-allocate the
    `(num_paths, Nt, 3)` block.
  - `observables = {name: phi}`, where `phi` takes the `(num_paths, 2)` state array. Accumulate
    `0.5 * (phi(x_prev) + phi(x_new)) * dt` with `x_new` taken **after** the reflection, and return
    the accumulations as `out["path_integrals"]`. The spec's Dynkin test functions are `X[:, 1]**2`,
    `X[:, 0]*X[:, 1]` and `np.exp(-8.0*X[:, 0])`. `exp(-8 x1)` probes the x1 = 0 face where this
    scheme reflects, so it is the first place a wrong face treatment shows.
- **Return dict**: `terminal_paths` `(num_paths, 2)`; `empirical_mean` as a list of 2 floats;
  `empirical_variance` as a list of 2 floats with `ddof=1`;
  `functionals = {"allele_covariance": float(np.cov(x1, x2, ddof=1)[0, 1])}`;
  `functional_se = {"allele_covariance": std(z, ddof=1)/sqrt(num_paths)}` with
  `z = (x1 - mean(x1)) * (x2 - mean(x2))`; plus `num_paths`, `dt` and `T`.
- **Two path counts**: the harness calls at 200000 and then 50000 with the same seed. A genuine
  per-call simulation satisfies "differ but agree within noise" automatically. Never cache.
- **Contract**: numpy and the standard library only. No work at import time. Seed only through
  `np.random.default_rng(seed)`. Use the `dt` you are given, and do not sub-step internally.
- **Variance reduction: none, deliberately.** There is no payoff, every graded quantity is
  MC-resolved at 50000 paths, and on the covariance this plan is limited by bias, not by sampling.
- **Cost**: vectorised over paths with `(num_paths, 3)` arrays for 40 steps, plus a short reflection
  loop. About a second at 200000 paths. Do not form the `(num_paths, 3, 3, 3)` tensor: the closed
  form above replaces it.

## Results

`solver.py` implements the plan as specified: 3-channel x-coordinate step, symmetric-part Milstein
correction `C_i` in the closed form above (no `(i,j,k)` tensor), in-coefficient truncation
`r_k = sqrt(max(x_k, 0))`, and a mirror reflection across x1 = 0, x2 = 0 and x3 = 0 (cap of 10
passes, asserted). No `dW_sub` (the spec declares no sub-increments); no `exact_sampling_components`.
`dW=None` draws `standard_normal((num_paths, 3)) * sqrt(dt)` per step from `default_rng(seed)`;
`dW` given is used exactly (`Nt = dW.shape[1]`). Both hooks (`dW`, `observables` with the three Dynkin
test functions) were exercised and run.

**This is a reflecting scheme.** The exact process is instantaneously reflected at every face; the
mirror map is the scheme's discrete version of that reflection, not a clip that hides an excursion.
Fraction of path-steps that reflected: 2.87% (200000 paths), 2.85% (50000 paths), matching the
planned 2.9%. No state needed more than the pass cap. Returned-array checks: finite, `x >= 0` and
`x1 + x2 <= 1` all hold (no violations).

dt = 0.025 (Nt = 40), T = 1, seed 42.

| quantity | exact | 200000 paths | rel err | 50000 paths | rel err |
|---|---|---|---|---|---|
| E[x1] | 0.199496143 | 0.201551537 | +1.03% | 0.201967324 | +1.24% |
| E[x2] | 0.246732799 | 0.247855809 | +0.46% | 0.248911769 | +0.88% |
| Var[x1] | 0.0492068384 | 0.0508536629 | +3.35% | 0.0508467759 | +3.33% |
| Var[x2] | 0.0632228803 | 0.0644350832 | +1.92% | 0.0648876999 | +2.63% |
| Cov(x1, x2) | -0.0134310411 | -0.0138871715 | +3.40% | -0.0143434762 | +6.79% |

Printed lines (200000 paths): `Empirical mean: [0.20155153676445603, 0.24785580933185303]`,
`Empirical variance: [0.05085366294904346, 0.06443508315089999]`,
`allele_covariance: -0.013887171499719799 +/- 0.00010782219921563983`.
(50000 paths: mean `[0.20196732429903896, 0.2489117686651415]`, variance
`[0.05084677593298436, 0.06488769993013371]`, covariance `-0.014343476213360233 +/- 0.00021582540542181326`.)

All graded quantities are inside their gates (means 5%, variances 10%, covariance 10%). The
covariance at 50000 paths is the binding margin (6.8% against 10%), as predicted: a bias of about -3.4%
(first order in dt) plus about 2 SE of sampling noise. The covariance's bias is bias-limited, not
sampling-limited. `functional_se` for `allele_covariance` is 1.08e-4 (200000) and 2.16e-4 (50000),
i.e. 0.8% and 1.6% of |Cov|.

## Evaluation

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic_unvalidated
estimated_rel_error: 0.0333
error_is_estimate: false
observed_order: 0.5396
observed_order_se: 0.0156
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.2454
strong_rel_err_se: 2.351e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
invariants_not_reported: ['dirichlet_stationary_law']
reference_outcome: unavailable
mean_rel_err: 0.0124
variance_rel_err: 0.0333
functional_name: allele_covariance
functional_rel_tol: 0.1000
functional_rel_error: 0.0206
functional_bias_rel: 5.593e-03
functional_se_rel: 0.0150
functional_limited_by: both
moment_bias_binding: variance
moment_bias_frac_tol: 0.2851
moment_bias_actionable: true
order_check: true
mc_se_rel: 7.965e-03
resolved: true
dynkin_z: 0.3160
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: f1f47df607ac9aa6d3413fe54a99ebb9fae5932fb6e5c048d9c1daaccb9d31e9
solve_time_s: 0.2050
wall_time_s: 24.5200
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Every gate came back clean (moments, MC resolution, constraints, orders, Dynkin, functional). The score is bound at 9 by the certification ceiling, not by anything in `solver.py`: the spec-time reference check returned `unavailable`, so provenance is `analytic_unvalidated` (Tier A-) and `certified: false`. The spec predicted exactly this (`expected_provenance: analytic_unvalidated`, `provenance_as_expected: true`).

### Numerical Accuracy
- provenance:              analytic_unvalidated  (reference route: analytic_moments; the closed forms were used for grading but `reference_outcome` is `unavailable`)
- mean_rel_err:            x1 1.24% +/- 2.0 x 0.0010 (abs SE; 0.50% relative), x2 0.88% +/- 2.0 x 0.0011 (0.46% relative); tolerance 5%. Both pass at the family-wise multiplier 2.53
- variance_rel_err:        x1 3.33% +/- 2.0 x 0.000405 (1.65% relative), x2 2.63% +/- 2.0 x 0.000427 (1.35% relative); tolerance 10%. Both pass
- mc_se_rel:               7.97e-03   resolved: true (CI width 1.65% / 1.35% of the variance against a 5% resolution bar, at 50000 paths)
- functional_rel_error:    2.06e-02 against functional_rel_tol 0.10  (bias 5.59e-03 + sampling 1.50e-02 -> limited by both, binding functional allele_covariance)
- observed_order:          0.540 +/- 0.016 (expected_strong_order 0.5, one-sided below the declared floor). Component 1 reads 0.559. Median-based order 0.570
- weak_order:              1.14 (x: 1.14, x^2: 0.93, tanh: 1.25 on x1). Inside the band and never scored on
- dynkin:                  ok. z = 0.32, 0.28 and 0.17 on x2^2, x1*x2, exp(-8 x1) against the family-wise bar 2.43. Not replicated, because the plan was not marginal (|z - bar| = 2.11, outside the 0.7 margin) and one seed settled it
- terminal_law:            not declared (no closed-form terminal law in the spec)
- shape:                   skewness 1.364 +/- 0.010 (x1), 1.067 +/- 0.009 (x2); excess kurtosis 1.173 +/- 0.037 (x1), 0.163 +/- 0.025 (x2). The exact hierarchy gives 1.368 / 1.070 and 1.209 / 0.197, so the shape is right within about 1 SE on skewness and about 1 SE on kurtosis
- constraints:             finite true, positivity true, simplex true (all gated, zero drift, headroom 6.0 decades). `dirichlet_stationary_law` is `not_reported`, which is by design (no tolerance declared, non-gate)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                certification. Tier A-: the reference check could not run, which is no evidence rather than weak evidence

### What the 9 is and is not
- **Not a solver defect.** The rubric's own row read 10 ("every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved") and `dynkin_ok` is true. The cap comes only from `reference_outcome: unavailable`.
- **Formulator-side limitation, already recorded by the spec.** `analytic_moments.validation_note` says the kernel's reference check pairs only the scalar keys `mean_expression` / `variance_expression` with `verification.moment_ode`, not the per-component 2-D keys (`mean_X`, `variance_X`, ...) this spec uses, so every plan on this problem tops out at 9 whatever its accuracy. The spec says the formulas did pass the same checker on scratch copies. This is a kernel/spec-vocabulary gap, not an omitted surrogate: the moment ODE is declared and exact. No solver edit can move this score.
- **No Milstein claim defect.** `milstein_claim` is null: the plan declares `scheme_family: milstein` on a `levy_area` spec but also `levy_area_treatment: omitted`, which is what the rule asks for. The measured strong order (0.540 +/- 0.016) is Euler-like, as the plan states.

### Skip vocabulary
- `cross_check_ok`, `cross_plan_agreement`, `surrogate_ok`, `terminal_law_ok`, `cross_moment_ok`: `unavailable` (nothing declared or no sibling plan to compare against). None is a pass and none is a failure.
- `dirichlet_stationary_law`: `not_reported` (declared without a tolerance; reported, not scored).
- Dynkin on `exp(-8 x1)`: the extrapolation order was unresolved (the residual shrinks 0.0062 -> 0.0050 -> 0.0028, but the fitted rate, -0.86, is outside the believable band 0.5-4.0). Its extrapolated residual is still within noise (z = 0.17), so the verdict stands. This is a property of the problem near the x1 = 0 face, not of this solver. The x1*x2 test's finer difference was inside its own MC noise, so it used the assumed order 1.

### Feedback for solver
- Nothing needs changing for the score. 9 is the ceiling this spec allows, and it is reached with every gate clean.
- **A residual bias exists and is larger than the kernel's covariance bias term suggests.** `functional_bias_rel` (0.56%) is the ladder's own Richardson estimate at 20000 paths, and `functional_se_rel` (1.50%) is your reported `functional_se`. Neither compares the covariance to the exact value. By direct arithmetic on the kernel's numbers, the ladder's covariance at dt = 0.025 is -0.014013 against the exact -0.013431 (4.3% off), and your own 50000-path result of -0.014343 is 6.8% off, about 4 of its own reported standard errors. That matches your Results and your planning table (a bias of about -3.4%, first order in dt) and is still inside the 10% gate, but it is a real margin of about 3 percentage points at 50000 paths, not the 2% the kernel's `functional_rel_error` shows. The two terms are comparable (bias 0.56% against sampling 1.50%), which is why the kernel says `both`.
- Variance is the binding moment-space bias: 2.85% against a 10% tolerance (`moment_bias_frac_tol` 0.285, `actionable: true`, shift 12.2 SE). The mean carries 0.91% of a 5% tolerance (18% of tolerance, 7.0 SE). Both are first-order in dt, as the weak order 1.14 says. At the contract dt = 0.025 you cannot step finer, so the only lever is a scheme with less bias at that step. Do not add paths for this: at 200000 paths the sampling term halves and the bias does not move.
- If you want a lower bias at the same dt, the spec's `implementation_notes` already names the route: step in square-root (sphere) coordinates, where the coefficients are smooth and the faces are crossed freely, so no reflection is needed. That would change what this plan establishes (its stated value is being the x-coordinate cross-check), so treat it as a separate plan, not an edit to this one.
- The kernel's `notes` list is empty, so no state-clip warning was recorded for `_reflect`, and your Results say plainly that this is a reflecting scheme, which is the right declaration. I did not measure how much of the first-order bias comes from the 2.9% of reflected path-steps, so I make no claim about it.
- `reported_moments_agree` passed to 1.2e-14: `ddof=1` is correct.
- The `dW` hook is consumed exactly (`Nt = dW.shape[1]`, three channels, no private draws), which is why the order study read a clean 0.54 rather than a value near zero. Keep that.

</review>
