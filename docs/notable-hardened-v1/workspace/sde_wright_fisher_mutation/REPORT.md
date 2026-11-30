# REPORT — sde_wright_fisher_mutation

**Type:** SDE (2-D Wright–Fisher diffusion with mutation, three alleles, theta_k = 1/2, T = 1). **Path A** (closed-form moments).
**Winner:** `1-sphere-geodesic-euler` — score 10, certified, provenance **`analytic`** (closed-form moments validated against the spec's own moment ODE for component x1 only; see gaps).

## Ambiguities (formulator's documented choices)
- **R7** — "Any sigma(x) with sigma sigma^T = a is a correct diffusion coefficient; which one you use is yours to choose, and so is how many Brownian channels you drive it with." Chose `noise_dimension = 3`, `G_ik = sqrt(x_k)(delta_ik - x_i)` (no singular denominators at the faces). Plans must accept 3-channel `dW`.
- **R24** — "They must differ — two Monte-Carlo estimates taken at different sample sizes do — and they must agree to within the sampling noise the two counts imply." No `evaluation_thresholds` key exists for this; both counts carried (`num_paths` 50000, `graded_num_paths` 200000). Enforced only by the harness. Both sphere plans' own runs showed differing estimates agreeing within sampling noise.

## Plans
| plan | scheme | score | cert | provenance | est. rel err | strong order (design 0.5) | iter |
|---|---|---|---|---|---|---|---|
| 1-sphere-geodesic-euler | Euler step on S² in y = sqrt(x); reflection by geometry | 10 | yes | analytic | 5.13e-03 (measured, closed form) | 0.4957 ± 0.0128 | 1 |
| 2-sphere-rotation-splitting | three exact plane rotations per step, alternating order | 10 | yes | analytic | 5.32e-03 | 0.4769 ± 0.0115 | 1 |
| 3-euler-maruyama-reflected | EM in (x1,x2,x3), sqrt(max(x,0)), reflect via abs + renormalise | 8 | no | analytic | 1.097e-01 | 0.4285 ± 0.0128 | 1 |

Plan 3 (the control baseline) failed the mean gate: x1 mean rel. error 0.1097 vs 0.05 tolerance (about +11% boundary bias, O(√dt), resolved, not noise); x2 mean on the gate edge (0.0505). `dynkin_ok` not run once moments failed. It stopped with iter 1 because the winner exit fired; it was not cycled further.

## Best plan
Ranker output: `best: 1-sphere-geodesic-euler   decided_by: sqi`. Plans 1 and 2 tie on score (10), certification and provenance; the quality index separates them narrowly (restricted index 0.518 vs 0.498; each plan's own index 0.562 vs 0.516). Consistency did not resolve on every plan, so it was dropped from the comparison (`ranking.comparable_keys`). This is a narrow margin: the two sphere plans are close to equivalent. Cost (plan 2 solves in 0.20 s vs 0.29 s) is reported only and not ranked on.

## Accuracy on the graded functional
`allele_covariance` (winner): `functional_rel_error` 1.59e-02 against `functional_rel_tol` 1.0e-01; `functional_bias_rel` 8.0e-05, `functional_se_rel` 1.58e-02; `functional_limited_by: sampling`. State-moment errors (context): mean x 1.54e-03, mean y 5.13e-03, variance x 2.7e-04, variance y 1.7e-04; `mc_se_rel` 8.0e-03; `resolved: true`. No agent_cap on any plan. The bias term was measured by the dt ladder (no `exact_sampling_components` declared; both plans consume the supplied increments).

## Phase 2b
Not run: the winner's `moment_bias_actionable` is false (`moment_bias_binding: variance`, `moment_bias_frac_tol` 0.0427 — 4.3% of the variance tolerance), so no bias-removal cycle was warranted.

## Verification gaps
- **Closed form backed for x1 only at the spec level.** `check-spec` validated the closed form through the moment ODE for x1; a 5% error planted in the x2 variance passed silently. x2 and covariance moments rest on the formulator's own scipy integration of the 5-moment ODE (agreement 3e-14) and long-run Dirichlet limit, not on a kernel check.
- **Spec-metadata not evaluated by the kernel:** `analytic_moments.covariance_XY`, `values_at_T`, `verification.structural_facts.attainable_boundary` are documentation only. The formulator could not confirm whether `mean_X` or `mean_expression` is read first on a 2-D problem.
- **Weak order indeterminate** (at the noise floor) for plans 1 and 2; strong order 0.496 / 0.477 sits just below/at the 0.5 floor within the one-sided band. The pathwise strong-error statistic (0.150 on plan 1) is not gated for this problem.
- **Dynkin on a single seed** (plan 1 z = 0.208, plan 2 z = 0.83/0.50/0.12 vs bar 2.43); not replicated since not marginal. Plan 2's extrapolation order was assumed 1 because the finer residual difference was inside MC noise.
- **Shared-operator blind spot:** all plans read the same formulator's operator, so a mis-transcribed equation would pass unanimously; Dynkin is built from the same spec. Only the external harness is spec-independent. The R24 two-sample-size check is enforced only by the harness.
- **Pool agreement gate not required** (Path A). Not run.
- **Final gate warnings (state_clip, all three plans):** `x2 = minimum(x2, 1-x1)` ulp-level guards in plans 1 and 2 (hit 0 times in the solver runs) and `x = abs(x)` reflection in plan 3. Reflection is declared in SOLUTION.md (`boundary_treatment: reflection`); plans 1–2 reflect by geometry on the sphere and the guard never fired.
- `cross_plan_agreement`, `cross_check_ok`, `terminal_law_ok`, `cross_moment_ok`, `surrogate_ok` were `unavailable` (not needed on Path A / not declared); none counts for or against.
