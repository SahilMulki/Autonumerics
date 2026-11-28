# REPORT — sde_sis_epidemic

**Problem:** SDE, `stochastic_sis_epidemic` — scalar, multiplicative noise g = sigma*X*(N-X), stiff nonlinear drift. T=0.5, contract dt=0.02. Path B (no closed form).

## Ambiguities
None — all 26 ledger entries (R1–R26) were `mapped`; none `ambiguous` or `dropped`.

## Provenance of the scoring
**`surrogate`** (Tier A'): the reference is a backward-Kolmogorov solve on [-5, 105] (mean 6.60172, variance 39.7989); bounds [0,100] give NaN so the spec avoids them. Not a closed form. The moment ODE does not close. Truncation-guard shift ~3e-7.

## Plans
| plan | scheme (family) | score | cert | provenance | est. rel. error | strong order | iter |
|---|---|---|---|---|---|---|---|
| 1-logit-strang-heun | logit-coordinate Strang splitting, exact logistic half-flows, Heun on bounded drift + additive noise (strang-splitting) | 10 | yes | surrogate | 7.517e-03 (measured vs surrogate) | 0.9993 ± 0.0157 | 1 |
| 2-strang-milstein-in-i | initially Strang + Milstein in I (milstein); after polish, rewritten to the same logit-Heun noise step (strang-splitting) | 10 | yes | surrogate | 7.517e-03 | 0.9993 ± 0.0157 | 1 + polish |
| 3-logit-drift-implicit-euler | backward-Euler on full logit drift (implicit) | 7 | no | surrogate | 6.5e-02 | 0.943 ± 0.010 | 1 |

Plan 3 failed the mean gate (6.5% vs 5%): a real first-order dt bias (Richardson limit 6.624, graded step 0.418 above it); Dynkin unresolved on X and X². Not cycled further because other plans certified. Stopped neither plateaued nor max_iter — left unfinished.

## Recommendation
**1-logit-strang-heun.** Ranker: `decided_by: tie`. **The final pool is indistinguishable on quality; plan 1 is a default, not a measured winner.** Plans 1 and 2 are now the same scheme (solver outputs identical on the shared seed, difference 7e-15).

Before the polish, the ranker chose plan 2 (Milstein-in-I) by sqi, 0.685 vs 0.672 — a margin well inside noise.

## Phase 2b polish (plan 2)
Binding moment `mean`, `moment_bias_frac_tol` 0.2239 → after: binding moment became `variance` at 0.0862 (mean no longer binds). **Accepted** (certified, score 10 not below 10, frac_tol strictly lower). Family re-declared milstein → strang-splitting. Side effect: it collapsed the pool's only cross-family certified pair into one scheme.

## Accuracy
Spec declares no gated functional; `estimated_rel_error` (state-moment, worst of mean/variance) is the accuracy number. Winner: mean rel. err 2.99e-3 (tol 5%), variance 7.52e-3 (tol 10%), resolved (mc_se_rel 7.2e-3 < 5% bar at 100k paths); variance dt-bias fraction 0.086.

## Path B agreement gate
Before the polish, plan 1 (strang-splitting) vs plan 2 (milstein) AGREED at 1.351e-02 in moment space (tol 0.05), different families — second circularity break earned. After the polish this comparison is stale; the re-run is same-family (3.2e-03) and **does not** count as a break. Plan 3 (the only other family) scored 7, so no post-polish cross-family agreement exists for the shipped solvers. Both plans read the same formulator operator, so a mis-transcribed equation would pass unanimously; only the external harness is spec-independent.

## Verification gaps
- Reference check unavailable: no analytic moments claimed (Tier A' rests on the Kolmogorov surrogate).
- Pool warning: plans 1 and 2 are "the same scheme measured twice"; the pool is effectively two plans. Raised only in the final gate, after the pool-fill window, so not acted on.
- Plan 3 gate warning: `state_clip` at solver.py line 55 (`yn = clip(...)`) — plan 3 only, not shipped.
- Not reported / unavailable: functionals_ok, cross_check_ok, terminal_law_ok, accuracy seed study; weak order indeterminate (noise floor); `strong_order_above_band` flagged, not scored.
- Dynkin passed on all three test functions for plans 1/2 (z = -0.88, -1.38, +0.44 for plan 1; bar 2.43), but rests on the spec's own coefficients.
- Evaluator housekeeping notes on plan 2: slug and a stale "Milstein correction" bullet no longer match the scheme.
- Known unfixed kernel issues touching this spec: Kolmogorov truncation-guard NaN = pass (spec avoids [0,100] bounds); generator_nd d=1 broadcast bug (spec omits `verification.generator`).
