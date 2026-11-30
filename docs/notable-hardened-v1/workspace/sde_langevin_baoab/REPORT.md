# sde_langevin_baoab — REPORT

**Problem.** SDE, underdamped Langevin dynamics in a harmonic well (2 states q, p; one Brownian motion entering p; additive noise; linear, non-stiff). T = 1, dt = 0.04, 100 000 paths, seed 42. Graded on per-component mean (5%) and variance (10%) at T = 1 against exact moments. Path A (closed-form moments declared).

**Outcome: no plan certified.** All three plans score **9/10, `certified: false`**, provenance **`analytic_unvalidated`**. Every measured accuracy check passes with wide margin; the 9 is a ceiling on the *evidence*, not on the accuracy (see Verification gaps). This is not a 10 and should not be read as one.

## Ambiguities (from the formulator)
- **R9** — *"Compute the empirical means and variances of q(T) and p(T) at T = 1 by Monte Carlo and compare to the known per-component moments."* The formulator carried exact per-component moments (derived from the matrix exponential; agree with the integrated moment ODE to ~6e-14 relative) but the kernel's reference check pairs only the scalar `mean_expression`/`variance_expression`, so on this 2-D spec it reports `unavailable`. The formulator left the scalar fields null rather than let q be graded against p's moments. Consequence: the provenance is `analytic_unvalidated` (the closed form was accepted on provenance, not validated by the kernel).

## Provenance of the scoring
`analytic_unvalidated`: the reference is the closed-form moments, whose agreement with the moment ODE was checked by the formulator by hand but could not be validated by the kernel (`reference_outcome: unavailable`, Tier A⁻). Weaker than `analytic`, stronger than `self_convergence`.

## Plans
| plan | scheme | score | cert | est. rel. err (worst moment, MC-resolved) | strong order (floor 1.0) | iter | state |
|---|---|---|---|---|---|---|---|
| 3-exponential-euler | stochastic exponential Euler, step-averaged noise factor `A⁻¹(E−I)B/h` (was left-point `E·B`, 8/10) | 9 | no | 1.05e-2 (var q) | 0.990 ± 0.011 | 2 | stopped |
| 1-exact-hamiltonian-splitting | Strang `R(h/2) O(h) R(h/2)`, exact rotation + exact OU step on supplied `dW` | 9 | no | 1.11e-2 (var p) | 0.993 ± 0.011 | 2 | stopped (plateau) |
| 2-baoab | began as BAOAB (mean q bias −3.1%, 62% of its tolerance); refined to the same exact-rotation Strang splitting, re-declared `strang-splitting` | 9 | no | 1.11e-2 (var p) | 0.993 ± 0.011 | 2 | stopped (plateau) |

All errors are the kernel's measured relative errors against the exact moments; `resolved: true` on all three (`mc_se_rel` ≈ 4.5e-3 at 100k paths). The ≈1% variance errors are ~2.5 standard errors of sampling noise, not scheme bias: the measured discretisation bias is ≤ 0.098% (plans 1/2) and 8.3% of the variance tolerance (plan 3, kernel marks it not actionable). Terminal-law KS passes on all (≈1.65e-3 vs critical 2.83e-3). No `agent_cap` applied to any plan. No declared functional, so `functional_*` fields do not apply.

**Best plan: `3-exponential-euler`.** Ranker output: `best: 3-exponential-euler   decided_by: sqi` (sqi 0.715 vs 0.707 for plans 1 and 2). The margin is small (0.008) and the pool is close to indistinguishable on quality: score and provenance tie, and plans 1 and 2 are the same scheme and tie with each other exactly. All three are comfortably inside the gates, so any of them is an acceptable answer; the ranker's pick is a narrow-margin quality call, not a decisive measurement.

## Notes on how the run went
- **Spec defect fixed (once).** The gated `shape` invariant used the unbound name `terminal_paths`, raised `NameError` in the kernel, and capped all plans at 9 (`invariants_not_reported: ['shape']`). The formulator was re-dispatched once and changed it to `X.shape == (num_paths, 2)`; it now evaluates and passes. That removed one of three caps and did not change any score because the other two remain.
- **Bias-removal cycles (plans 2, 3).** The kernel flagged variance bias (0.24 / 0.25 of tolerance, `moment_bias_actionable: true`). Plan 2's Verlet B/A half-steps were replaced by the exact Hamiltonian flow (variance-p bias −2.15% → +0.04%, mean-q −3.1% → +0.07%); plan 3's noise factor went to the exact step average (var p −5.5% → −0.67%). Both rewrote the scheme and re-declared/noted accordingly. Consequence: **plan 2 is no longer BAOAB**, so the problem's namesake scheme was not the one shipped, and plans 1 and 2 are one scheme counted twice.
- **Plan 3 stopped by the conductor after one improving cycle** (8 → 9) rather than by the plateau rule, because the evaluator found no remaining solver defect and both remaining caps are structural; another cycle would have re-scored an unchanged file. Disclosed here because it departs from the letter of the loop.
- Phase 2b not run (no winner). Agreement gate not applicable (Path A).

## Verification gaps
- **Reference check unavailable (Tier A⁻) — the binding gap.** No plan can exceed 9 on this spec until the spec vocabulary/kernel can pair per-component closed forms (`applies_to_component`) with the moment ODE. This is a formulator/kernel limitation (R9), common to all plans.
- **Dynkin abstained (`dynkin_ok: unresolved`) on all three** — not a failure. Raw generator residuals fall at clean second order (ratios ≈ 4) on every test function, but the extrapolated limit moves between the ladder's two windows (e.g. 31.7 and 75.6 paired standard errors for plan 1), so no verdict. Reported `dynkin_z` values (56.0 for plans 1/2; 32.3 for plan 3) are not verdicts. Consequently nothing establishes by Dynkin that the paths come from this SDE; the closed-form moments and KS law test carry that, and both pass. The rubric holds a plan without a Dynkin verdict at 9.
- **Weak order** is reported but not scored; plans 1/2 read ≈1.77 (out of band above the declared 1.0), plan 3's is indeterminate at the noise floor.
- **Common-mode risk.** All three plans read the same formulator-written operator, so a mis-transcribed equation would pass unanimously. The closed-form moments were cross-checked against an independent matrix-exponential computation by the formulator, but the kernel did not validate them. The benchmark harness is the only spec-independent check.
- The q–p covariance is not graded or checked by the kernel (plan 1 reported 2.4% off the exact value, within noise).
- The final `gate` run exits 0 with one warning: the reference-unavailable warning above.
