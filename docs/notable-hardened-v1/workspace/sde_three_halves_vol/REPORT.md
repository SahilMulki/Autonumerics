# REPORT — sde_three_halves_vol (N08)

**Type:** SDE, family `three_halves_stochastic_volatility` (scalar, multiplicative noise, superlinear drift, cubic g²). **Path B** — V has no closed form. Scheme-matched brief: `exact_terminal_law_admissible: false`, so no plan samples an exact law.

## Ambiguities (formulator choices)
- **R10** — "Both are known exactly." The exact graded values (E[1/V_T] = 11.622786285052442, Var[1/V_T] = 45.23510647598555) were derived via the CIR law of U = 1/V and checked three ways. The spec vocabulary has no field giving a *gated functional* an exact reference, so they reach the kernel only through ungated martingale invariants; the gated-functional check is a dt-ladder self-convergence.
- **R26** — "They must differ … and they must agree to within the sampling noise the two counts imply." Both path counts are carried (200000 graded / 50000), but no `evaluation_thresholds` key tests differ-and-agree; it is in `implementation_notes` and unchecked by the kernel.

## Provenance (read this first)
Every plan: **`manufactured_partial`, score 9, `certified: false`** (spec expected `self_convergence`). One circularity break (D1 against a validated operator); no surrogate route exists for V (moment hierarchy does not close, V's density is a power tail so no Kolmogorov truncation passes, T is far from stationary). **No plan certified, and none can by solver change**: 9 is the ceiling for this evidence path; a cross-family agreement break was not earned. Nothing here is a 10, and the 9 does not rest on a closed form for V.

## Plans
| plan | final scheme (family) | score | cert | iter | graded functional `inv_var_variance` | against exact reference (own runs, seed 42, dt=0.025) | strong order (floor 0.5) |
|---|---|---|---|---|---|---|---|
| 1-lamperti-strang-split | Strang in Z=V^-1/2, exact drift half-flows, additive noise shift (`other`) | 9 (agreement_cap 8) | no | 2 | err 9.96e-3 (bias 1.6e-3, se 8.3e-3) vs tol 0.10, limited by sampling | mean +0.09%, var −0.28% (200k) | 0.910 ± 0.049 |
| 2-reciprocal-alfonsi-implicit | rewritten: Strang in Y=V^-1/2, exact linear half-flows, trapezoid middle step on c/Y (`strang-splitting`, was `milstein`) | 9 (agreement_cap 8) | no | 2 | err 8.45e-3 (bias 1.4e-4, se 8.3e-3), sampling | mean +0.21%, var +0.76% (200k) | 0.858 ± 0.059 |
| 3-log-implicit-euler | rewritten: Strang in log V, exact −A·e^X flow, Stratonovich-Heun noise (`strang-splitting`, was `implicit`) | 9 (agreement_cap 8) | no | 2 | err 1.58e-2 (bias 7.5e-3, se 8.3e-3) vs 0.10, limited by both | mean −0.22%, var −2.3% (200k) | 0.856 ± 0.036 |

- Dynkin passed for all (z 0.36–0.37 vs bar 2.43); constraints (`finite`, `strict_positivity`) pass with no clipping; plans 1–3 consume every supplied dW.
- **Cycle 1 (before bias retry):** plans 2 and 3 were biased at the contract dt — against the exact values plan 2 read var −12.1% and plan 3 var +15.9%, both outside the 10% gate, yet the kernel scored them 9 because its gated check is ladder-relative (plan 2's ungated 1/X² martingale invariant caught it → `invariants_ok: false`). The bias-retry cycle fixed both (see table). Plan 1 was left unchanged (its V-variance bias is the positivity floor of the final exact drift half-flow; the two variants that removed it were measurably worse on the graded functional).
- **Winner early-exit never fired** (nothing certified).

## Best plan and ranker
`cli.py rank` → **best: 2-reciprocal-alfonsi-implicit**, `decided_by: sqi` (sqi 0.595 vs 0.589 vs 0.551).
**This is a near-tie, not a clear win**: plans 1 and 2 differ by 0.006 in sqi, all three share score and provenance, and by distance from the exact reference plan 1 is at least as accurate as plan 2 (var −0.28% vs +0.76% at 200k). The directory name `2-reciprocal-alfonsi-implicit` is stale — the plan now ships a Strang-splitting scheme. Either of plans 1 or 2 is a defensible ship; plan 3 carries ~2.3% variance bias at 4 steps.

## Agreement gate (Path B), last comparisons of the plans as they stand
- 1 vs 2 (`other` / `strang-splitting`): **DISAGREE (exit 2)** in V-moment space (diff 4.9e-1) — but the **graded functional agrees at 0.24σ**. The V-variance is heavy-tailed (infinite 4th moment), dt-biased in plan 1 by its positivity floor, and *not graded*.
- 1 vs 3: **INCONCLUSIVE (exit 3)** — V-moment 5.2e-2 straddles tolerance; functional differs 2.4σ (within sampling).
- 2 vs 3: **DISAGREE (exit 2)** (same family, `strang-splitting`/`strang-splitting`) — V-moment 6.0e-1; functional 3.26σ.
Per the conductor rule `agreement_cap: 8` is recorded on all three plans. I record plainly that this cap comes from a comparison in an ungraded V-moment space; in the graded functional space the plans 1 and 2 agree. No break is earned (families of 2 and 3 coincide; 1 vs 3 is inconclusive). Not established: both plans read the same formulator's operator, so a mis-transcribed equation would pass unanimously; the harness is the only spec-independent check.

## Unresolved / unmeasured
All three plans record `resolved: false` and `mc_se_rel` 5–10× larger than their own `estimated_rel_error` (0.0191 / 0.0799 / 0.0207). **The accuracy of V's own moments is unmeasured** at this path count — there is no reference for V's variance and V has an infinite fourth moment; this is *stopped unresolved* for the V-moment statistic, not "good". The graded quantity (the 1/V functionals) *is* resolved: `functional_se_rel` ≈ 8.3e-3 against tolerance 0.10. The one unresolved-retry cycle was dispatched for each plan; the solvers (correctly) changed nothing since the contract fixes path counts and dt, and the retry rule keyed on a flag that cannot clear here. All three are **stopped (plateaued at 9 → 9, iter 2)**; no `grading_violation`.
Phase 2b did not run (no certified winner).

## Verification gaps
- No Tier A/B evidence for V; ceiling 9 (`manufactured_partial`). The exact references for the graded functionals have no gated slot in the spec vocabulary (R10), so the kernel's gate is ladder-relative and **understates contract-step bias** (plan 3: 1.6% reported vs 2.3–2.7% against exact; the pre-rewrite plan 2 scored 9 with a 12% miss). The exact-reference comparisons above come from the plans' own printed results and the evaluators' reproductions, not from a kernel gate.
- R26 two-path-count differ-and-agree test is unchecked by the kernel.
- Spec warning: reference check unavailable (no analytic moments claimed).
- `invariants_not_reported`, weak-order (indeterminate at noise floor for plan 2) — see each plan's `<metrics>`.
- `agreements.json` also contains older entries from a previous run with differently named plans; they reference different solver hashes and are ignored by the kernel.
- Final `cli.py gate`: exit 0, one warning (reference unavailable); no `GUARDRAIL_UNSATISFIED`.
- `cli.py rank` additionally warned for all three plans that the reported accuracy is unmeasured at this path count (see Unresolved).
