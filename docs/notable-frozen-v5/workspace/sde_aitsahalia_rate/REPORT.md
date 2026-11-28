# REPORT — sde_aitsahalia_rate

**Problem type:** SDE. The Aït-Sahalia interest-rate model: scalar, multiplicative noise, nonlinear drift that is singular at X = 0 and grows like X². The spec marks it stiff. It has no closed form, so the run is on **Path B**.

**Recommended plan:** `1-lamperti-trapezoidal`, score **10/10**, certified, provenance **`surrogate`**.

## Provenance of the scoring

Every plan was scored against a **derived deterministic surrogate**: a backward-Kolmogorov solve on [0.05, 10] (Nx = 8001, Nt = 4000) giving mean **0.7488676** and variance **0.0493644** at T = 0.1. There is no closed form, and the moment ODE does not close (it needs E[1/X] and E[X²]). A `surrogate` 10 is Tier A′. That is stronger than self-convergence, but it rests on the surrogate being right. Read the reference caveat below.

## Ambiguities recorded by the formulator

- **R28**, *"compare to the reference moments"* (marked `ambiguous`; mapped to `verification.kolmogorov`):
  - **The formulator's choice:** the reference is the Kolmogorov surrogate above.
  - **The formulator's own checks:** wider truncations ([0.05,15], [0.05,20], [0.02,20]) agree with it to < 5e-6 relative. An independent fine-step Monte Carlo in Z = X^(-1/2) gives mean 0.74914 ± 0.00035 and variance 0.04942 ± 0.00023.
  - **Why it is ambiguous:** the kernel's own 1.5× truncation guard widens the lower edge below X = 0, where the drift is singular. It returns `truncation_shift: [nan, nan]` and still reports `surrogate_ok: true`. **The guard therefore never actually runs on this problem.** Trust in the reference rests on the formulator's study, not on the kernel's check.

## Plans

All three plans use dt = 0.02 (5 steps, the contract step), 200 000 paths and seed 42. All were certified on their first cycle.

| Plan | Family | Score | Provenance | Mean rel err | Var rel err | `estimated_rel_error` | Strong order (design) | Dynkin z / bar | Iter |
|---|---|---|---|---|---|---|---|---|---|
| **1-lamperti-trapezoidal** | implicit | 10 | surrogate | 2.39e-4 | 4.39e-3 | 4.39e-3 (estimate) | 0.988 ± 0.012 (0.5; overshoot flagged, not failed) | 1.29 / 2.43 | 1 |
| 2-drift-implicit-milstein | milstein | 10 | surrogate | 1.84e-2 | 5.7e-4 | 1.84e-2 (estimate) | 0.924 ± 0.012 (1.0) | 0.42 / 2.43 | 1 |
| 3-drift-implicit-euler | implicit | 10 | surrogate | 1.96e-2 | 5.3e-3 | 1.96e-2 (estimate) | 0.512 ± 0.013 (0.5) | 0.47 / 2.43 | 1 |

- **Plan 1** uses the Lamperti transform Z = X^(-1/2), which makes the noise additive. It then takes a drift-implicit trapezoidal step in Z; each step has a unique positive root, found by safeguarded Newton with a bisection fallback. Every X stays finite and strictly positive with no clipping (min X = 0.32). Its mean-bias fraction of tolerance is 0.0076, not actionable.
- **Plan 2** is drift-implicit Milstein in X, with a per-step cubic solve. Its mean carries a real first-order dt bias of +1.84%, which is 36.5% of the 5% gate (`moment_bias_actionable: true`).
- **Plan 3** is drift-implicit Euler in X with the same cubic solve. Its mean bias is +1.96%, which is 39.8% of the gate (`moment_bias_actionable: true`).

Plans 2 and 3 certified with a bias the kernel marked actionable. They were not refined, because a certified plan exits the loop and is not eligible for a bias cycle. The winner, plan 1, does not carry that bias.

No `agent_cap` was applied to any plan, and no plan has `resolved: false`. All three report `constraints_ok: true` (finite and positive) and `invariants_ok: true`. No plan declares a gated functional, so there is no `functional_rel_error` to lead with: `estimated_rel_error` (the worst moment error) is the accuracy number.

## Best plan and why

The ranker (`verifylib/cli.py rank`) returned:

```
best: 1-lamperti-trapezoidal   decided_by: sqi
```

All three plans tie on score (10) and provenance (`surrogate`). The quality index separates them: 0.748 against 0.655 and 0.653. The index is driven by accuracy headroom (0.859 against 0.568 and 0.523). Plan 1 removes the ~1.9% first-order mean bias the other two carry, because the transform makes the noise additive and the trapezoidal drift step is second-order on it. Its worst moment error is 0.44%, against 1.84% and 1.96%.

## Agreement gate (Path B)

`cli.py compare` ran at num_paths = 200 000, dt = 0.02, on independent seeds (42 / 3444837047):

| Pair | Families | Difference (independent / shared seed) | Worst tol | Result |
|---|---|---|---|---|
| 1 vs 2 | implicit / milstein | 1.81e-2 / 1.85e-2 | 0.05 | **AGREE — circularity break** |
| 1 vs 3 | implicit / implicit | 1.96e-2 / 1.97e-2 | 0.05 | AGREE (same family, not a break) |
| 2 vs 3 | milstein / implicit | 9.10e-3 / 5.85e-3 | 0.10 | **AGREE — circularity break** |

The pool contained two families, so the Path-B early-exit was satisfied (`single_family_pool: false`). The winner already scored 10, so no extra evaluator pass was needed to price the agreement in.

**What the gate does not establish.** It does not test the equation itself. Every plan read the same formulator's drift and diffusion, so a mis-transcribed equation would pass unanimously. The differences it measured (~1.8–2%) are mostly the dt mean bias of plans 2 and 3, not a disagreement about the answer.

## Phase 2b

Not run. The winner's `moment_bias_actionable` is `false` (mean bound, `moment_bias_frac_tol` 0.0076).

## Verification gaps

- **The reference's truncation guard did not run (kernel defect).** `truncation_shift: [nan, nan]` was reported as `surrogate_ok: true`. The guard's 1.5× widening crosses X = 0, where the drift is singular, and the kernel treats the NaN as a pass. The formulator also showed that setting the lower bound to 0.0 makes the *reference itself* NaN, again with `surrogate_ok: true`. The reference value is supported only by the formulator's out-of-band bound study and its independent Z-space Monte Carlo. **This should be fixed in the kernel:** a NaN guard must not count as trusted.
- **The winner's error is below its own sampling noise.** Plan 1's `estimated_rel_error` (4.39e-3) is smaller than its `mc_se_rel` (6.67e-3), and its mean error (2.39e-4) is below its standard error (4.98e-4). At 200 000 paths, its accuracy beyond "inside the noise" was **not measured**. The run shows plan 1 is within tolerance and statistically indistinguishable from the reference. It does not show that plan 1 is accurate to 0.44%. The run is still `resolved: true` (CI width 1.34% against a 5% bar), so the pass/fail verdict is sound.
- **Analytic reference check unavailable** (`cli.py gate` warning): no analytic moments are claimed, so there is no closed form to validate against. This is expected on Path B.
- **Weak order** was indeterminate at the noise floor for plan 1 and is not scored.
- **Checks reported `unavailable`** because the spec declares none of what they test: `cross_check`, `functionals`, terminal law and cross-moments.
- **Plan 1's order overshoots its design.** It measured 0.988 against a declared `implicit` design order of 0.5. Additive noise makes the scheme's strong order 1.0, so this is expected. The band is one-sided and it is flagged, not failed.
- **Plan 2's `<metrics>` block was not copied verbatim from the kernel.** Its evaluator rebuilt it from the `--json` output, because that mode printed no block. Score and provenance are the kernel's. Plan 2 is not the shipped plan.
- **`invariants_not_reported`:** none listed for the winner.
- **Final `cli.py gate`:** exit 0. Its only finding is the analytic-reference warning above. No `GUARDRAIL_UNSATISFIED` file.
