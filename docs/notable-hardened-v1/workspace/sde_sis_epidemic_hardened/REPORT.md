# REPORT — sde_sis_epidemic_hardened

**Problem type:** SDE. A scalar stochastic SIS epidemic with multiplicative noise, nonlinear and stiff. **Path B**: no closed form.

**Ambiguities:** none. All 24 requirements in the formulator's ledger are `mapped`, with none `ambiguous` or `dropped`. One choice to note: R10 ("every returned terminal state is finite and inside [0, N]") is carried as two gated `verification.constraints` (`finite`, `support [0,100]`), and `stability_check` is left `null`. A non-null value would replace the moment scoring this problem is graded on.

**Provenance of the scoring: `surrogate`.** The winner was measured against a deterministic Kolmogorov (backward-equation) solve, not a closed form:
- **Reference values:** E[I(0.5)] = 6.601720, Var = 39.798875.
- **Truncation guard:** clean, with shifts of about 1e-6 on bounds [-25,125] widened to [-62.5,162.5].
- **Moment ODE:** attempted, but it does not close.

This sits on Path B, where certification rests on that surrogate plus an independent cross-family agreement.

## Winner: `1-logit-strang-heun`

Scheme: Strang splitting in the logit coordinate Y = log(I/(N−I)). Each step is an exact logistic half-flow, then a stochastic-Heun step on the residual drift plus the additive noise, then another exact half-flow.

| Metric | Value |
|---|---|
| score / certified | **10 / true** |
| provenance | surrogate |
| mean_rel_err | 3.60e-3 (measured against the surrogate; tolerance 5e-2) |
| variance_rel_err | 7.27e-3 (measured; tolerance 1e-1) → estimated_rel_error 7.27e-3 |
| mc_se_rel / resolved | 5.03e-3 / true |
| observed strong order | 0.999 ± 0.016 (floor 0.5; one-sided band, overshoot only flagged) |
| Dynkin | z = 0.38 against a bar of 2.43, pass |
| moment bias | variance binds at 0.0862 of its tolerance, `moment_bias_actionable: false` |
| iter | 1 |

**Ranker:** `best: 1-logit-strang-heun   decided_by: tie`.

The winner is a **default, not a quality measurement**:
- **Why it is a tie:** plan 2 ended the run as the same map as plan 1. `compare` measured their shared-seed difference at 1.475e-15, so the two have identical metrics and nothing can separate them.
- **How the default was chosen:** the tie went to the plan that wrote the map first, with fewer iterations.
- **What this means:** the choice between plans 1 and 2 is immaterial. They are the same numerics.

No declared gated functional exists in the spec, so there is no `functional_rel_error` to lead with. The moment errors above are the graded quantities.

## Path B agreement gate

Live result, with both solvers as they stand now:

> AGREE: 1-logit-strang-heun vs 4-log-milstein differ by 4.329e-02 in moment space on independent seeds and 3.748e-02 on the shared seed (worst tol 0.05) at num_paths=200000, dt=0.02 — families strang-splitting / milstein, different, counts as a circularity break.

- **Comparison plan:** plan 4 (`milstein`, explicit unsplit Milstein in Z = log I).
- **The margin is thin:** 4.3e-2 against 0.05. Nearly all of the difference is plan 4's own first-order mean bias (−3.3%), not the winner's.
- **Superseded comparisons:**
  - An earlier comparison, pre-polish plan 2 (Strang + Milstein in I) against plan 1, agreed at 1.6e-2. It is **stale**, because plan 2's solver changed.
  - The post-polish 1-vs-2 comparison returned `AGREE, BUT THE TWO PLANS ARE ONE MAP` (exit 3). That is why plan 4 was commissioned.
- **What the gate does not establish:** every plan reads the same formulator spec. A mis-transcribed drift or diffusion would pass all of them unanimously, and so would the Kolmogorov surrogate built from the same spec. The external harness is the only check that does not depend on the spec.

## Phase 2b (bias-removal cycle): ran on plan 2, ACCEPTED

At loop exit, the ranker picked `2-strang-milstein` (decided_by sqi, 0.746 vs 0.725), and its block carried `moment_bias_actionable: true`.

- **Before:** `moment_bias_binding: mean`, `moment_bias_frac_tol: 0.2239`, score 10.
- **Change:** the solver replaced the Milstein-in-I noise sub-step with a logit-coordinate Heun step, and re-declared `scheme_family` from `milstein` to `strang-splitting`.
- **After:** `moment_bias_binding: variance`, `moment_bias_frac_tol: 0.0862`, score 10, certified. The mean bias is now about 0.09%.
- **Decision:** accepted on all three conditions. It is still certified, the score did not drop, and the bias fraction fell strictly.

**Consequence:** the rewrite is bit-for-bit plan 1's map. Shipping it collapsed the pool's second certified family, so the conductor re-dispatched the plan-creator for a third scheme (plan 4).
- The certified pre-polish artifacts remain on disk as `plans/2-strang-milstein/solver.certified.py` and `SOLUTION.certified.md`.
- Plan 2's shipped `solver.py` is the polished one; hash `e1651c03…`.

## All plans

| Plan | Scheme (family) | Score | Cert | Provenance | est_err (measured vs surrogate) | Strong order | iter | Outcome |
|---|---|---|---|---|---|---|---|---|
| 1-logit-strang-heun | logit Strang + exact logistic + Heun (strang-splitting) | 10 | yes | surrogate | 7.27e-3 (variance) | 0.999 | 1 | **winner** (tie-break) |
| 2-strang-milstein | after polish, identical to plan 1 (strang-splitting; was milstein) | 10 | yes | surrogate | 7.27e-3 (variance) | 0.999 | 2 | certified; the same map as plan 1 |
| 4-log-milstein | explicit Milstein in log I (milstein) | 9 | no | surrogate | 3.33e-2 (mean) | 1.081 | 1 | not refined (winner already certified); agreement partner |
| 3-logit-implicit-euler | drift-implicit Euler in logit, Newton (implicit) | 7 | no | surrogate | 6.56e-2 (mean, over the 5% gate) | 0.943 | 1 | left unfinished (another plan certified) |

**Why plans 3 and 4 did not certify:**

- **Plan 3:** the mean dt-bias is 6.3%, 1.26× its gate and 130 standard errors. Backward Euler damps the stiff transient from I = 90 too slowly. Dynkin is `unresolved`: the X and X² extrapolations disagree between ladder windows by 79 and 60 standard errors, while exp(−X/10) passes.
- **Plan 4:** it is capped at 9 because Dynkin is `unresolved`. The X and X² limits move between windows by 323 standard errors; exp(−X/10) passes with z = −0.016. All other gates pass. The mean bias is 0.72 of its tolerance, and `moment_bias_actionable: true`.

Every plan reports `resolved: true`. In every plan `mc_se_rel` is at or below `estimated_rel_error`, so none was unmeasured. No `agent_cap` was applied to any plan.

## Verification gaps

- **No closed form.** The reference check is `unavailable`, so the accuracy claim rests on the Kolmogorov surrogate, built from the same spec as the solvers (gate warning `reference [analytic_solution]`).
- **Pool warning (final gate):** `plans/1-logit-strang-heun + plans/2-strang-milstein` are "the same scheme measured twice". The polish cycle created this. The independent family is supplied by plan 4.
- **The live cross-family agreement rests on an uncertified partner** (plan 4 at 9, with Dynkin unresolved), and it passes with a narrow 4.3e-2 / 0.05 margin. The superseded pre-polish Milstein-in-I comparison (1.6e-2) was a stronger agreement, but it no longer describes a solver on disk under a plan's `solver.py`.
- **Path-wise excursion invisible to the `support` gate:** the pre-polish Milstein-in-I solver had one path leave [0, N] mid-run (14 sub-step states) and re-enter before T. The terminal-only `support` gate cannot see this. The shipped schemes (logit) cannot leave (0, N) by construction, and plan 4 counted 0 excursions.
- **`strang-splitting` has no `FAMILY_ORDER_KEY` design order.** The kernel graded the winner's strong order against the one-sided 0.5 floor, not a two-sided band at its design rate of 1.0. The observed 0.999 is consistent with 1.0, but it was not *checked* against it.
- **Weak order:** indeterminate (at the noise floor) on the winner.
- `cross_check_ok`, `functionals_ok` and `terminal_law` are `unavailable`, because the spec declares none of them.
- **No `GUARDRAIL_UNSATISFIED` file.** The final gate exited 0 with warnings only.
