# REPORT — sde_merton_jump_call_hardened

**Type:** SDE, the Merton jump-diffusion (scalar, multiplicative noise, compound-Poisson lognormal jumps). The graded quantity is the European call price `e^{-rT} E[(X_T − K)^+]` with K = 100 and T = 0.25. **Path A.**

**Winner:** `2-weak-order2-taylor-antithetic`. Score 10, **certified**, provenance **`analytic`**.

## Provenance of the scoring

The winner was measured against closed forms:
- **Moments:** the exact first two moments, `E[X_T] = 101.2578` and `Var[X_T] = 147.947`. The kernel's `reference_outcome` is `validated`.
- **Price:** the Merton (1976) series value, 4.3912456892, enforced by a gated martingale invariant on the discounted payoff with a 1% tolerance. The formulator cross-checked this value with an independent 4-million-path Monte Carlo, which gave 4.3934 ± 0.0028.

This is a Tier-A 10, not a self-convergence one.

## Ambiguities (where the solved problem may differ from the stated one)

- **R14:** *"and then again with `num_paths=100000`, everything else unchanged"*. No spec field can represent a second graded call. The spec records `graded_num_paths = 400000`, and the two-count rule is written only in `implementation_notes`. The kernel does not enforce it.
- **R22:** *"this problem has no terminal-moment formula, so the quantity of interest below is the whole grade"*. `call_price` is carried as the gated functional. The formulator found that the first two moments do close exactly, and declared them as supporting Tier-A evidence (`has_analytic_solution: true`). That adds checks a correct solver passes. If the sentence was meant to forbid moment checks, the kernel score leans on evidence the problem did not intend, though the price gate still binds.
- **R27:** *"They must differ … and they must agree to within the sampling noise the two counts imply"*. This is a harness-side test with no kernel field. All three solvers report a fresh estimate at each count. Each solver's own run showed the two prices differing and agreeing within sampling noise, but the kernel did not verify this.

## Plans

All three plans certified on the first cycle (iter 1). The loop exited on the winner rule, with no refine cycles.

| plan | scheme (`scheme_family`) | score | provenance | call_price rel. err (measured) | bias / sampling | state rel. err | strong order (design) | Dynkin z |
|---|---|---|---|---|---|---|---|---|
| **2-weak-order2-taylor-antithetic** | weak order-2 Itô–Taylor + antithetic (`milstein`) | **10** | analytic | **1.247e-03** | 1.5e-08 / 1.247e-03 | 4.302e-03 | 0.973 ± 0.005 (1.0) | 0.90 |
| 1-milstein-control-variate | Milstein + control variate on X_T (`milstein`) | 10 | analytic | 1.691e-03 | 2.15e-04 / 1.475e-03 | 6.784e-03 | 0.997 ± 0.001 (1.0) | 0.70 |
| 3-euler-maruyama | plain Euler–Maruyama (`euler-maruyama`) | 10 | analytic | 2.130e-03 | 1.50e-04 / 1.98e-03 | 5.464e-03 | 0.493 ± 0.005 (0.5) | 0.93 |

- **How the plans were measured:** every plan is `resolved: true` (`mc_se_rel` ≈ 6.8e-03, below the 5e-02 bar) and `functional_limited_by: sampling`. The errors are measured, not estimated. No plan's `mc_se_rel` exceeds its state `estimated_rel_error` by enough to call it unmeasured. Every plan had a Dynkin bar of 2.28.
- **Jumps:** in all three plans, jumps are drawn in continuous time from a separate seeded stream and bucketed into steps. Every rung of the `dt` ladder therefore sees the same jumps, and the strong-order readings sit at the design rates.
- **Caps:** no `agent_cap` on any plan.

## Recommendation

The ranker reported:

> `best: 2-weak-order2-taylor-antithetic   decided_by: sqi`

The winner has the smallest error on the graded price: 1.247e-03 against the 1e-02 gate, which is about 8× headroom. That error is entirely sampling, because the measured `dt` bias is 1.5e-08. Its antithetic pairing reduced the price standard error about 37% against iid on the same paths.

The SQI margin over plan 1 is small: 0.571 against 0.556. That gap comes mostly from the accuracy component, 0.452 against 0.386. All three prices are within their own standard errors of the reference, so the ordering among them is a sampling-level distinction, not a large quality gap.

**Graded functional (winner):** `call_price`, `functional_rel_error` 1.247e-03 against `functional_rel_tol` 1.0e-02. The split is `functional_bias_rel` 1.519e-08 and `functional_se_rel` 1.247e-03. The kernel price is 4.39693 against the reference 4.39125.

**Phase 2b (bias-removal cycle):** not run. The winner's metrics carry no `moment_bias_actionable` flag, so there was no measured removable bias to act on.

## Verification gaps

- **Dynkin cannot tell this process from a moment-matched GBM.** The kernel's Dynkin check has no jump term. The formulator used an effective-diffusion generator that matches the true jump generator only on `X` and `X²`, so Dynkin was restricted to those two test functions. A GBM matched to these moments prices at 5.389, 23% high, and would pass Dynkin. The **gated price invariant** is what excludes it: in the formulator's test, that imposter scored 3. The jump law itself is checked only through the price and the second moment.
- **Kernel gap the formulator found:** `functionals.call_price` on its own only checks that the price is stable across `dt` levels. It never compares the price against the reference. The 1% price tolerance is enforced only because the formulator also wrote it as a gated `martingale` invariant. Other price-graded problems need the same construction.
- **Two-count rule (R14/R27):** this is not kernel-enforced and is left to the harness.
- **Weak order of the winner:** the plan claims weak order 2. The kernel found it indeterminate at the noise floor, so it is not demonstrated. This does not affect the score: the spec declares weak order 1, and the `dt` bias is far below tolerance.
- **Checks that read `unavailable` on all plans:** `cross_check_ok`, `surrogate_ok`, `terminal_law_ok`, `cross_moment_ok` and `cross_plan_agreement`. These are expected on Path A with no declared terminal law. There is no `terminal_law` because the terminal law is a Poisson mixture of lognormals, and the problem requires a time-stepping scheme (`exact_terminal_law_admissible: false`).
- **`invariants_not_reported`:** no entry on any plan.
- **Pool:** two of the three plans declare `scheme_family: milstein`. They are different steps: a weak order-2 Taylor step against a plain Milstein step, with strong orders 0.973 and 0.997. The pool gate raised no duplicate-scheme warning.
- **Final gate:** `cli.py gate` returned exit 0 with no findings. There is no `GUARDRAIL_UNSATISFIED` file.
