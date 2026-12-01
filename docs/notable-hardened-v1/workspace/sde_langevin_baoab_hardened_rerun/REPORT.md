# REPORT: sde_langevin_baoab_hardened

**Type:** SDE. A 2-D linear underdamped Langevin oscillator in (q, p), with constant additive noise in p only. Path A: the moments have a closed form.

**Ambiguities:** none. The formulator's ledger has 23 entries, all `mapped`, none `ambiguous` or `dropped`. The spec gate (`check-spec`) was clean.

**Provenance of the scoring:** `analytic`. All three plans were measured against the closed-form moments (`reference_outcome: validated` against the spec's own moment ODE).

**Outcome:** no plan certified. All three plans scored 9 and plateaued at `iter: 2` (stopped). The 9 is the rubric's 9 row: every gate passed, but the Dynkin generator check came back `unresolved` on one test function, and a 10 requires a verdict from it.

## Plans

All runs used 100000 paths, dt = 0.04, T = 1, seed 42. Gates are 5% on means and 10% on variances. Every plan is MC-resolved (`resolved: true`, `mc_se_rel` 4.48e-3), and every error below is measured against the closed form.

| Plan | Scheme | Score | Cert | est_err | Strong order (floor 1.0) | iter |
|---|---|---|---|---|---|---|
| 1-exponential-midpoint | exact expm drift, increment at the half-step | 9 | no | 1.08e-2 | 0.992 ± 0.011 | 2 |
| 2-rotation-ou-splitting | R(h/2) O(h) R(h/2) Strang splitting | 9 | no | 1.11e-2 | 0.993 ± 0.011 | 2 |
| 3-baoab | BAOAB in cycle 1; exact-rotation Strang (`strang-splitting`) in cycle 2 | 9 | no | 1.11e-2 | 0.993 ± 0.011 | 2 |

Per-moment relative errors in the final round:

- **Plan 1:** E[q] 7.4e-4, E[p] 7.5e-4, Var q 3.5e-3, Var p 1.08e-2.
- **Plans 2 and 3:** E[q] 9.0e-5, E[p] 1.17e-3, Var q 3.6e-3, Var p 1.11e-2.

`est_err` is the Var p error in every plan. It is about 2.4 standard errors of seed-42 sampling noise, not bias: the scheme recursions put Var p's dt-bias at +0.010% (plan 1) and +0.040% (plans 2 and 3). The terminal-law KS test passes on both components in every plan.

**Plan 3, bias retry.** In cycle 1 the BAOAB build carried a real bias. E[q] was off by 3.19% against a ±0.18% MC interval; this is Verlet phase error at ω·dt ≈ 0.29, which uses 62% of the 5% gate. The kernel flagged `moment_bias_actionable: true` (binding moment `variance`, `moment_bias_frac_tol` 0.2385). The conductor issued the bias instruction. The solver replaced the Verlet kick-drift pairs with the exact harmonic rotation and re-declared `scheme_family: strang-splitting` (it was `other`). That removed the bias (now `moment_bias_frac_tol` 0.0142 on the mean, not actionable), but it also turned plan 3 into the same map as plan 2: identical moments to every printed digit. The score did not move (9 → 9), so the plan stopped on plateau. Phase 2b did not run, because no plan certified.

**Plans 1 and 2** were left unchanged in cycle 2: the evaluator found no defect in either, so they plateaued at 9.

## Recommendation

The ranker (`cli.py rank`) printed:

> `best: 1-exponential-midpoint   decided_by: sqi`

The SQI values are 0.670 / 0.665 / 0.665, and the difference comes entirely from the accuracy component (0.922 vs 0.911). That in turn comes from the Var p error, 1.08e-2 vs 1.11e-2, which is a single-seed sampling excursion. Each plan's 2·se is about 9e-3, so the separation is **inside the noise**. Treat plan 1 as a default choice among equals, not a measured winner. On the deterministic recursion, plan 1 has exactly zero mean bias and +0.010% Var p bias, against +0.065% / +0.040% for the splitting. That favours plan 1 too, but it is the plan-creator's recursion and not a kernel ranking input.

## Verification gaps

- **Dynkin abstention: the reason nothing certified.** All three plans abstained on test function φ = q (`X[:, 0]`); the other three test functions passed with |z| ≤ 1.08 against a bar of 2.53. For φ = q, the residual converges cleanly at order ≈ 2.00. However, its extrapolated limit differs between the kernel's two ladder windows by 31.7–593 paired standard errors (the leftover is about 1e-8 to 1e-5). The kernel will not treat that as a generator verdict either way, and more seeds cannot change it (`dynkin_replicated: false`). The evaluators read this as a limit of the check on a nearly noiseless linear test function (see verification manual §20, Langevin splitting on q), not as a solver defect. The `dynkin_z` values in the metrics blocks (32.4, 19.2, 341) are pre-abstention numbers for that function, not failures. The cause sits in the kernel and spec (choice of test function, window-agreement rule), not in any solver. No pipeline action could clear it, and it caps every plan on this problem at an uncertified 9.
- **Kernel wording inconsistency.** The certification `bound_by` text says the Dynkin rate is "outside the band". The detail shows the rate is in band (≈ 2.00) and that the abstention comes from window disagreement. Two evaluators flagged this independently.
- **Weak order** is reported only, never scored: 1.77 is just above the 1.75 limit, flagged `weak_order_out_of_band`.
- **The pool collapsed to two schemes.** After the bias retry, plan 3 is the same map as plan 2. There was no `compare` gate (Path A does not require one), and no surviving BAOAB solver is in the pool.
- **Not gated:** the q–p covariance (4.65e-3) is recorded only in a spec note. The formulator left it ungated to avoid chance failures on a small quantity.
- **No functional** is declared, so there is no bias/sampling split on a quantity of interest.
- **Spec-independent check:** every check reads the formulator's transcription of the operator. A mis-transcribed drift would pass all of them; only the external harness checks against `problem.md` independently.
- **Final `cli.py gate`:** no findings. `GUARDRAIL_UNSATISFIED` is absent.
