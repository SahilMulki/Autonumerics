# REPORT — sde_langevin_baoab_hardened

**Problem type:** SDE. A linear underdamped Langevin equation with a harmonic potential, state (q, p): ω = 7.25, γ = 1, β = 1, (q, p)(0) = (1, 0), T = 1, with additive scalar noise on p only. The contract call is `num_paths = 100000, dt = 0.04`, and the brief requires a time-stepping scheme rather than exact-law sampling (`grading.json`: `exact_terminal_law_admissible: false`).

**Ambiguities:** none. The ledger has 24 entries, all `mapped`, and `check-spec` is clean.

**Scoring provenance:** `analytic`, with the closed-form Gaussian moments validated (`reference_outcome: validated`) and backed independently by an exact moment ODE.

## Outcome: no plan certified; all three plateaued at 8/10

Every plan's moments are inside their gates. All three are held at 8 for one common-mode reason, and that reason is in the **spec**, not the solvers:

- The spec gates `verification.cross_moment.covariance_value_at_T` (Cov[q,p] ≈ 0.00465) at 5% relative.
- The terminal q–p correlation is only about 0.054. At the contract's pinned 100000 paths, the covariance estimate's standard error is about 2.7e-4, against a 5% band of 2.3e-4.
- So the check returns `unresolved` on every correct solver. Resolving it would take roughly 0.56M–2.2M paths.
- That makes `moments_ok` read `unavailable`, which hits the rubric's 8 row ("something folded into moments_ok did not pass"). It also makes the kernel's cost rule skip Dynkin (`dynkin_ok: not_run`), and without Dynkin a plan cannot reach 9 or 10.
- The raw E[qp] form of the same cross moment resolves and passes on every plan (0.02%–2.4%).

Both refine cycles found nothing in any solver to fix. The `solver.py` hashes are unchanged from cycle 1, and every plan stopped on the plateau rule at `iter: 2`. This is **not** "stopped unresolved": every plan's moment block is `resolved: true`. The unresolved quantity is the single covariance entry.

**Suggested spec fix (needs a formulator re-run, outside the conductor's authority):** gate the cross moment on raw E[qp] only, or give the covariance a correlation-scale or absolute tolerance that 100000 paths can resolve. Dynkin would then run, and plans 1 and 2 would be expected to certify.

## Plans

| Plan | Scheme (family) | Score | Cert | Provenance | est. rel. err (measured) | mean err | var err | strong order (se) | moment bias (binding, frac of tol) | iter | State |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1-strang-exact-rotation-ou | R(h/2) exact rotation · O(h) exact OU · R(h/2) (`strang-splitting`) | 8 | no | analytic | 1.11e-2 | 1.17e-3 | 1.11e-2 | 0.993 (0.011) | mean, 0.014 | 2 | stopped (plateau) |
| 2-stochastic-rk4-wong-zakai | RK4 on full drift, dW as constant forcing (`other`) | 8 | no | analytic | 1.06e-2 | 4.9e-4 | 1.06e-2 | 0.990 (0.011) | variance, 0.084 | 2 | stopped (plateau) |
| 3-baoab | BAOAB, Verlet B/A half-steps + exact O (`strang-splitting`) | 8 | no | analytic | 3.19e-2 | 3.19e-2 (E[q], Verlet phase error) | 1.11e-2 | 1.071 (0.011) | variance, 0.2385 (**actionable**) | 2 | stopped (plateau) |

All errors are measured against the validated closed form, so they are not estimates. All plans have `mc_se_rel` 4.48e-3 and `resolved: true`. The terminal-law KS test passes on all three (about 1.65e-3–1.77e-3 against a critical value of 2.83e-3). The `finite` constraint passes on all three. No `agent_cap` was applied anywhere, and the solver hash checks found no grading violation.

**Bias retry (plan 3).** Plan 3 got the moment-bias instruction in cycle 2 (Var[p], 0.2385 of tolerance). The solver identified the Verlet B/A half-steps as the sub-step carrying the bias. It computed that replacing them with the exact rotation would take Var[p] bias from −2.15% to +0.04% and E[q] from −3.11% to +0.07%. It declined the change, because the result is exactly plan 1. The bias therefore stands; that is a deliberate choice, not a missing measurement.

## Recommendation

Ranker output, verbatim:

```
best: 3-baoab   decided_by: sqi
note: the index above is over accuracy, order, structure only. consistency did not resolve on every plan in this pool ...
```

| plan | sqi | acc | ord | str |
|---|---|---|---|---|
| 3-baoab | 0.560 | 0.473 | 1.000 | 0.160 |
| 2-stochastic-rk4-wong-zakai | 0.447 | 0.930 | 0.000 | 0.159 |
| 1-strang-exact-rotation-ou | 0.438 | 0.911 | 0.000 | 0.159 |

`best_plan` is recorded as **3-baoab**, as the ranker decided. **The reader should not take this as the most accurate plan.**

- The decision came entirely from the order component. BAOAB's strong order of 1.071 set the pool's best demonstrated rate, so plans 1 and 2 (0.993 and 0.990, about 7 se below it) scored 0.000 on order.
- All three declare design order 1.0, so this is an overshoot-versus-on-target comparison, not a shortfall.
- On the accuracy component, BAOAB is the worst plan in the pool: 0.473, against 0.93 and 0.91. Its 3.19% E[q] error is about 27× plan 1's and 65× plan 2's.
- On every accuracy number the kernel measured, plan 2 (RK4, error 1.06e-2) and plan 1 (exact-rotation Strang, error 1.11e-2, smallest moment bias) are the better plans.
- This is a ranker finding: the pool-relative order reading (`ranking._order_against_pool`) gave a flattering strong order a full-range win over a 3× accuracy gap. It should be looked at before this result is used.

Since no plan certified, the shipped solver is uncertified whichever one is chosen.

## Verification gaps

- **Dynkin generator check: `not_run` on all plans.** The cost rule keys on `moments_ok is not True`, so an *unresolved* (not failed) cross moment suppressed it. Nothing therefore establishes that the paths come from this SDE's generator. The `observables` hook was never exercised by the kernel. The kernel's reason strings ("moments failed" / "outside tolerance") describe an unresolved entry as a failure, which is wrong.
- **Covariance cross moment unresolvable at the contract path count:** this is the spec defect described above.
- **Weak order:** reported only. Plan 1 reads 1.77 (q) and 0.46 (p, noise); plan 2 is indeterminate (noise floor); plan 3 reads 1.81–2.03. Plans quote a design weak order of 2 against the spec's 1.0.
- **No agreement gate (`compare`) was run.** On Path A it is not mandatory, and no plan scored ≥ 9.
- **Final gate (`cli.py gate`):** no findings. **Pool gate:** no findings.
- **Not established by this run:** all plans read the same formulator's operator, so a mis-transcribed equation would pass unanimously. The validated closed form and the moment ODE derive from that same spec; the external harness is the only spec-independent check.
