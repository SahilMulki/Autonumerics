# REPORT — sde_shock_cascade_call

**Problem type:** SDE, GBM (mu = 0.03, sigma = 0.20, X_0 = 1, T = 1) with five mean-one multiplicative shocks on fixed dates. The graded state is (log X(1), C(1)), and the graded functional is the hinge (C ≥ 1.2)·(X − 1.15)⁺. Path A: the moments have a closed form.

**Scoring provenance: `analytic`, on all three plans.** Every plan was certified 10/10 against closed-form terminal moments (`reference_outcome: validated` via `verification.moment_ode`). The hinge has no closed form. The kernel's `functional_rel_error` combines the ladder bias with the solver's reported standard error; it does **not** compare against `verification.functional_reference` (0.6948367, the formulator's deterministic quadrature). The evaluators compared against that reference by hand. The results are in the table below.

## Ambiguities (where the solved problem may differ from the stated one)

- **R30**: "`terminal_paths`: 2-D numpy array of shape `(num_paths, 2)` — the 2 state components (X, Y) at time T, in that column order". The problem body says the columns are (log X, C), while the contract calls them generically "(X, Y)". The formulator encoded (log X(1), C(1)).
- **R42**: "A value that is identical at both counts is a constant, not an estimate, and fails." No `evaluation_thresholds` key implements this two-count rule. It is recorded verbatim in `solver_contract.two_count_check`, and **the kernel does not enforce it**. All three plans satisfy it by their own numbers (table below).

## Plans

| plan | scheme_family | score | cert | provenance | est_rel_err (moments, measured) | observed order (log X) | hinge @1e6 | hinge `functional_rel_error` (bias / SE) | limited by | iter |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-exact-lognormal-full-conditional-cv | exact-transition | 10 | yes | analytic | 4.804e-03 | n/a (exact step; ladder at roundoff) | 0.6948364070 | **5.2e-07** (0 / 5.2e-07) | sampling | 1 |
| 2-milstein-lattice-z4-conditional-cv | milstein | 10 | yes | analytic | 4.678e-03 | 0.9948 (expected 1.0) | 0.694835814 | **3.7e-07** (3.3e-07 / 4.1e-08) | bias (M = 4 substeps) | 1 |
| 3-euler-maruyama-pathwise-cv | euler-maruyama | 10 | yes | analytic | 4.808e-03 | 0.5019 (expected 0.5) | 0.694564 | **1.19e-03** (3.8e-05 / 1.15e-03) | sampling | 1 |

- **Gates and checks:** `functional_rel_tol` is 0.12. All moment errors are inside MC noise (2% mean gate, 6% variance gate). All plans show `resolved: true` with `mc_se_rel` ≈ 2.67e-3. Dynkin z ≈ 1.71 / −0.07 / 1.68 against a bar of 2.43 on all three. The `finite` constraint holds and `invariants_ok: true`.
- **Distance from the reference (0.6948367):** plan 1 is −6e-7 relative, plan 2 is −1.3e-6 (consistent with its M = 4 Milstein bias), and plan 3 is −3.9e-4 (0.3 of its own SE).
- **Two-count rule, from the plans' own 1e6 / 250k runs:** plan 1 differs by 2.2e-7 relative (≈0.4 combined SE), plan 2 by 7.6e-9 absolute (z = 0.24), and plan 3 by 2.8e-5 absolute (0.03 combined SE). All three differ and agree within noise. Plans 1 and 2 differ only at the 1e-7 to 1e-8 level. A harness that treats a sub-1e-6 relative difference as "identical" would read them as constants. Plan 3 has no such risk.
- **Order on C:** `orders_ok: unresolved` on every plan. C is declared in `exact_sampling_components: 1` and draws its own shock randomness, so its pathwise CRN differences are exactly zero and the estimator abstains. This is an abstention, not a pass. Order evidence rests on column 0 (log X) only.

## Recommendation

The ranker (`cli.py rank`):

```
best: 3-euler-maruyama-pathwise-cv   decided_by: sqi
note: the index above is over accuracy, structure, consistency only. order did not resolve on every plan in this pool ...
```

**Shipped: `3-euler-maruyama-pathwise-cv`, per the ranker.** The pool is effectively a tie on the index, and the ranker did not choose on accuracy:

- **The indices are identical to three decimals.** All three are 0.892. The only separation is the residual-slope component, 0.298 against 0.297, which is in the fourth decimal.
- **The accuracy component is saturated.** It reads 1.000 for all three, so it cannot separate a hinge error of 5.2e-7 (plan 1) or 3.7e-7 (plan 2) from 1.19e-3 (plan 3). That gap is about 3,000×, on the quantity the problem is scored on.
- **The ranker shipped the least accurate of three certified plans.** All three are 10/10 and roughly 100× or more inside the 12% gate, so the choice does not threaten certification. But on accuracy it is the wrong one. By the measured numbers, plan 1 (exact transition, no discretisation bias, SE 1.8e-7) is the most accurate on the graded functional, followed by plan 2. Per protocol the conductor does not re-rank by hand. Treat this as a ranker finding: the accuracy component clips at "a third of the achievable headroom" and then hands the decision to a 0.001 residual-slope difference.

Phase 2b (winner bias cycle) did not fire. The winner's block carries no `moment_bias_actionable: true`. Plan 1's is `false` with `moment_bias_frac_tol` 5.8e-15.

No plan was stopped or left unfinished. All three certified on their first cycle.

## Verification gaps

- **The hinge is never graded against a reference by the kernel.** `functional_rel_error` combines the ladder bias with the solver's self-reported SE. `verification.functional_reference` (0.6948367) is documentation only. The reference comparisons above were made by the evaluators by hand.
- **The two-count rule (R42) is not enforced by the kernel**, as noted above.
- **`invariants_not_reported: ['unit_mean_shocks']`** on all plans. E[exp C] = 1 was recorded as an ungated note with no `expr`, so the property was not checked by the kernel. The formulator deliberately left it ungated because exp(C) has a per-path SD of about 8.7. Shock normalisation is covered indirectly by the exact E[C] / Var[C] checks.
- **Dynkin tests only the continuous part.** All test functions depend on log X − C, which the shocks leave unchanged. The shocks' correctness rests on the exact C moments, the finite constraint and the hinge.
- **Order on C is unresolved.** C is exactly sampled and the estimator abstained.
- **No agreement gate was run.** This is Path A, so it is not required. The three plans' hinges do agree with each other and with the independent quadrature reference, and they come from three different scheme families (exact-transition, milstein, euler-maruyama).
- **Final `cli.py gate` (exit 0), one warning:** `state_clip` on `2-milstein-lattice-z4-conditional-cv/solver.py` line 132 (`x = np.clip(x, -1.0, 1.0)`). On inspection this clips the **Chebyshev table coordinate** to [−1, 1] inside the tensor-table evaluator (`_eval_piece`), not the SDE state, so it is a false positive for the §21 state-clip rule. It is recorded here as the gate requires.
- **Shared formulator dependency.** All plans read the same formulator's operator, so a mis-transcribed equation would pass unanimously. The harness is the only spec-independent check. In partial mitigation, the formulator reported that its trigger probability (0.0523) matches the statement's "about 5.2%".
