# REPORT — sde_aitsahalia_rate_hardened

**Problem:** SDE, scalar Aït-Sahalia short-rate model, `dX = (2/X − 3 + 4X − 7X²) dt + √2·X^1.5 dW`, X₀ = 1, T = 0.1, contract dt = 0.02 (5 steps). Graded on E[X(T)] (rel. err < 1%) and Var[X(T)] (ddof=1, rel. err < 2%), with strict positivity and finiteness as hard gates. A stepping scheme is required, so sampling an exact law is not allowed.

**Path B** (no closed form). **Ambiguities:** none; the requirements ledger has 19 entries, all `mapped`, none `ambiguous` or `dropped`.

## Provenance of the scoring

All three plans scored **10 / certified, provenance `surrogate`**. The reference is a Kolmogorov backward solve on [0.05, 10], with payoffs x and x². It gives mean 0.7488676 and variance 0.0493645. The moment ODE does not close, so it was not used, and no stationary density was declared because T = 0.1 is transient. The Kolmogorov truncation guard passed, with widening shifts of about 1.4e-6. A 10 on this path is a weaker claim than a 10 against a closed form. It rests on the surrogate and on the Dynkin check, and the Dynkin generator is built from the spec's own drift and diffusion. A drift mis-transcribed from `problem.md` would pass both checks. The formulator's separate fine-step Monte Carlo run (400k paths, dt = 2.5e-5) agrees with the surrogate (mean 0.74876 ± 0.00035). Plan 2's ladder extrapolated to dt → 0 also matches it.

## Plans

| plan | scheme | iter | score | cert | est. rel. err (measured, MC-resolved) | strong order | solve_s |
|---|---|---|---|---|---|---|---|
| 1-lamperti-trapezoidal | Y = 2/(σ√X) gives additive noise; trapezoidal (θ=½) drift-implicit root solve | 1 | 10 | yes | 5.645e-03 | 0.988 ± 0.012 | 7.53 |
| 2-drift-implicit-milstein | X-coordinate Milstein with a weak-2 cross term and a trapezoidal drift-implicit solve | 2 | 10 | yes | 1.32e-02 | 1.009 ± 0.013 | 1.34 |
| 3-lamperti-backward-euler | same as plan 1 after refinement (the name is stale) | 2 | 10 | yes | 5.379e-03 | 0.988 ± 0.012 | 6.11 |

- **Plan 1** needed only one cycle. Mean error is 0.026%, variance error 0.56%, Dynkin z 1.04 against a bar of 2.43, and `moment_bias_actionable` is false.
- **Plan 2** first scored 9 and was not certified. It used backward Euler for the drift and missed the mean gate at 1.89% against 1%. It then took the bias retry, moving to a trapezoidal drift plus the weak-2 cross term. It is now 10, certified. The binding moment is the variance, with a bias of 0.46 of its tolerance (`moment_bias_actionable: true`, but the plan is already certified). Mean error is 0.019% and variance error 1.32% against the 2% gate, so it has the least margin of the three. The variance interval reaches 1.32% + 0.82% ≈ 2.1%, which touches the gate.
- **Plan 3** first scored 9 and was not certified. It was the backward-Euler control: variance error −8.3% against 2%, mean error 1.0023% against 1%. The bias retry raised it to trapezoidal, so it is now the same scheme as plan 1. Its slug and the stale text in its `SOLUTION.md` (the "expected to miss the variance gate, it is the control" table and "Not yet re-evaluated") describe the old scheme.

## Best plan

`cli.py rank` result: **3-lamperti-backward-euler**, `decided_by: sqi`. SQI is 0.725 for plan 3, 0.722 for plan 1 and 0.652 for plan 2.

**The ranker's pick is a default, not a measurement.** Plans 1 and 3 are the same scheme (final gate: "same scheme measured twice"), and their SQI differs by 0.003. A reader should treat them as interchangeable. Plan 1 carries the accurate name, `lamperti-trapezoidal`, and the plan 3 slug is misleading.

On the winner (plan 3), mean error is 0.0227% against 1% and variance error 0.538% against 2%. Both are resolved, with a relative CI width of 0.706% against a 1.0% bar at 700,000 paths. No gated functional is declared, so these moment errors are the accuracy claim.

## Agreement gate (Path B)

- The first comparison, plan 1 against plan 2 (implicit vs milstein), **disagreed** by 1.779e-02 against a tolerance of 0.01. The cause was plan 2's measured mean bias, and I capped both plans at 8 until it was resolved. That comparison is stale. Plan 2's solver changed, and the cap does not apply to the current files.
- Last comparisons, run on the current solver hashes:
  - plan 1 vs plan 2: **AGREE**, 1.109e-03 on independent seeds and 7.468e-03 on the shared seed, against tolerance 0.01. The shared-seed difference is not roundoff, so these are different maps: a Lamperti-coordinate step against an X-coordinate Milstein step.
  - plan 1 vs plan 3: **AGREE**, 5.774e-03 on independent seeds and 2.649e-04 on the shared seed, against tolerance 0.02. These are effectively one scheme, so this agreement is a tautology and not evidence.
- **The pool is single-family** (`single_family_pool: true`). After the refine cycles all three plans declare `scheme_family: implicit`. Plan 2 was re-declared from `milstein` to `implicit` after its change. So the second circularity break that two different families would earn could not be earned. The only independent check is plan 2's agreement, which is a different coordinate and noise treatment but the same family label. The plan-creator was not re-dispatched for a third family.
- Both plans read the same formulator operator, so a mis-transcribed equation would pass unanimously. The benchmark harness is the only spec-independent check.

## Verification gaps

Final `cli.py gate`: exit 0, with three warnings.
- **Reference check unavailable.** No analytic moments are claimed, so Tier A rests on provenance. This is expected for Path B.
- **Same scheme measured twice**, for plans 1 and 3. The pool is two schemes wearing three plans.
- **`state_clip` warning on plan 1's `solver.py`**: "Y = minimum(... Y ...) at line 51". The evaluators' source audits found no clip modifying the state in plans 1 and 3, and plan 1's audit said the final finiteness and positivity check only detects defects and does not clamp. I did not investigate the flagged line. Positivity holds by construction through the unique-positive-root property, and the gated positivity constraint passed with 0 negative terminal states. The warning is still recorded.

Checks that did not run or did not resolve:
- The weak order was indeterminate on plans 1 and 3, because the usable test functions sit at the noise floor. It is not scored on, and it neither supports nor contradicts the claimed weak order 2.
- The strong order reads about 1.0 against the spec's floor of 0.5. This is flagged as an overshoot and not scored on.
- The accuracy seed study did not run (`accuracy_seeds` is 0).
- Cross-plan agreement was `unavailable` in the kernel's own scoring for plan 2, because the comparison on record at that time was stale.
- No gated functional, cross-check or terminal law is declared, so those checks are `unavailable`. They do not count against any plan.
- Dynkin passed on all three, unreplicated on plans 1, 3 and 2 because none was marginal. Plan 2's earlier backward-Euler version was marginal and was replicated, with a median z of 2.16 against a bar of 2.43.
- The formulator warned that the Dynkin ladder might exceed the kernel's memory cap (about 224 MB of increments). It did not: Dynkin returned a verdict on all three plans.
- No `agent_cap` was applied to any plan, and `resolved` is true on all three.

## Notes for the pipeline, not for the problem

- Plan 3's first score of 9 with `certified: false` came from the "no surrogate" rubric row, which does not test `moments_ok`. This was seen on the earlier backward-Euler run. The ranker would have read the 9 over an uncertified plan had it come to that. Plan 3's current 10 is a clean certification and is not affected.
- **Phase 2b was a no-op.** The winner's `moment_bias_actionable` is false (mean bias 0.0381 of its tolerance), so no polish cycle ran and nothing was reverted. Plan 2 is the only plan carrying an actionable bias (variance, 0.4607 of tolerance), and it is not the winner.
