# REPORT — sde_three_halves_vol_hardened

**Problem type:** SDE. The problem is the scalar 3/2-volatility model, with multiplicative noise and a superlinear drift and diffusion. It is on **Path B**: there is no closed form for the moments of V that the kernel can validate. The graded quantities are the two functionals `inv_var_mean` (E[1/V_T], 5% gate) and `inv_var_variance` (Var[1/V_T], 10% gate).

**Outcome: no plan certified.** All three plans finished at kernel score 9, with provenance **`manufactured_partial`**. That provenance means one circularity break: the D1 operator check against a validated operator. No Tier-A or surrogate reference was available.
- The agreement gate disagreed in the moment space of V, so every plan carries **`agreement_cap: 8`**. The effective score is 8 for each plan.
- The ranker ships **3-trapezoidal-milstein** (now `scheme_family: implicit`), with `decided_by: sqi`.

## Ambiguities (where the solved problem may differ from the statement)

- **R19.** The statement: "A discretised time-stepping scheme is required … sampling it directly is not what this problem measures: declare the scheme you step with, and step with it."
  - The formulator excluded exact non-central chi-squared sampling.
  - It read the requirement as allowing a discretised scheme on the transformed variable (U = 1/V, a CIR process, or its Lamperti coordinate) that consumes the supplied increments.
  - All three plans step a transformed variable, not V itself.
- **R23.** The statement: "They must differ … and they must agree to within the sampling noise the two counts imply."
  - Both path counts are carried in the spec: `num_paths` 50000 and `graded_num_paths` 200000.
  - No threshold key exists for the differ-and-agree check, so it is recorded only in `implementation_notes`.
- **R24.** The statement: "must each be within their own relative tolerance of the reference value."
  - `problem.md` does not give the reference value. The formulator derived it: E[1/V_T] = 11.622786285052442 and Var[1/V_T] = 45.23510647598556, from the CIR closed form.
  - These values are recorded in `verification.functional_reference` as documentation only. **The kernel does not read them.** It graded the functionals by self-convergence down the dt ladder.

## Provenance of the scoring

`manufactured_partial` applies to every plan. The moment ODE, Kolmogorov and stationary-density routes were all unavailable, each declined on purpose by the formulator:
- The moments of V do not close.
- E[V_T^4] is infinite (tail index 2.62), so Var[V] is not Monte Carlo resolvable.

The score therefore rests on these checks:
- self-convergence of the functionals,
- the strong-order study,
- the Dynkin generator check,
- the positivity and finiteness constraints,
- one D1 circularity break.

A second break, from a cross-family agreement, was not earned (see the agreement gate below). **No plan's accuracy was measured against an exact value inside the kernel.**

## Plans

| plan | scheme (family) | score (eff.) | provenance | `inv_var_variance` err / tol | bias / se | observed strong order | iter | final state |
|---|---|---|---|---|---|---|---|---|
| **3-trapezoidal-milstein** | drift-implicit trapezoid in Lamperti coordinate Y = 1/√V, closed-form positive root (`implicit`; was `milstein` until round 2) | 9 (8) | manufactured_partial | 8.39e-3 / 0.10 | 7.6e-5 / 8.31e-3 (sampling) | 0.858 ± 0.058 | 3 | stopped unresolved |
| 2-quadratic-exponential-crn | Andersen QE on U = 1/V from the supplied dW, with an exponential lower-tail continuation from round 2 (`quadratic-exponential`) | 9 (8) | manufactured_partial | 8.29e-3 / 0.10 | 3.6e-5 / 8.26e-3 (sampling) | 0.868 ± 0.070 | 3 | stopped unresolved |
| 1-lamperti-strang | Strang splitting: exact drift half-flows around a constant-noise shift in Y = 1/√V (`other`) | 9 (8) | manufactured_partial | 1.12e-2 / 0.10 | 2.8e-3 / 8.34e-3 (both) | 0.904 ± 0.039 | 3 | stopped unresolved |

- `estimated_rel_error` is a state-moment proxy on V, not the answer's error. The values are 7.47e-3 (plan 3), 1.19e-2 (plan 2) and 2.29e-3 (plan 1).
- **All three record `resolved: false`.** For each plan, `mc_se_rel` is larger than its own `estimated_rel_error`: 0.0766, 0.0987 and 0.0191. **Their V-moment accuracy is unmeasured at the path count run, not good.**
  - The kernel's reason is "no reference variance to resolve against". This concerns V's heavy-tailed variance, not the graded functionals.
- `inv_var_mean` is clean on the ladder for all three plans: at most 4e-5 against the 0.05 gate.
- No plan has an `agent_cap`. Dynkin passes for all three (winner: z = 0.375 against a bar of 2.43). Constraints hold for all three: finite and strictly positive, with no clipping.
- As a side check against the formulator's documentation-only exact values (these were not scored), the winner reads +0.15% / +0.61% at 200k paths and +0.27% / +0.19% at 50k paths.

### Cycle history

**Round 1.** All three plans scored 9.
- Plan 3 (then Milstein in U) had a −4% bias in `inv_var_variance`.
- The agreement gate found plan 3 disagreeing with plans 1 and 2 on that functional (3.7σ and 4.1σ), so all three were capped at 8.

**Round 2 (bias retry from `moment_bias_actionable`).**
- **Plan 3** moved the noise to the Lamperti coordinate. The variance bias went from about −4% to +0.6%, and the family was re-declared `milstein` → `implicit`.
- **Plan 2** replaced the quadratic fold. That fold had given V an infinite mean (sample Var V was 20.9). After the change, V's mean bias fell from 1.84× to 0.52× its tolerance.
- **Plan 1** changed nothing. Its closing exact half-flow floors U at about 0.94, which truncates V's upper tail. Every alternative ordering pushed a graded functional outside its gate (+17% or −16%).

**Round 3 (unresolved retry; `functional_limited_by` was sampling for plans 2 and 3 and both for plan 1).**
- All three solvers declined to change anything. The problem contract fixes `num_paths`, and `functional_se_rel` was already about 12× inside the gate. The `resolved: false` refers to V's variance, which has infinite fourth moment.
- Every `solver.py` hash was identical to the scored file. The conductor therefore did not re-dispatch evaluators: the kernel result for those exact files already stood.
- All three plans were marked **stopped unresolved**, not plateaued. More paths were not run, so "nobody found out" whether V's moments agree.

## Best plan

**3-trapezoidal-milstein** (the directory name is historical; the scheme is `implicit`, drift-implicit trapezoid in Y = 1/√V). The ranker printed:

```
best: 3-trapezoidal-milstein   decided_by: sqi
```

The SQI values are 0.803, 0.786 and 0.779. The pool is close:
- Plan 2 has marginally higher accuracy headroom (0.541 against 0.538).
- Plan 3 wins on residual slope (0.846 against 0.685).

All three agree on both graded functionals within 0.16–0.30σ. The choice among them is a weak quality ordering, not a resolved accuracy difference. The ranker used the uncapped score of 9; since all three carry the same cap of 8, the order is the same either way.

**Graded functional for the winner:** `inv_var_variance` `functional_rel_error` = 8.39e-3 against `functional_rel_tol` = 0.10.
- The bias term `functional_bias_rel` is 7.57e-5. The sampling term `functional_se_rel` is 8.31e-3, so sampling is the limit.
- No `exact_sampling_components` were declared, so the dt-bias ladder ran rather than abstained.

## Agreement gate (Path B)

These are the live comparisons, at the round-2 solver hashes, which are the final hashes. Each ran at `num_paths` = 50000 and `dt` = 0.025.

| pair | families | verdict | V moment space | graded functional |
|---|---|---|---|---|
| 1 vs 2 | other / quadratic-exponential | **DISAGREE** (exit 2) | 0.662 indep / 0.705 shared vs tol 0.1 | `inv_var_variance` 3.6e-3 rel = 0.30σ (agree) |
| 1 vs 3 | other / implicit | **DISAGREE** (exit 2) | 0.471 / 0.537 vs tol 0.1 | `inv_var_mean` 5.8e-4 rel = 0.16σ (agree) |
| 2 vs 3 | quadratic-exponential / implicit | **INCONCLUSIVE** (exit 3) | 0.255 / 0.186 vs tol 0.1 | `inv_var_variance` 2.6e-3 rel = 0.22σ (agree) |

- **The gate decides on the moments of V, and the graded quantities are moments of 1/V.** On the graded functionals the three families agree to within sampling noise.
- On V, plan 1's truncated tail causes the disagreements. The inconclusive 2-vs-3 result comes from V's infinite fourth moment: its sample variance does not settle at any feasible path count.
- So the second circularity break could not be earned on this problem as the gate is currently built. **This is a verification gap, not evidence that a plan is wrong.**
- Both plans in every pair read the same formulator operator, so a mis-transcribed equation would pass unanimously. The harness is the only check independent of the spec.

## Plans that did not certify

None of the plans certified. All three stopped unresolved at iter 3 with effective score 8 (raw 9). The ceiling was the evidence path, not a solver defect: one circularity break and no readable reference. No plan reached max_iter.

## Verification gaps

1. **The kernel cannot read a reference for a declared functional.** The exact CIR values for E[1/V_T] and Var[1/V_T] exist and are recorded in the spec, but `functionals` takes only `{rel_tol, gate}`. This caps every plan at 9 (`manufactured_partial`).
   - Plan 2's evaluator pointed out that the kernel's `martingale` invariant takes a per-path `expr` plus a `reference_value_at_T`. It could carry both 1/V references. This was not tried.
2. **The agreement gate compares V moments, not the graded functionals.** V has infinite E[V^4], so the comparison cannot settle, and it capped all plans at 8 even though the functionals agree to within 0.30σ.
3. **`resolved: false` on all three plans** (V-moment MC standard error 8–10× the estimated error). V's accuracy is unmeasured. The round-3 retry could not raise `num_paths`, because the contract fixes it.
4. **Plan 1 truncates V's upper tail.** Its Var V is 0.0122, against an exact value of about 0.0253 and 0.021 for the winner. The graded 1/V moments are unaffected.
5. **Plan 2's tail parameter `DELTA = 0.6` was tuned offline** against draws from the exact law. Its agreement on V's moments is therefore not independent evidence. The graded functionals are unaffected.
6. **`moment_bias_actionable: true` on the winner** binds V's mean at a fraction of 0.2164 of its tolerance. It is reporting-only. Phase 2b did not run, because no plan certified.
7. **Final `cli.py gate`:** one warning, `reference [analytic_solution]: reference check unavailable: no analytic moments claimed`. There were no error-severity findings, no pool findings, and no `GUARDRAIL_UNSATISFIED` file.
8. **Round-3 evaluations were not re-run**, because the solver hashes were unchanged. The metrics blocks on disk belong to the exact files on disk (`solver_sha256` matches).
