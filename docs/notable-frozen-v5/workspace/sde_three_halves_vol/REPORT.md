# sde_three_halves_vol — REPORT

**Type:** SDE, 3/2 stochastic volatility (scalar, multiplicative noise), **Path B** (no closed form for V). Graded quantities are moments of 1/V.

## Ambiguities
- **R10** — "Both are known exactly." problem.md gives no values. The formulator derived them (1/V is CIR): E[1/V_T] = 11.622786285052442, Var[1/V_T] = 45.23510647598556, cross-checked three ways. The spec has no field for a transformed-state reference, so they are enforced only through two gated `martingale` invariants (1/X, 1/X²). The formulator was unsure whether `martingale.tol` is read as absolute.

## Provenance of the scoring
**No plan certified.** All three plans score 9 with provenance `manufactured_partial` (one circularity break: the Dynkin check against a validated operator). The exact reciprocal moments reach the kernel only via the martingale invariants, so a 10 was not reachable. The formulator and evaluators attribute this to a spec/kernel limitation, not to the solvers. No `agent_cap` was applied to any plan.

## Plans (all stopped at iter 2, plateaued at 9)
| plan | scheme (family) | score | functional_rel_error (tol 0.10) | limited by | strong order |
|---|---|---|---|---|---|
| 3-log-implicit-euler | implicit-drift Euler in log V, plus Dynkin-martingale control variates | 9 (agreement cap 8) | 2.75e-03 | sampling (bias 3.8e-4, SE 2.4e-3) | 0.458 ± 0.029 |
| 2-lamperti-implicit-euler | trapezoidal-drift implicit step in Z=V^-1/2 (implicit) | 9 (cap 8) | 8.67e-03 | sampling (bias 1.2e-5) | 0.907 ± 0.116 |
| 1-reciprocal-implicit-milstein | exponential-drift Milstein on Y=1/V (milstein) | 9 (cap 8) | 1.50e-02 | both (bias 6.3e-3, SE 8.7e-3) | 0.913 ± 0.072 |

Winning plan: **3-log-implicit-euler**. Ranker: `decided_by: sqi` (sqi 0.606 vs 0.537 vs 0.471).

## Agreement gate (Path B)
- Plan 1 vs plan 2 (milstein/implicit): **DISAGREE** — functional `inv_var_variance` differs 4.4% = 3.63σ.
- Plan 1 vs plan 3 (milstein/implicit): **DISAGREE** — 3.7% = 4.21σ.
- Plan 2 vs plan 3 (implicit/implicit): INCONCLUSIVE — 1.1% = 1.22σ, within sampling error; same family, so not a circularity break either way.
- Per the gate, each plan in a disagreeing pair carries `agreement_cap: 8`, so all three are capped at 8. Plan 1 is the outlier (variance functional ≈ −3.7% vs exact; plans 2 and 3 sit near the exact value), but the rule does not say which plan is wrong and I did not adjust by hand. The "disagreement" is on the moment-space metric of V, which is dominated by V's infinite 4th moment.
- The second circularity break was **not earned**. Plans 2 and 3 are the same family, so there was no independent agreement between different families that held. Both plans read the same formulator spec, so a mis-transcribed equation would pass unanimously.

## Accuracy on the graded functionals
Winner (plan 3): `functional_rel_error` 2.75e-03 against `functional_rel_tol` 0.10; bias 3.8e-04, SE 2.37e-03; binding functional `inv_var_variance`; `inv_var_mean` ladder error 5.2e-05 against 0.05.
Caveat: plan 3's estimator is a regression-on-Dynkin-martingale control variate built from the discretised generator of the spec's own SDE (not from the exact reference values). It shrinks both sampling error and part of the dt bias, so its low error partly reflects variance reduction. It still consumes every supplied dW.

## Resolution / verification gaps
- `resolved: false` on plans 1 and 2, and the ranker warns the accuracy is **unmeasured** at the path count run for all three (`estimated_rel_error` is smaller than the Monte-Carlo standard error of V's variance, 4–80×). That is a property of V's variance (infinite 4th moment), not of the schemes. I did not apply a second "raise num_paths" retry to plans 1 and 2 because the contract fixes `num_paths` and the graded functionals are separately resolved. These two are therefore **stopped unresolved on V's variance**, not "plateaued as good as the scheme gets". Plan 3 received an unresolved-retry cycle and now reports `resolved: unavailable`.
- No surrogate reference for V (moment ODE does not close; Kolmogorov and stationary density rejected). No terminal law declared.
- Dynkin: all three passed on the median over 3 seeds (z ≈ 1.75–1.82, bar 2.43) while the pooled z (2.60–2.70) exceeded the bar. These are thin passes.
- Martingale-invariant margin is thin on plan 2 (0.23 decades) and `estimator_stability` margin 0.34 decades.
- Whether the spec's martingale `tol` is absolute was not confirmed by spec-vocabulary.
- Final `cli.py gate`: exit 0; only warning is the unavailable reference check (Tier A rests on provenance).
- Phase 2b did not run (no certified winner). Plans 1 and 2's `moment_bias_actionable` was acted on inside the loop; plan 1's was measured on the ungraded variance of V and its remaining bias needs a weak-order-2 CIR step.
