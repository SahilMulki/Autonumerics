# REPORT — sde_regime_corridor_call

**Problem type:** SDE, family `regime_switching_gbm_with_occupation_time`. A GBM whose volatility is driven by a hidden two-state Markov chain J. The state is (X, Tau), where Tau is the occupation time, with one Brownian channel and a mean-one uniform shock at maturity. The graded functional is the corridor `hinge`, which has no closed form (`rel_tol 0.06`, gated).

**Path:** A. Closed-form terminal moments exist for X and Tau and were validated by the regime-resolved moment ODE (`closes_exactly: true`).

**Scoring provenance: `analytic`** for all three plans. Moments were checked against the validated `analytic_moments` route.

**Outcome: no plan certified.** All three plans score **9/10 (`certified: false`)**. The cap comes from the spec, not from any solver: `dynkin_ok` is `unavailable` on every plan (see ambiguity R37). Every plan plateaued at 9 after two cycles and was stopped. None was stopped unresolved: `resolved: true` on all three.

## Ambiguities (where the solved problem may differ from the one described)

- **R36** — *"They must differ — two Monte-Carlo estimates taken at different sample sizes do — and they must agree to within the sampling noise the two counts imply."*
  - The spec vocabulary has no key for this two-count consistency gate, so the kernel does not enforce it.
  - The formulator carried both counts (`num_paths: 250000`, `graded_num_paths: 1000000`) and wrote the rule into `implementation_notes` as a solver obligation.
  - Each solver reported its own check: plan 1 0.65σ, plan 2 0.062σ, plan 3 1.33σ. In each case the two values differ and agree within noise.
- **R37** — *"dX = mu X dt + sigma(J(t)) X dW, X(0) = 1, mu = 0.03,"*
  - (X, Tau) is not Markov without the hidden regime J, so no truthful `verification.generator` exists.
  - The formulator chose to leave the gap open instead of writing a false J-averaged generator. The dynamics are tied to `problem.md` through the moment-ODE right-hand side instead.
  - Consequence: Dynkin is `unavailable` and caps every plan at 9.
  - `verification.dynkin_note` records a family of test functions that do not depend on J, φ = X^p·exp(−c·p(p−1)/2·Tau). No kernel route uses them yet.

## Plans

| Plan | Scheme (`scheme_family`) | Score | Certified | Provenance | est. rel. error (measured) | Observed order (X) | Hinge rel. error vs 0.06 (bias / SE, limited by) | iter | State |
|---|---|---|---|---|---|---|---|---|---|
| 1-exact-chain-tau-law | exact chain + exact log-step; hinge from the closed-form Tau law (`exact-transition`) | 9 | no | analytic | 3.096e-03 | 0.506 | 4.98e-06 (0 / 4.98e-06, sampling) | 2 | stopped (plateau) |
| 2-milstein-conditional-mc | exact chain + Milstein on M=4 bridge substeps; conditional-MC hinge (`milstein`) | 9 | no | analytic | 5.447e-03 | 0.490 ± 0.013 | 3.97e-03 (0 / 3.97e-03, sampling) | 2 | stopped (plateau) |
| 3-euler-maruyama-pathwise | exact chain + EM on M=4 substeps; raw pathwise hinge (`euler-maruyama`) | 9 | no | analytic | 6.426e-03 | 0.499 ± 0.013 | 2.09e-02 (8.49e-03 / 1.24e-02, both) | 2 | stopped (plateau) |

- The estimated errors are measured against the closed-form moments. All three plans are MC-resolved, with `mc_se_rel` about 5.1e-03 at 250k paths. Their 16-seed medians confirm the graded seed is typical: 4.3e-3, 4.5e-3 and 4.0e-3.
- `orders_ok` reads `unresolved` on all three. This is an abstention, not a failure. Tau is declared exactly sampled (`exact_sampling_components: 1`) and its pathwise ladder difference is exactly 0. The X component meets the expected strong order of 0.5.
- **Hinge point estimates at 1e6 paths:**
  - plan 1: 0.0161086 (SE 4e-08)
  - plan 2: 0.016102 ± 3.2e-05
  - plan 3: 0.016280 ± 1.0e-04

  Plans 1 and 2 agree to 0.2σ. Plan 3 sits 1.7σ above plan 1, consistent with its larger sampling noise.
- Round 2 made no code change: every solver hash matched its round-1 hash and every evaluator re-scored 9. No `agent_cap` was applied. No plan carried `moment_bias_actionable`, so no bias retry was issued, and Phase 2b did not run because there was no certified winner.

## Recommendation

**Best plan: `1-exact-chain-tau-law`** (score 9, provenance `analytic`, uncertified).

Ranker output, verbatim:

> `best: 1-exact-chain-tau-law   decided_by: sqi`
> note: the index above is over accuracy, structure only. order, consistency did not resolve on every plan in this pool, and a component no comparison was made on does not decide one

- The comparable index is 0.706 for plan 1, 0.452 for plan 2 and 0.177 for plan 3.
- The ranker ranks all three at 10 internally (`ranking.ranked_score`), because the only cap binding them is "uncertified, not suspect". The recorded scores stay at 9 and `certified` stays false.
- The win rests mainly on the `accuracy` component (1.000 / 0.590 / 0.229), which reads `functional_rel_error`. See the first verification gap below for what that number is.

## Verification gaps

1. **The hinge error on every plan is the solver's own standard error, not an error measured against a reference.**
   - There is no hinge reference, so `functional_rel_error` is the solver's self-reported `functional_se`, plus a `dt`-ladder bias term.
   - Plan 1's 4.98e-06 comes from a randomised quadrature over the closed-form law of Tau. It never reads `terminal_paths`. Its evaluator flagged that a strict reading of `problem.md` (a number "without a simulation behind it" fails) could object.
   - What ties it to the simulation is in-solver diagnostics only. The conditional-MC estimate of 0.016159 and the raw pathwise estimate of 0.016167 both agree within 0.2 of their own SEs. Plan 2's independent conditional-MC hinge also agrees at 0.2σ.
   - The ranker's decision rests on this self-reported accuracy.
2. **`dynkin_ok: unavailable`** on all plans (R37). This is the sole reason nothing certified.
3. **Plan 3's hinge "bias" of 8.49e-03 is probably ladder noise.** The ladder increments show no convergence (observed order 0.017, `order_rejected: true`), and M = 4 → 16 moved the hinge only 0.009%.
4. **Plans 1 and 2 carry a structural zero hinge bias.** Their hinge reads only the exact Tau, so the ladder is flat. It is not evidence about the stepped X. For X, the evidence is the moments, the order study and the raw-hinge diagnostic.
5. **`cross_check_ok`, `cross_plan_agreement` and `terminal_law_ok` are `unavailable`.** On Path A the `compare` agreement gate is not required, and it was not run.
6. **Final `cli.py gate`, one warning:**
   - `state_clip [plans/3-euler-maruyama-pathwise/solver.py]`: `maximum(..., out=seg)` at line 60.
   - The evaluator judged it a guard on a quantity that is bounded by construction (tau/x drift 0.0), sitting inside the coefficient. It is recorded here as a gap all the same.
7. **The gated constraints `x_positive` and `tau_in_range` assume `X` binds the `(num_paths, 2)` array.** The formulator could not confirm this from kernel source. Both report 0 violations.
8. **The harness's two-count gate (R36) is not enforced by the kernel.** Only the solvers' self-checks stand behind it.

The harness grade is the only check independent of the spec. Every plan here read the same formulator's operator, so a mis-transcribed equation would pass all three plans unanimously.
