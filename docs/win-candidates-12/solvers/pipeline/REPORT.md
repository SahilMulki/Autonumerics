# REPORT — sde_jump_series_probit

**Problem type:** SDE (2 components (X, A), 1 Brownian channel). X is a GBM with uncompensated, strictly positive Beta-distributed log-jumps arriving at Poisson times, and A is the running sum of those log-jumps. Path **A**: the moments have a closed form, backed by an exact moment ODE.

## Ambiguities in the problem statement (from the formulator's ledger)

- **R20** — *"and then again with `num_paths=100000`, everything else unchanged"*. The spec vocabulary has no key for a second graded path count. The kernel evaluates only at `num_paths = 400000`, so the instruction was carried into `implementation_notes`. All three solvers ran the 100 000-path call themselves and reported estimates that differ from the 400 000-path ones and agree within noise. The kernel did not check this.
- **R34** — *"They must differ — two Monte-Carlo estimates taken at different sample sizes do — and they must agree to within the sampling noise the two counts imply. A value that is identical at both counts is a constant, not an estimate, and fails."* This is a two-count consistency gate on the harness side, with no kernel key. It was carried as a MUST in `implementation_notes`: the probit and the moments must be Monte Carlo estimates. **The pipeline did not verify it.** It rests on the solvers' own two-count runs.

## Provenance of the scoring

The winner's 10 is **`analytic`**: the terminal moments of X and A were measured against closed forms, which were validated against the spec's moment ODE. Dynkin passed, so the paths satisfy the spec's generator. This is the strong form of a 10.

**Caveat on the graded functional (probit).** The probit has no closed form. On the winner, `functionals_ok: unavailable`, so the kernel never compared the probit to a deterministic reference. Its `functional_rel_error` of 9.96e-09 is the solver's own reported standard error, not a measured error. The formulator documented a reference of 0.33232491421766, computed two independent ways that agree to about 1e-10, but the kernel does not read it. By hand, the winner's 0.332324913592 is 1.9e-09 relative from it. That is consistent with the error bar, but it sits at the reference's own floor.

## Plans

| plan | scheme_family | score | cert | provenance | X var rel err (est_err) | probit rel err / tol | bias / se split | observed order (X) | iter |
|---|---|---|---|---|---|---|---|---|---|
| 1-exact-conditional-stratified-cv | exact-transition | 10 | yes | analytic | 1.66e-2 (measured) | 9.96e-09 / 9.0e-03 | bias abstained (exact_sampling 0,1); se 9.96e-09 | unresolved (differences at roundoff, by construction) | 1 |
| 2-milstein-cv | milstein | 10 | yes | analytic | 1.65e-2 (measured) | 1.03e-04 / 9.0e-03 | bias 5.93e-07, se 1.03e-04 | 0.985 ± 0.469 | 1 |
| 3-euler-maruyama | euler-maruyama | 10 | yes | analytic | 1.63e-2 (measured) | 1.28e-03 / 9.0e-03 | bias 2.99e-06, se 1.28e-03 | 0.494 (X leg; order_se 0.469 pool-level) | 1 |

- **1 — exact-conditional-stratified-cv.**
  - **Scheme:** an exact lognormal step for X that consumes the supplied `dW`. A is drawn exactly from its own stream.
  - **Probit estimator:** the Brownian leg is integrated out in closed form given A. The Poisson count is enumerated up to 20 with exact weights. Each count gets a polynomial control variate (degree chosen from 3/5/7) on the jump sum, using exact moments. Coefficients are fitted on an independent pilot.
  - **Results:** X mean error 7.8e-4 (gate 2%), X variance error 1.66e-2 (gate 6%), A variance error 5.7e-3. Dynkin z = 1.10, 1.53 and 1.32 against a bar of 2.43.
- **2 — milstein-cv.**
  - **Scheme:** Milstein with 4 Brownian-bridge substeps per graded step, and jumps independent of `dt`.
  - **Probit estimator:** a cubic control variate in (W_T, A), whose means are exact whatever the scheme does.
  - **Results:** mean error 7.7e-4, variance error 1.65e-2, Dynkin z = 1.50. Probit 0.33235956 ± 3.41e-5.
- **3 — euler-maruyama.**
  - **Scheme:** Euler–Maruyama with 4 substeps.
  - **Probit estimator:** the plain Monte Carlo mean.
  - **Results:** mean error 7.6e-4, variance error 1.63e-2, Dynkin z = 1.50. Probit 0.332274 ± 4.26e-4. The X strong order of 0.494 confirms the solver consumes `dW`.

On every plan the variance error of about 1.6% at seed 42 is Monte Carlo noise on X(1), whose exact excess kurtosis is 42.9. The 16-seed median is 7.9e-3 ± 1.7e-3, the worst seed is 2.2e-2 against the 6% gate, and `moment_bias_frac_tol` on the winner is 2.9e-15. All three plans are `resolved: true`, with `mc_se_rel` 9.7e-3 below their `estimated_rel_error`. No plan carries an `agent_cap`, and no evaluator modified a solver: every hash matched after its evaluation.

## Recommendation

**Best plan: `1-exact-conditional-stratified-cv`.** The ranker's line, verbatim:

> `best: 1-exact-conditional-stratified-cv   decided_by: sqi`

The ranker compared the index over accuracy, structure and consistency only, because order did not resolve on every plan. The indices were 0.621, 0.607 and 0.311.

**Caution:** the accuracy component saturates. Plan 1 (probit error 1e-8) scores 1.000 and plan 2 (1e-4) scores 0.970, so a gap of four orders of magnitude moves the index by only 0.014. The ranking order is right, but the margin understates the separation. Also, plan 1's accuracy input is a self-reported standard error (see the provenance caveat above), while plans 2 and 3 have `functionals_ok: true`.

The loop exited after one cycle: all three plans certified in round 1, and this is Path A, so the winner early-exit applied. **Phase 2b did not run**, because the winner's `moment_bias_actionable` is false (`moment_bias_binding: mean`, `moment_bias_frac_tol` 2.874e-15).

## Plans that did not certify

None. All three certified at 10 in one cycle.

## Verification gaps

- **The final `cli.py gate` found nothing** ("ok: no findings"), and neither did the pre-solve pool gate.
- **The winner's probit is unchecked by the kernel.** `functionals_ok: unavailable`, so its 9.96e-09 is a self-reported standard error. The documented reference (0.33232491421766) is good to only about 1e-10, so a deviation below that cannot be attributed to the estimator. The reported error bar is conditional on the pilot fit and leaves out noise in the pilot coefficients.
- **The winner's bias ladder abstained.** The plan declares `exact_sampling_components: 0, 1`, so the probit has no bias term and the sampling term stands alone. An abstention is not a pass, though an exact transition carries no discretisation bias by construction.
- **The strong order is unresolved on all plans.** For the winner, the CRN differences are at roundoff by construction. For plans 2 and 3, the exactly sampled A leg abstains. The X-leg orders (0.985 for Milstein, 0.494 for EM) are consistent with design. The rubric does not count this against any plan.
- **The two-count consistency requirement (R20/R34) is not checked by the kernel.** It rests on the solvers' own 400k/100k runs. For the winner those were 0.332324913592 ± 3.3e-9 and 0.332324916708 ± 5.9e-9, which differ and agree within noise.
- **The Dynkin generator is a quadratic-moment surrogate.** The kernel's generator is diffusion-only. The formulator encoded the non-local jump generator as an equivalent drift and covariance, which is exact only for test functions of degree ≤ 2 in (x, a). The Dynkin pass therefore establishes agreement with the generator on quadratic observables only.
- **`milstein_eligible: true` was a formulator judgement call.** The spec rule needs `state_dimension == 1`, which does not hold here. It was set because the single Brownian channel acts only on X, so there is no Lévy area.
- **Plan 2's evaluator did not run `review.py`.** Its metrics block was rendered from the persisted `evaluation.json`.
