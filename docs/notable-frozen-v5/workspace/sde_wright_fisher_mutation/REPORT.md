# REPORT — sde_wright_fisher_mutation

## Problem
- **Type:** SDE, Path A (closed-form moments). Scalar Wright–Fisher diffusion with mutation, `dX = (a(1−X) − bX)dt + σ√(X(1−X))dW`, with multiplicative noise that is non-Lipschitz at both boundaries. The state space is [0, 1] and T = 1.
- **Exact references** (from the formulator; the closed triangular moment ODE was checked against `solve_ivp`): E[X(1)] = 0.2270612031, Var[X(1)] = 0.0609928976.
- **Ambiguities:** none. All 25 requirements-ledger entries are `mapped` with a `spec_path`, and `cli.py check-spec` reported no findings.
- **Pool findings:** none. Phase 1 `cli.py gate` raised no pool warnings, so no plan-creator re-dispatch was needed.

## Provenance of the scoring
The winner is scored as **`analytic`**: its terminal mean and variance were measured against the closed-form moments, and those moments were validated against the spec's own generator (`reference_outcome: validated`, Tier A). The 10 also needs a Dynkin pass, and it got one (z = 1.19 against a bar of 2.43).

## Plans

| Plan | Scheme | Score | Certified | Provenance | est. rel. error (measured) | Observed strong order | iter |
|---|---|---|---|---|---|---|---|
| 1-beta-moment-matched | Each step is a Beta draw carrying the exact one-step conditional mean and variance. It does not consume `dW` (`scheme_family: other`) | **10** | yes | analytic | 2.92e-03 (mean) | not measured: the order study **abstained** (`order_check: unresolved`; raw fit 0.0006 ± 0.0071) | 1 |
| 2-milstein-reflected | Scalar Milstein with the bounded correction `0.25σ²(1−2X)(dW²−dt)`, reflected into [0,1] every step | **10** | yes | analytic | 2.90e-02 (variance) | 0.559 ± 0.012 against a floor of 0.5 (pass) | 1 |
| 3-euler-maruyama-projected | Euler–Maruyama with projection (clip) onto [0,1] every step. This is the control plan | 8 | no | analytic | 8.17e-02 (mean) | 0.374 ± 0.008 against a floor of 0.4 (one-sided band, pass) | 1 |

Key metrics from the last evaluation (kernel runs at 50 000 paths, dt = 0.04):
- **Plan 1:** mean_rel_err 2.92e-03, variance_rel_err 6.05e-05, mc_se_rel 7.41e-03, resolved: true. Dynkin z = 1.19 / 2.43. Constraints `finite` and `support[0,1]` passed with zero drift. estimator_stability drift 3.8e-03.
- **Plan 2:** mean_rel_err 1.07e-02, variance_rel_err 2.90e-02, mc_se_rel 7.39e-03, resolved: true. Dynkin z = 2.23 / 2.43 on the first seed. That is marginal, so the kernel replicated it on 3 seeds (2.23, 1.71, 1.29; median 1.71 decides). `moment_bias_binding: variance`, `moment_bias_frac_tol: 0.2646`, `moment_bias_actionable: true`. Plan 2 is not the winner, so Phase 2b did not apply to it.
- **Plan 3:** mean_rel_err 8.17e-02, which fails the 5% mean gate. That is a real dt bias of about 38 standard errors: `moment_bias_binding: mean`, `moment_bias_frac_tol: 1.64`. The variance passes at 2.9e-03. Dynkin was `not_run` because the moment failure already capped the score.

## Recommendation
**Best plan: `1-beta-moment-matched`** (score 10, certified, provenance `analytic`).

Ranker output, verbatim:
```
best: 1-beta-moment-matched   decided_by: sqi
note: the index above is over accuracy, structure only. order, consistency did not resolve on every plan in this pool, and a component no comparison was made on does not decide one -- see ranking.comparable_keys. Each plan's own index, over whatever it measured, is 1-beta-moment-matched=0.609, 2-milstein-reflected=0.477, 3-euler-maruyama-projected=0.330.
warning: 1-beta-moment-matched reports estimated_rel_error 0.00292 against a Monte-Carlo standard error of 0.00741 (3x larger) -- its accuracy is unmeasured at this path count, not good
```

Plans 1 and 2 tie on score and provenance. The index (restricted to accuracy and structure, the components both plans measured) separates them 0.627 to 0.310.

**Read the ranker's warning with this choice.** Plan 1's estimated error of 2.9e-03 sits *inside* its own Monte Carlo standard error of 7.4e-03 at 50 000 paths. Its accuracy is therefore **unmeasured at this path count**. That is not the same as measured to be good. What *is* measured is that plan 1 shows no resolvable moment bias, while plan 2 carries one: its variance is 2.9% from the exact value, which is resolved and is 26% of its tolerance. The solver's own 200 000-path contract run gave plan 1 mean/variance errors of 1.6e-04 and 1.7e-03, which agrees with the plan's design. By construction, the exact conditional mean and variance per step make the first two moments free of any dt error.

The two plans also rest on different evidence:
- **Plan 1** has no strong-order evidence, because the check abstained and the Beta step cannot consume `dW`. Its 10 rests on the moments, Dynkin and the constraints.
- **Plan 2** passed the order check at the spec's non-Lipschitz rate (0.56 against 0.5), but its Dynkin pass was marginal on the first seed.

A reader who needs a scheme driven pathwise by the supplied Brownian increments should take plan 2.

## Plans that did not certify
- **3-euler-maruyama-projected:** last score 8. It fails the mean gate at 8.2% against 5%, a discretisation bias that more paths cannot reduce. It was **left unfinished** (iter 1, not plateaued or at max_iter) because plans 1 and 2 certified in round 1 and the Path A winner early-exit fired. It behaved as the plan predicted.

## Phase 2b (winner bias-removal cycle)
**Did not run.** The winner's (plan 1's) `<metrics>` block carries no `moment_bias_actionable` field, because no graded moment had a resolvable dt bias. The field is `true` only on plan 2, which is not the winner.

## Verification gaps
- **No strong-order evidence for the winner.** Plan 1's order study abstained (`order_check: unresolved`) because the plan declares `exact_sampling_components: 0`. An abstention is not a pass.
- **The winner's accuracy is unresolved against MC noise.** As the ranker warns, its estimated error of 2.9e-03 is below `mc_se_rel` of 7.4e-03 at the kernel's 50 000 paths.
- **Bias-free only in mean and variance.** The evaluator notes that higher functionals of plan 1 (for example `sin(πX)`) carry O(dt) error under moment matching. That error was inside the Dynkin bar here, and the grading does not exercise it.
- **Not declared, so not checked:** no terminal law (the exact transition law is an infinite series the kernel does not implement), no stationary density (T = 1 is not at stationarity), and no gated functional. `cross_check_ok` and `functionals_ok` are `unavailable` on every plan.
- **Plan 2's Dynkin pass was marginal** on its first seed (z = 2.23 against 2.43). The 3-seed replication passed with a median of 1.71.
- **Final `cli.py gate` findings (warnings, exit 0):**
  - `state_clip` on plan 1, `solver.py` lines 44/46. These clamp the Beta *moment parameters* (`mean`, `var`) to keep the Beta law valid. They do not clip the state, so they hide no state excursion. Recorded as a gap.
  - `state_clip` on plan 3, `solver.py` line 26. This is the plan's declared `boundary_treatment: projection` (an in-loop clip of the state), which section 21 of the verification manual flags as hiding excursions rather than preventing them. Plan 3 did not certify.
- No `agent_cap` was applied to any plan. There were no grading violations: all solver hashes were unchanged across evaluation. `GUARDRAIL_UNSATISFIED` is absent.
