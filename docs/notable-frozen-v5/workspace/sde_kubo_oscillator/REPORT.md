# REPORT — sde_kubo_oscillator

**Type:** SDE, family `kubo_oscillator`. This is a 2-D linear Stratonovich system with one Brownian driver and state-dependent noise. The exact solution rotates the starting point by `a t + σ W_t`. **Path A**: a closed form exists.

**Outcome: no plan certified.** All three plans ended at **9/10**, `certified: false`, and were stopped on the plateau rule at iter 2. The ranker picks **`2-stochastic-heun`**, which now uses a 4-stage RK step. Its directory name is stale.

## Provenance of the scoring

`analytic`, for every plan. The closed-form moments were validated against the spec's own moment ODE (`closes_exactly: true`). The kernel's reference route was `analytic_moments`, so this is not a self-convergence score.

## Ambiguities (where the solved problem may differ from the one described)

- **R9**, quote: *"The harness checks that the sample you return has conserved it"*. problem.md gives no tolerance or statistic for this. The formulator gated the sample mean of `X1²+X2²` at T to within 0.10 of 1, as `verification.constraints` `martingale`. It added no per-path amplitude gate, on the grounds that a correct Itô-corrected Euler–Maruyama scheme has about 1% of paths off by 0.45 or more. **If the harness checks amplitude path by path, the kernel did not test that criterion.** Plans 1, 2 and 3 as shipped hold the amplitude to rounding (1, 3) or to 4e-4 (2), so they would pass a per-path check anyway.
- **R25**, quote: *"a solver carrying no discretization error returns terminal states identical to rounding at all three. Such a run is **excluded** from the comparison rather than failed"*. No spec field marks a run as excluded. The kernel runs the same `dt, dt/2, dt/4` ladder (`dt0 = 0.04`, 3 levels), and its order study would abstain on an exact transcription rather than exclude it. The "a discretised scheme is required" rule is carried in `implementation_notes`. None of the shipped plans is an exact transcription. Plan 2's strong error is 4.1e-4 and its order reads 1.90, so it is a real discretisation and not a rounding-identical one.

## Why nothing certified: a structural ceiling, not a scheme defect

Every plan's score is bound by `strong_gate_not_measured`, from `verifylib/kernel/score.py`. The spec declares a pathwise strong-error gate, `strong_rel_err_max = 0.20`. The kernel publishes a strong error, but it is a CRN self-convergence estimate calibrated only for ranking. `sde/driver.py` sets `strong_rel_err_gated: False` unconditionally, so on any problem that declares this gate the score is capped at 9 and `certified` is never true. **No solver change could lift this cap.**

Every gate the kernel can evaluate came back clean on every plan: moments, MC resolution, order, Dynkin, `finite`, `martingale`, and the reported-moment cross-check. The kernel's strong-error estimates are 11× (plans 1, 3) and about 490× (plan 2) inside the 0.20 gate. The estimate is known to run 2–4× above the harness's true error, so these margins are comfortable. They remain an estimate, not a certification.

## Plans

| plan | scheme (as shipped) | family | score | cert | prov. | est. rel. err (worst moment, measured) | strong err (kernel est.) | observed strong order | iter | state |
|---|---|---|---|---|---|---|---|---|---|---|
| **2-stochastic-heun** | 4-stage RK on `f·dt + g·dW`, one shared `dW` (was stochastic Heun) | other | 9 | no | analytic | 1.02e-2 (variance) | 4.07e-4 | 1.90 ± 0.016 (overshoot vs design 1.0, flagged and not failed) | 2 | stopped (plateau) |
| 1-cayley-midpoint | Stratonovich implicit midpoint, rational Cayley rotation | implicit | 9 | no | analytic | 2.34e-2 (mean, X) | 1.75e-2 | 0.963 ± 0.011 | 2 | stopped (plateau) |
| 3-milstein | Cayley midpoint, **identical to plan 1** (was Itô Milstein) | implicit | 9 | no | analytic | 2.34e-2 (mean, X) | 1.75e-2 | 0.963 ± 0.011 | 2 | stopped (plateau) |

All `estimated_rel_error` values are measured against the analytic moments at 50 000 paths, `dt = 0.04`. Every plan is `resolved: true`, with `mc_se_rel` of about 7e-3, below each plan's own error. No plan carries an `agent_cap`. No evaluator modified a solver: the hash checks passed on both rounds.

Key last-cycle metrics:

- **Plan 2 (winner).**
  - Mean relative error is 6.30e-3 and variance relative error is 1.02e-2, against tolerances of 5% and 10%.
  - Dynkin z = 1.51, against a bar of 2.43.
  - The martingale drift of E|X_T|² is 3.6e-4, against a bar of 0.10.
  - Graded-step bias is 0.52% of the variance tolerance, so it is not actionable.
- **Plan 1 and plan 3.**
  - Mean relative error is 2.34e-2 and variance relative error is 1.69e-2.
  - Dynkin z = 1.55.
  - The amplitude is conserved to rounding.
  - The mean bias is 7.2% of its tolerance, so it is not actionable.

Round-1 history:

- **Plan 2.** The original stochastic Heun scored 9 with est. err 6.29e-2 and carried `moment_bias_actionable: true` (mean, 0.758 of tol). The bias retry identified the corrector as truncating the rotation at φ²/2 and replaced it with an RK4 step. After the retry the bias is 0.0052 of tol.
- **Plan 3.** The original Itô Milstein scored 9 with est. err 9.70e-2 and carried `moment_bias_actionable: true` (variance, 0.903 of tol). The amplitude grew to 1.073. The retry replaced it with the Cayley step and re-declared `scheme_family: milstein → implicit`. After the retry the bias is 0.072 of tol.

Plan 1 was not changed in round 2 and re-scored identically.

## Recommendation

**`2-stochastic-heun`.** The ranker reported:

> `best: 2-stochastic-heun   decided_by: sqi`

Score (9) and provenance (`analytic`) tie across the pool. The quality index separates the plans: 0.741, against 0.405 for both plan 1 and plan 3. Plan 2 leads on accuracy headroom (0.617 vs 0.366) and order fidelity (1.000 vs 0.000; plans 1 and 3 read 0.963 ± 0.011, about 3σ short of the design rate 1.0). Plans 1 and 3 lead on structural margin, because they conserve the amplitude exactly while plan 2 holds it to 4e-4. This is a measured separation, not a default. Its accuracy edge is real: about 2.3× lower worst-moment error and about 40× lower strong-error estimate.

**Naming caveat.** The plan directory and the frontmatter `scheme:` field still say "stochastic-heun". The shipped code is a 4-stage RK step on the combined increment. The SOLUTION.md Implementation Notes disclose this. `scheme_family: other` is accurate, since `SDE_FAMILIES` has no RK entry.

No gated functional is declared in the spec, so `estimated_rel_error` (a state moment) is the accuracy figure. Phase 2b did not run, because no plan certified.

## Verification gaps

- **The pathwise strong-error gate (`strong_rel_err_max = 0.20`) was not evaluated.** This is the reason no plan certified. The kernel has no exact-path reference of its own. Only the external harness can establish this gate.
- **Pool duplication (final `cli.py gate` warning):** `plans/1-cayley-midpoint + plans/3-milstein: these two plans are the same scheme measured twice` (`scheme_family: implicit`, `observed_order: 0.9628`, identical `estimated_rel_error` 0.0234). Plan 3's bias retry rewrote itself into plan 1's scheme, so the pool ended as **two** distinct schemes, not three. The phase-1 pool gate was clean: the duplicate was created by the refine cycle.
- **No exact-transition plan.** This was deliberate. problem.md requires a stepped scheme and excludes a run with no discretisation error (R25).
- **Per-path amplitude conservation** is not gated. Only the sample-mean amplitude is (R9).
- `cross_check_ok: unavailable` and `surrogate_ok: unavailable` on all plans. No surrogate was needed on Path A.
- The formulator reports checking the Dynkin generator by hand only. The kernel had no command to reproduce a known generator value. The Dynkin checks did run on all plans, with z of about 1.5 against a 2.43 bar, which is consistent with a correct generator.
- No `invariants_not_reported` entries. No `GUARDRAIL_UNSATISFIED` file.
- `agreements.json` predates this run (2026-11-15). Its records name solver hashes that no longer exist, so the kernel ignores them. The agreement gate is a Path-B rule and was not run.
