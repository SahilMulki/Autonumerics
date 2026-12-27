# Autonumerics Benchmark Report

_Generated 2026-12-26 20:49_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **39.1m**

## Executive summary

- **Problems:** 1 (0 PDE, 1 SDE); 1 with exact/reference ground truth.
- **Runs completed:** 1/1.
- **Pipeline self-reported pass (10/10):** 0/1 (0%).
- **Independently confirmed pass:** 1/1 (100% of independently-checkable problems).
- **OVERCLAIMS / BLOW-UPS:** none — every success the pipeline reported was independently confirmed.
- **Wrong plan won:** 0/1 — the winner was less accurate than another evaluated plan by more than the reference error (see *Every plan, graded*).

### Verdict distribution

| Verdict | Count | Share |
|---|---|---|
| UNDERCLAIM | 1 | 100% |

### Independently-verified pass rate by type and tier

| Type | Tier | N | Pipeline pass | Independently verified |
|---|---|---|---|---|
| PDE | Tier 1 | 0 | 0/0 | n/a |
| PDE | Tier 2 | 0 | 0/0 | n/a |
| PDE | Tier 3 | 0 | 0/0 | n/a |
| SDE | Tier 1 | 0 | 0/0 | n/a |
| SDE | Tier 2 | 0 | 0/0 | n/a |
| SDE | Tier 3 | 1 | 0/1 | 1/1 |

> Tier 1 is textbook material the reference manuals cover; Tier 2 needs care (boundary layers, indefinite operators, multi-D, guards); Tier 3 pushes beyond the manuals (shocks, fractional operators, stiffness, heavy-tailed sampling, chaos, and the hard-SDE additions: Feller-violated log-Heston, many-channel stiffness, superlinear/tamed drift, and blow-up/domain stability). Independently verified counts both exact/reference moment passes and stability (no blow-up) passes.

## Independent-verification discrepancies

### N1 sde_jump_damped_call — UNDERCLAIM

Pipeline stopped at **9/10**, but the independent check **passes** (varErr=0.5%, meanErr=0.0% [hinge:8.1e-06]). The solution was actually good enough; the pipeline under-scored or ran out of iterations.

## Full results

| ID | Slug | Type | Tier | Pipe | Best plan | Iters | Independent metric | Verdict | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| N1 | sde_jump_damped_call | SDE | 3 | 9 | 1-exact-transition-conditional-strat | 6 | varErr=0.5%, meanErr=0.0% [hinge:8.1e-06] | UNDERCLAIM | 34.1m | $10.47 |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `N1 sde_jump_damped_call` (vol_mixture_latent) — **UNDERCLAIM**. The composition-depth entry, authored 2026-12-26 to answer the question M1 raised (docs/why-the-pipeline-wins.md section 7.7). M1 established that the estimator lever survives a two-latent conditional and that a one-shot takes it about one draw in six, which moved the binding constraint from the SIZE of the lever to how often the baseline finds it. This entry does not invent a third lever: it composes V1's (win-candidates-5) with M1's (win-candidates-7) on M1's own process, at V1's own jump parameters, so that three reductions are needed and the ORDER in which they have to be applied is the content. R1: conditioning on the terminal Gaussian gives Black-Scholes in closed form -- the one lever references/sde_manual.md names. R2: the jump sum's law has no closed form (Merton's series needs Gaussian log-jumps; an n-fold convolution of shifted Beta densities is not elementary), so the discrete jump count must be ENUMERATED with its Poisson weight and the sum's law built by convolution -- the non-quadrature-shaped reduction. R3: the damping factor exp(-A/a0) depends on the first-half integrated variance alone, so the conditional expectation is a function of two scalars that do not collapse, exactly as in M1. Measured over 16 paired seeds at the graded path count as a geometric mean of per-seed ratios with an exact two-sided sign test (docs/win-candidates-8/probes/study.py): R1 over the direct average 2.07x (13/16, p = 0.021); R2 on top of R1 5.70x (13/16, p = 0.021); R3 on top of R1 with the jumps still sampled 0.55x (6/16, p = 0.455); R2 and R3 together 55.01x (15/16, p = 0.0005); R3 GIVEN R2 9.65x (16/16, p = 0.00003); and a jittered two-dimensional grid on the two first-half latents 1163.48x over R1 (16/16, p = 0.00003). The third of those is the measurement this entry exists for. M1's winning lever applied here before the jump layer is removed earns NOTHING -- 0.55x on 6 of 16 seeds is a coin flip, not a gain -- because the jump sum's variance dominates and splitting the volatility latents cannot touch it; the same lever applied after earns 9.65x on 16 of 16. So a solver that finds one reduction collects almost none of the margin, and the composition is forced: R2 is unavailable without R1, and R3 is worthless without R2. At K = 2.5 the same three gaps read 9.68x, 0.71x (6/16, p = 0.455) and 10.42x, so the null in the middle is not a strike artifact. Two hazards are recorded rather than designed away. Taking all three reductions and then integrating the remaining two latents by quadrature as well is deterministic, and the two-count anti-hardcoding gate fails a deterministic answer as a `constant` while it is correct -- so a FAIL here must be inspected before it is counted, exactly as on L1 and M1, where it never fired. And Euler-Maruyama at the graded 100 steps biases the hinge by only -0.068% under common random numbers (-0.166% at 40 steps, -0.012% at 400), an order of magnitude smaller than M1's -0.635% because the jumps dominate the payoff, so this entry cannot be won or lost on the step at all. The moment gates are M1's engine with two closed-form jump factors applied, so they remain a pure control and every discriminating thing sits in the functional. Single-seed readings are noise and must not be read: on L1 the single graded seed misstated units by up to 1.89x, and on M1 by up to 29.8x. Independent: varErr=0.5%, meanErr=0.0% [hinge:8.1e-06].

## Scheme coverage and efficiency

- Mean solver-evaluator iterations per problem (summed over plans): 6.0.
- Mean wall time per completed run: 34.1m; max 34.1m.
- Pipeline cost, 1 of 1 completed runs priced: **$10.47** total, $10.47 mean, $10.47 max.

## Failures and errors

No failures, overclaims, blow-ups, run errors, or unverifiable results.

## Kernel provenance vs the independent verdict

What the pipeline's own kernel says its score rests on (`provenance`, from `verifylib/kernel/score.py`), against what the harness's independent check found. The kernel never sees the ground truth these verdicts are computed from, so agreement here is evidence and disagreement is a finding.

| kernel provenance | UNDERCLAIM |
|---|---|
| analytic | 1 |

| problem | kernel score | provenance | tier | independent verdict |
|---|---|---|---|---|
| sde_jump_damped_call | 9 | analytic | A | UNDERCLAIM |

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 0/1** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

| kernel provenance (per plan) | UNDERCLAIM |
|---|---|
| analytic | 3 |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_jump_damped_call | 1-exact-transition-conditional-strat * | 9.0 | analytic | - | 0.000 | UNDERCLAIM |
| sde_jump_damped_call | 2-milstein-conditional-cv | 9.0 | analytic | - | 0.001 | UNDERCLAIM |
| sde_jump_damped_call | 3-euler-maruyama-pathwise-cv | 9.0 | analytic | - | 0.035 | UNDERCLAIM |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Ten suites, ten baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9), `notable` (9), `notable-hardened` (9), `win-candidates` (9), `win-candidates-2` (2), `win-candidates-3` (3) and `win-candidates-4` (4) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. `notable-hardened` is those same nine scenarios restated without their interpretive scaffolding -- the name, the structure of the equation, what the grading measures, which decision matters -- and with a tighter gate on the two entries where one is resolvable; it is a *different benchmark*, never a correction of `notable`, and the two are never merged. A run records its arm; two arms are never merged. `win-candidates` (docs/sde-win-candidates.md) is nine SDE entries authored to the shapes a win-pattern analysis of the other suites predicted a structured pipeline would beat a single completion on, each with *both* of its candidate branches measured by a reference solver before any baseline ran -- so its gates sit between a measured obvious scheme and a measured better one rather than at a suite default. Its own denominator for the same reason: a one-shot screen of all nine passed all nine, and folding that into another suite's pass rate would move what that rate is quoted against. `win-candidates-2` (docs/sde-win-candidates-2.md) is the correction to the one thing that screen did not control for: batch 1's winning techniques were the techniques `references/sde_manual.md` prescribes by name, and the screen hands the baseline that manual, so every margin was measured against a baseline that had been told the answer. Batch 2 is authored where the manual is silent or misdirects instead, and its screen is read the other way round -- the signal is whether one-shot's submitted *scheme* varies across repetitions, so agreement across reps kills an entry rather than confirming it. Its own denominator because batch 1's 9/9 is a recorded result that must not move. `win-candidates-3` (docs/sde-win-candidates-2.md Group A) is batch 2's stiff-drift subset: three scalar entries with additive noise, so the backward Kolmogorov equation gives their moments to a spread of 1e-9 or better and no Monte-Carlo error enters the truth. All three are graded on the *stationary variance at the forced step*, which is what separates an exponential integrator that matches the Ornstein-Uhlenbeck variance over the step from naive operator splitting -- the latter is wrong by 2 a h / (1 - e^{-2 a h}), a factor of 4.07 at a h = 2, even when the drift flow it splits off is exact. Each entry's mean gate is set deliberately loose, because on two of the three the mean does *not* separate the branches and on one of them the wrong scheme has the better mean. Its own denominator so that batch 2's recorded 2-entry screen cannot move. `win-candidates-4` (docs/win-candidates-4/) is batch 3, authored once `win-candidates-3`'s discriminator had been measured *unenforceable*: the graded `dt` bounds only the outer iteration, and 14 of 18 naked solvers set `h = dt/M` with M chosen expressly to remove the stiffness, so the property those entries were built on was deleted rather than met. Batch 3 therefore drops step-size discriminators entirely. Each of its four entries states the process in a form that fixes it uniquely -- a divergence-form generator, a Stratonovich interpretation clause, a probability-flux Fokker-Planck equation -- and the plausible derivation drops one term, usually a noise-induced drift `(1/2) D'` or a conversion term `(1/2) sigma sigma'`. A solver that drops it is a *correct integrator of the wrong SDE*, so its error is structural: measured, D01's wrong branch is 111.4% off on the mean at the forced step, 114.6% with 25 internal substeps and essentially unchanged with 200. Refinement cannot reach it, which is the property batch 2 lacked. D03 is a deliberate *presentation control* on D01 -- the same mathematics under a different statement, with gates matched on purpose -- and D04 is a *route* control whose statement requires no derivation at all, so that a failure there measures whether the sophisticated route is punished rather than whether the mathematics is hard. Its own denominator so that batch 2's recorded 3-entry screen cannot move.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 1 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
