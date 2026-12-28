# Autonumerics Benchmark Report

_Generated 2026-12-28 03:31_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **35.3m**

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

### Q1 sde_regime_corridor_call — UNDERCLAIM

Pipeline stopped at **9/10**, but the independent check **passes** (varErr=0.3%, meanErr=0.1% [hinge:2.4e-06]). The solution was actually good enough; the pipeline under-scored or ran out of iterations.

## Full results

| ID | Slug | Type | Tier | Pipe | Best plan | Iters | Independent metric | Verdict | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | sde_regime_corridor_call | SDE | 3 | 9 | 1-exact-chain-tau-law | 6 | varErr=0.3%, meanErr=0.1% [hinge:2.4e-06] | UNDERCLAIM | 24.5m | $8.88 |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `Q1 sde_regime_corridor_call` (regime_switching_occupation) — **UNDERCLAIM**. The regime-occupation entry, authored 2026-12-28. It is the first entry in the programme whose latent is a CONTINUOUS-TIME MARKOV CHAIN rather than a jump count, a lattice or a shock product: no entry in the 70-entry SDE roster has a regime occupation time, and references/sde_manual.md has no occupation-time or regime content of any kind, so neither arm's brief names the object. A two-state chain switches the volatility between 0.14 and 0.46; it starts in the HIGH state and leaves it at rate 1.6, and leaves the low state at rate 2.4. The integrated variance is AFFINE in the high-state occupation time tau and in nothing else, so conditional on the whole volatility path the terminal log price is exactly normal with variance Sigma(tau) = 0.0196 + 0.192 tau -- the path enters only through that one scalar. One exactly-integrable scalar latent with a closed-form conditional is the shape that produced the two largest margins in the corpus (L1 841.892x, N1 870.861x). The law of tau is closed form and is NOT a reflex. Derived here from the sojourn structure rather than quoted, it is an atom of mass e^{-1.6} = 0.2019 at tau = T plus, on (0, T), f(tau) = e^{-r_lo s - r_hi tau} [ r_hi I_0(2 sqrt z) + r_lo r_hi tau I_1(2 sqrt z)/sqrt z ] with s = T - tau and z = r_lo r_hi tau s. The sandbox has no scipy, so a solver needs either a hand-rolled modified Bessel function or the bare double series the Bessel form sums -- both are implemented in wincand.py and agree to 4.25e-16. Measured by EXACT variance quadrature against the occupation law rather than by sampling (docs/win-candidates-11/probes/lock.py), so the rung ordering carries no Monte Carlo noise of its own: over direct averaging, conditional Monte Carlo alone is 3.128x, integrating the residual shock out instead is 3.151x, and integrating tau against its own law on top of conditional Monte Carlo is 56.592x -- a final step of 18.095x. The designed lever is the LAST one, which is the property P1 established matters: large margins come from an unequal last layer, not from composition depth. The bypass is bounded and that is what the corridor buys. wc9 established the obstruction: every moment of tau is available from a 2x2 matrix exponential (wincand.regime_occ_mgf), so a polynomial control variate in tau needs none of the law-building work, and on O1's smooth design the same move earned 10,041x and collapsed the entry. A ONE-SIDED trigger does not bound it here -- at tau >= 0.90 the control variate reaches 11.05x at degree 3 and 19.98x at the oracle degree against a designed 58.755x, a separation of only 2.94x. A CORRIDOR does: a compactly supported bump is what a polynomial fits worst, and at tau in [0.50, 0.70] the control variate reaches 3.78x at degree 3 and 6.49x at the oracle degree against a designed 56.592x -- a separation of 14.97x and 8.72x, which is P1's territory (22.8x) rather than O1's (0.0001x). Degrees whose monomial Gram matrix is past float resolution are REFUSED rather than clamped: one corridor in the first sweep reported a bypass of 1.1e+07x, which was a singular solve and not an estimator. The corridor costs the entry its atom and that is a deliberate trade. At tau >= 0.90 the atom carries 64.9% of the hinge and at tau >= 0.95 it carries 78.6%, which turns the entry into a correctness trap -- and batches 1 to 3 established that trap entries die, 18 of 18 by four mechanisms, while every win is an estimator entry. Excluded from the corridor the atom is still a recorded hazard with a measured cost: a solver that renormalises a recalled density to integrate to one over (0, T) is wrong by 1/(1 - 0.2019) = 1.2530, a SILENT 25.3% with no missing region to make it visible, against a 6% gate. The residual shock is NOT free to neglect, which is this entry's one structural improvement on P1. Integrating all of tau and the shock is deterministic in the path count and the two-count anti-hardcoding gate fails a deterministic functional as a `constant`, so the deepest LEGAL estimator leaves the shock sampled -- the same hazard L1, M1, N1, O1 and P1 carry, and which has never fired across 30 one-shot draws and 15 plans. But on P1 the deterministic route was 55x BETTER than the deepest sampling rung, so the gate was all that held it out. Here dropping the shock biases the functional by 3.982e-03, which is 36.1x WORSE than the deepest designed rung and caps that route at 1.57x over naive: a solver cannot both neglect the shock and claim the deep estimator. X is carried in its own units rather than in logs, unlike P1, because it can be: its kurtosis is 7.87, so the sample variance has a relative standard error of 2.6e-03 at a million paths against a 6% gate, and E[X(T)] = X0 e^{mu T} holds EXACTLY -- the shock is mean one and the -Sigma/2 compensator is exact conditional on the volatility path, so no occupation-time information enters the first moment at all. The margin is an authoring choice and the entry says so. docs/smooth-payoff-bypass/README.md section 12 established that what caps a removal is the share w the deepest estimator still SAMPLES, as `slack / sqrt(w)`, and that nothing integrated or projected exactly is capped at all. Here w = 3.122e-04 is set by one parameter, a_res = 0.08, and a polynomial control variate in the shock's own uniform annihilates even that (degree 6 earns 1.8e+06x on top of the designed rung, a quadrature floor and not a Monte Carlo error). So 56.592x is the DESIGNED ladder, not a ceiling, and the entry's claim is about which rung a solver reaches, not about the size of the number past it. Single-seed readings are noise and must not be read: the naive arm's p90/p10 spread is 10.93 over 24 seeds. Independent: varErr=0.3%, meanErr=0.1% [hinge:2.4e-06].

## Scheme coverage and efficiency

- Mean solver-evaluator iterations per problem (summed over plans): 6.0.
- Mean wall time per completed run: 24.5m; max 24.5m.
- Pipeline cost, 1 of 1 completed runs priced: **$8.88** total, $8.88 mean, $8.88 max.

## Failures and errors

No failures, overclaims, blow-ups, run errors, or unverifiable results.

## Kernel provenance vs the independent verdict

What the pipeline's own kernel says its score rests on (`provenance`, from `verifylib/kernel/score.py`), against what the harness's independent check found. The kernel never sees the ground truth these verdicts are computed from, so agreement here is evidence and disagreement is a finding.

| kernel provenance | UNDERCLAIM |
|---|---|
| analytic | 1 |

| problem | kernel score | provenance | tier | independent verdict |
|---|---|---|---|---|
| sde_regime_corridor_call | 9 | analytic | A | UNDERCLAIM |

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 0/1** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

| kernel provenance (per plan) | UNDERCLAIM |
|---|---|
| analytic | 3 |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_regime_corridor_call | 1-exact-chain-tau-law * | 9.0 | analytic | - | 0.000 | UNDERCLAIM |
| sde_regime_corridor_call | 2-milstein-conditional-mc | 9.0 | analytic | - | 0.007 | UNDERCLAIM |
| sde_regime_corridor_call | 3-euler-maruyama-pathwise | 9.0 | analytic | - | 0.177 | UNDERCLAIM |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Ten suites, ten baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9), `notable` (9), `notable-hardened` (9), `win-candidates` (9), `win-candidates-2` (2), `win-candidates-3` (3) and `win-candidates-4` (4) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. `notable-hardened` is those same nine scenarios restated without their interpretive scaffolding -- the name, the structure of the equation, what the grading measures, which decision matters -- and with a tighter gate on the two entries where one is resolvable; it is a *different benchmark*, never a correction of `notable`, and the two are never merged. A run records its arm; two arms are never merged. `win-candidates` (docs/sde-win-candidates.md) is nine SDE entries authored to the shapes a win-pattern analysis of the other suites predicted a structured pipeline would beat a single completion on, each with *both* of its candidate branches measured by a reference solver before any baseline ran -- so its gates sit between a measured obvious scheme and a measured better one rather than at a suite default. Its own denominator for the same reason: a one-shot screen of all nine passed all nine, and folding that into another suite's pass rate would move what that rate is quoted against. `win-candidates-2` (docs/sde-win-candidates-2.md) is the correction to the one thing that screen did not control for: batch 1's winning techniques were the techniques `references/sde_manual.md` prescribes by name, and the screen hands the baseline that manual, so every margin was measured against a baseline that had been told the answer. Batch 2 is authored where the manual is silent or misdirects instead, and its screen is read the other way round -- the signal is whether one-shot's submitted *scheme* varies across repetitions, so agreement across reps kills an entry rather than confirming it. Its own denominator because batch 1's 9/9 is a recorded result that must not move. `win-candidates-3` (docs/sde-win-candidates-2.md Group A) is batch 2's stiff-drift subset: three scalar entries with additive noise, so the backward Kolmogorov equation gives their moments to a spread of 1e-9 or better and no Monte-Carlo error enters the truth. All three are graded on the *stationary variance at the forced step*, which is what separates an exponential integrator that matches the Ornstein-Uhlenbeck variance over the step from naive operator splitting -- the latter is wrong by 2 a h / (1 - e^{-2 a h}), a factor of 4.07 at a h = 2, even when the drift flow it splits off is exact. Each entry's mean gate is set deliberately loose, because on two of the three the mean does *not* separate the branches and on one of them the wrong scheme has the better mean. Its own denominator so that batch 2's recorded 2-entry screen cannot move. `win-candidates-4` (docs/win-candidates-4/) is batch 3, authored once `win-candidates-3`'s discriminator had been measured *unenforceable*: the graded `dt` bounds only the outer iteration, and 14 of 18 naked solvers set `h = dt/M` with M chosen expressly to remove the stiffness, so the property those entries were built on was deleted rather than met. Batch 3 therefore drops step-size discriminators entirely. Each of its four entries states the process in a form that fixes it uniquely -- a divergence-form generator, a Stratonovich interpretation clause, a probability-flux Fokker-Planck equation -- and the plausible derivation drops one term, usually a noise-induced drift `(1/2) D'` or a conversion term `(1/2) sigma sigma'`. A solver that drops it is a *correct integrator of the wrong SDE*, so its error is structural: measured, D01's wrong branch is 111.4% off on the mean at the forced step, 114.6% with 25 internal substeps and essentially unchanged with 200. Refinement cannot reach it, which is the property batch 2 lacked. D03 is a deliberate *presentation control* on D01 -- the same mathematics under a different statement, with gates matched on purpose -- and D04 is a *route* control whose statement requires no derivation at all, so that a failure there measures whether the sophisticated route is punished rather than whether the mathematics is hard. Its own denominator so that batch 2's recorded 3-entry screen cannot move.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 1 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
