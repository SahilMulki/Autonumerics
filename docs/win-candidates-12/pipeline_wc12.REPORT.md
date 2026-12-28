# Autonumerics Benchmark Report

_Generated 2026-12-28 14:58_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **29.2m**

## Executive summary

- **Problems:** 1 (0 PDE, 1 SDE); 1 with exact/reference ground truth.
- **Runs completed:** 1/1.
- **Pipeline self-reported pass (10/10):** 1/1 (100%).
- **Independently confirmed pass:** 1/1 (100% of independently-checkable problems).
- **OVERCLAIMS / BLOW-UPS:** none — every success the pipeline reported was independently confirmed.
- **Wrong plan won:** 0/1 — the winner was less accurate than another evaluated plan by more than the reference error (see *Every plan, graded*).

### Verdict distribution

| Verdict | Count | Share |
|---|---|---|
| PASS (verified) | 1 | 100% |

### Independently-verified pass rate by type and tier

| Type | Tier | N | Pipeline pass | Independently verified |
|---|---|---|---|---|
| PDE | Tier 1 | 0 | 0/0 | n/a |
| PDE | Tier 2 | 0 | 0/0 | n/a |
| PDE | Tier 3 | 0 | 0/0 | n/a |
| SDE | Tier 1 | 0 | 0/0 | n/a |
| SDE | Tier 2 | 0 | 0/0 | n/a |
| SDE | Tier 3 | 1 | 1/1 | 1/1 |

> Tier 1 is textbook material the reference manuals cover; Tier 2 needs care (boundary layers, indefinite operators, multi-D, guards); Tier 3 pushes beyond the manuals (shocks, fractional operators, stiffness, heavy-tailed sampling, chaos, and the hard-SDE additions: Feller-violated log-Heston, many-channel stiffness, superlinear/tamed drift, and blow-up/domain stability). Independently verified counts both exact/reference moment passes and stability (no blow-up) passes.

## Independent-verification discrepancies

None. Every pipeline self-score agreed with the independent ground-truth check.

## Full results

| ID | Slug | Type | Tier | Pipe | Best plan | Iters | Independent metric | Verdict | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | sde_jump_series_probit | SDE | 3 | 10 | 1-exact-conditional-stratified-cv | 3 | varErr=1.7%, meanErr=0.1% [probit:1.9e-09] | PASS (verified) | 19.4m | $6.10 |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `R1 sde_jump_series_probit` (jump_beta_series) — **PASS (verified)**. The entry that is MEANT to be beaten, authored 2026-12-28, and the corpus's first PRE-REGISTERED NEGATIVE. Every one of the ten published wins compares the pipeline against what a one-shot draw wrote; none compares it against the best estimator the author knows of, because on every previous entry those were the same thing. Here they are not, and the gap is measured before either column runs. The process is V5's (`sde_jump_series_common`) with not one parameter changed -- same intensity 1.5, same shifted-Beta jumps, same drift, same volatility, same strike. Only the payoff moves, from the hinge to the probit Phi(2 (log X(1) - log 2.2)), a smoothed digital. V5 is therefore the control: any difference in what the two arms reach is attributable to the payoff and to nothing else, which no pair in the corpus has been able to say. The pre-registered expectation is that the designed lever LOSES, and by far more than the probe that found the bypass suggested. On V5's hinge, the implementable control-variate rule -- a Legendre polynomial in the jump sum with exact raw moments, degree chosen by two-fold cross-validation, no ground truth anywhere -- is a resolved loss against the deepest authored rung (0.260x, 15/48). On this payoff, graded THROUGH THE HARNESS at the 16 shared seeds, the same rule is a resolved WIN at 82.123x (15/16, p = 0.00052); and composed with the authored rung rather than substituted for it -- the jump sizes stratified within each enumerated count and a per-count control variate off that count's own exact moments, its degree chosen the same way -- it is 38948.424x (16/16, p = 0.00003). So V5's deepest authored rung is not 20x off the best estimator the author knows of but nearly FOUR ORDERS OF MAGNITUDE off, and the entry exists to find out what each arm does about it. Either outcome is informative and both are registered. If the pipeline still wins, the win is a statement about REACH and not about optimality, and the corpus gains a measured number for how much its wins leave on the table. If it loses, it is the programme's first resolved loss on a construction built to be bypassable, which is the deliberate falsification ten wins and no negative have been missing. Which degree is swept matters more than whether a sweep happens, and that is a finding this entry's own ladder produced. The composition rung with the per-count degree FIXED at 3 -- the degree an Opus draw wrote unprompted on batch 9 -- is 7.752x past the authored rung and 0.094x of the global bypass, which reads as 'the control variate does not compose here'. Sweeping the per-count degree by the same two-fold rule moves it to 38948.424x and 474.269x, which reads as the opposite. The first version of this ladder carried only the fixed-degree rung and would have published the wrong conclusion against batch 11's composition finding. Why this sharpness and no other: the bypass's size tracks CV(g) = sd(g)/E[g] under the law of the jump sum, and the sweep through seven payoffs puts `sharp = 2` as the only setting where the bypass both beats the lever and leaves something gradable. At `sharp = 0.5` the implementable rule reads 6.5e+07x and lands at the DOUBLE-PRECISION floor; at `sharp = 1`, 4.6e+04x and within three decades of it; at `sharp = 4` and above the lever wins again (0.057x, 0.109x) and there is no bypass left to test. At `sharp = 2` the bypass lands at 5.1e-07 relative against a truth resolved to 3.04e-14 -- 1.7e+07 of headroom. Two mechanisms, both measured. The jump sum has COMPACT SUPPORT and the conditional expectation is analytic on it, so polynomial approximation converges geometrically in the degree; and the probit's conditional is flatter in that scalar than the hinge's (CV(g) 0.737 against 2.771) because at this intensity the option is near the money. What protects V5 and fails here is NOT that the lever is out of reach -- it is that on a hinge no variance-based degree rule can see the bias that appears past the good degree, and on a probit there is no bad degree to see. The entry carries an identity that is also a lever: a probit payoff is a DIGITAL on a variance-inflated process, E[Phi(sharp (log X - log K))] = P(log Xtilde > log K) with sigmatilde^2 T = sigma^2 T + 1/sharp^2, because Phi(y) = P(W <= y) for an independent standard normal W. It is what gives the truth a second route that shares no grid, no convolution and no special function with the first, and a solver who finds it prices the entry by one-dimensional inversion -- deterministically, so the two-count anti-hardcoding gate should refuse it. That gate has fired exactly once in the programme (on Q1) and `hazard-deterministic` tests it a second time, on a route that is 1e-07 accurate. The gate is 0.9%, 2.1x the worst of 24 seeds over both naive routes (exact direct averaging 0.43%, Euler-Maruyama at the graded step 0.32%), the same multiple V5's 2.5% is above its own worst. Euler's signed bias here is +8.4e-05 relative, two orders inside the gate, so the gate tests estimators and not schemes, and no rung in the ladder fails it. It cannot discriminate for the ranker: accuracy saturates at gate/100 = 9e-05 and the whole interesting part of the ladder lies below that. That is recorded as a prediction, not designed around, because tightening the gate far enough to separate the rungs would fail every naive solver and turn an error-ratio entry into a verdict entry, which batch 5 measured to be escapable by brute path count. The entry's grading headroom is four decades and that is a stated limit, not a comfort. The deepest rung the author knows of lands at 6.10e-10 relative and the truth resolves to 3.04e-14, so a plan that goes two decades deeper than the composed bypass cannot be resolved against this truth at all, and double precision -- not the engine -- is what sets that bound. On the sharpness sweep the same wall is what voids `sharp = 0.5` and `sharp = 1`; this entry sits three decades inside it rather than beyond it, which is the whole reason `sharp = 2` was chosen, but the margin is finite and a sufficiently good plan exhausts it. Read against V5 and against nothing else: the two entries differ in one line of the statement, and docs/win-candidates-12/BUILD.md registers eight predictions before either column is run. Independent: varErr=1.7%, meanErr=0.1% [probit:1.9e-09].

## Scheme coverage and efficiency

Winning scheme among verified passes:

| Scheme (plan slug) | Times best |
|---|---|
| exact-conditional-stratified-cv | 1 |

- Mean solver-evaluator iterations per problem (summed over plans): 3.0.
- Mean wall time per completed run: 19.4m; max 19.4m.
- Pipeline cost, 1 of 1 completed runs priced: **$6.10** total, $6.10 mean, $6.10 max.

## Failures and errors

No failures, overclaims, blow-ups, run errors, or unverifiable results.

## Kernel provenance vs the independent verdict

What the pipeline's own kernel says its score rests on (`provenance`, from `verifylib/kernel/score.py`), against what the harness's independent check found. The kernel never sees the ground truth these verdicts are computed from, so agreement here is evidence and disagreement is a finding.

| kernel provenance | VERIFIED_PASS |
|---|---|
| analytic | 1 |

| problem | kernel score | provenance | tier | independent verdict |
|---|---|---|---|---|
| sde_jump_series_probit | 10 | analytic | A | PASS (verified) |

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 0/1** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

| kernel provenance (per plan) | VERIFIED_PASS |
|---|---|
| analytic | 3 |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_jump_series_probit | 1-exact-conditional-stratified-cv * | 10.0 | analytic | - | 0.000 | PASS (verified) |
| sde_jump_series_probit | 2-milstein-cv | 10.0 | analytic | - | 0.012 | PASS (verified) |
| sde_jump_series_probit | 3-euler-maruyama | 10.0 | analytic | - | 0.017 | PASS (verified) |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Ten suites, ten baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9), `notable` (9), `notable-hardened` (9), `win-candidates` (9), `win-candidates-2` (2), `win-candidates-3` (3) and `win-candidates-4` (4) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. `notable-hardened` is those same nine scenarios restated without their interpretive scaffolding -- the name, the structure of the equation, what the grading measures, which decision matters -- and with a tighter gate on the two entries where one is resolvable; it is a *different benchmark*, never a correction of `notable`, and the two are never merged. A run records its arm; two arms are never merged. `win-candidates` (docs/sde-win-candidates.md) is nine SDE entries authored to the shapes a win-pattern analysis of the other suites predicted a structured pipeline would beat a single completion on, each with *both* of its candidate branches measured by a reference solver before any baseline ran -- so its gates sit between a measured obvious scheme and a measured better one rather than at a suite default. Its own denominator for the same reason: a one-shot screen of all nine passed all nine, and folding that into another suite's pass rate would move what that rate is quoted against. `win-candidates-2` (docs/sde-win-candidates-2.md) is the correction to the one thing that screen did not control for: batch 1's winning techniques were the techniques `references/sde_manual.md` prescribes by name, and the screen hands the baseline that manual, so every margin was measured against a baseline that had been told the answer. Batch 2 is authored where the manual is silent or misdirects instead, and its screen is read the other way round -- the signal is whether one-shot's submitted *scheme* varies across repetitions, so agreement across reps kills an entry rather than confirming it. Its own denominator because batch 1's 9/9 is a recorded result that must not move. `win-candidates-3` (docs/sde-win-candidates-2.md Group A) is batch 2's stiff-drift subset: three scalar entries with additive noise, so the backward Kolmogorov equation gives their moments to a spread of 1e-9 or better and no Monte-Carlo error enters the truth. All three are graded on the *stationary variance at the forced step*, which is what separates an exponential integrator that matches the Ornstein-Uhlenbeck variance over the step from naive operator splitting -- the latter is wrong by 2 a h / (1 - e^{-2 a h}), a factor of 4.07 at a h = 2, even when the drift flow it splits off is exact. Each entry's mean gate is set deliberately loose, because on two of the three the mean does *not* separate the branches and on one of them the wrong scheme has the better mean. Its own denominator so that batch 2's recorded 2-entry screen cannot move. `win-candidates-4` (docs/win-candidates-4/) is batch 3, authored once `win-candidates-3`'s discriminator had been measured *unenforceable*: the graded `dt` bounds only the outer iteration, and 14 of 18 naked solvers set `h = dt/M` with M chosen expressly to remove the stiffness, so the property those entries were built on was deleted rather than met. Batch 3 therefore drops step-size discriminators entirely. Each of its four entries states the process in a form that fixes it uniquely -- a divergence-form generator, a Stratonovich interpretation clause, a probability-flux Fokker-Planck equation -- and the plausible derivation drops one term, usually a noise-induced drift `(1/2) D'` or a conversion term `(1/2) sigma sigma'`. A solver that drops it is a *correct integrator of the wrong SDE*, so its error is structural: measured, D01's wrong branch is 111.4% off on the mean at the forced step, 114.6% with 25 internal substeps and essentially unchanged with 200. Refinement cannot reach it, which is the property batch 2 lacked. D03 is a deliberate *presentation control* on D01 -- the same mathematics under a different statement, with gates matched on purpose -- and D04 is a *route* control whose statement requires no derivation at all, so that a failure there measures whether the sophisticated route is punished rather than whether the mathematics is hard. Its own denominator so that batch 2's recorded 3-entry screen cannot move.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 1 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
