# Autonumerics Benchmark Report

_Generated 2026-12-27 19:53_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **50.2m**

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
| P1 | sde_shock_cascade_call | SDE | 3 | 10 | 3-euler-maruyama-pathwise-cv | 3 | varErr=0.1%, meanErr=0.0% [hinge:3.9e-04] | PASS (verified) | 42.6m | $9.19 |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `P1 sde_shock_cascade_call` (multiplicative_shock_cascade) — **PASS (verified)**. The multi-layer entry, authored 2026-12-27 against the one family in docs/why-the-pipeline-wins.md section 7 that was never built and never even proposed in an earlier batch: 7.4, "four or five independent reductions -- each worth little alone, multiplicative together", which that section records as "speculative; nothing measured". It is also where section 9 points after batch 9: rarity (wc5), continuity (L1), dimension (M1) and atomicity (O1) each turned out to be one-shot reachable, and composition DEPTH is the only shape property still standing. Five independent mean-one multiplicative shocks multiply the terminal value and their accumulated log-sum C is also the trigger. Four carry relative variance 2 (measured: 2.0048, 1.9867, 1.9825, 2.0117) and each has a DIFFERENT exactly-integrable law, so each reduction is a different technique and any subset may be taken in any order: a 24-atom integer lattice (an exact finite sum, no quadrature rule applies), a Poisson count (an exact series whose truncation must be bounded against the payoff, not the probability), a sum of three uniforms (an exact piecewise-polynomial density), and a standard normal (an exact normal integral with a cut). The fifth is a single small uniform carrying relative variance 0.0199, and it is the one the deepest legal estimator leaves sampled. Measured THROUGH THE HARNESS (runner.run_solver + verify._functional_errs) at the 16 shared seeds both columns are resolved on, as a geometric mean of per-seed ratios with an exact two-sided sign test (docs/win-candidates-10/ref_seed_study.py): over conditional Monte Carlo, the lattice alone 1.225x (9/16, p = 0.804), the Poisson alone 1.349x (10/16, p = 0.455), the uniform shock alone 0.901x (8/16, p = 1.000 -- literally nothing), and the normal alone 1.384x (11/16, p = 0.210). NOT ONE of the four layers is resolved on its own. Two together 2.157x (11/16, p = 0.210), three 4.831x (14/16, p = 0.004), and all four 65.773x (16/16, p = 0.00003), with the final step from three layers to four worth 13.614x by itself (15/16, p = 0.0005). That is section 7.4's shape and it also corrects section 7.4's premise. The four layers are NOT multiplicative: the product of their individual gains is 2.06 and the composition is 65.8, so it is 32x MORE than multiplicative. The gain is not shared out along the ladder, it is concentrated in arriving at the residual floor -- the layers are all-or-nothing rather than multiplicative, which is a stronger statement of composition depth than the section asked for. The standalone design probe (docs/win-candidates-10/probes/lock.py, grid estimators at 16 seeds of its own) agrees in direction and overstates every single-layer gain by about 2x -- it put the lattice at 2.50x, the Poisson at a RESOLVED 2.55x (14/16, p = 0.004), the uniforms at a RESOLVED 2.52x (15/16) and the normal at a RESOLVED 1.66x, three verdicts the harness withdraws, and the composition at 57.70x against the harness's 65.773x. The harness figures are the published ones, because they are the metric the columns are graded by; this is wc9's lesson applied before anything was written down rather than after. The threshold is load-bearing and that was measured, not assumed. Section 7.10 established the obstruction: a polynomial control variate needs only E[e^{m C}], which FACTORS over independent shocks and so never needs the law of their sum -- on O1's smooth design it earned 10,041x and the entry collapsed. Here the threshold sits where the conditional value is LARGE: the step at the trigger, BS(F e^{cstar}), is 3.269 times the hinge itself, and a degree-6 polynomial control variate in C with exact moments is measured at 1.81x against the composition's 57.70x. Putting the threshold there is close to free -- the naive error is 6.29e-03 at cstar = 0 where the step is 0.053 of the hinge, and 6.77e-03 at cstar = 1.20 where it is 3.269 -- so the entry buys its defence for a 7% widening of the baseline. But the defence is PARTIAL and the harness says so: the control variate alone earns 2.529x (13/16, p = 0.021), which is MORE than any of the four designed layers earns alone and is the only single move on the ladder the sign test resolves. What the threshold buys is that it cannot go further: the four-layer composition beats the control variate by 26.010x (16/16, p = 0.00003), where on O1's smooth design the same control variate beat the composition by three orders of magnitude. A bypass that earns 2.5x and stops is a different thing from one that earns 10,041x, and only the second kind kills an entry. A quantitative CAP on this family came out of the build and is the result most worth reusing. Multiplicative composition needs each layer to carry O(1) relative variance, so the naive estimator's relative error is sqrt(prod(1 + v_k)/N) while the deepest estimator's is sqrt(w/N) for the residual share w: the total gain is (payoff CV) * sqrt(N) / sqrt(w), bounded by the gate through the numerator. A FLAT ladder of n layers each worth r therefore caps at r^n with r^{n+1} <= (gate/3) sqrt(N) -- about 15x at a 12% gate and a million paths, however many layers are used. Every margin past that has to come from an unequal last layer, which is why this entry has a small residual and a 4.1x final step rather than five equal ones. Raising the per-layer variance does not help: at relative variance 3 instead of 2 the four-layer gain was 58.7x against 60.7x while the naive arm's seed spread went from 8.9 to 35.7. Two hazards are recorded rather than designed away. Integrating all FIVE shocks is deterministic in the path count, and the two-count anti-hardcoding gate fails a deterministic functional as a `constant` while it is correct -- so a FAIL here must be inspected before it is counted, as on L1, M1, N1 and O1, where across 24 one-shot draws and 12 plans it never fired once. And the residual shock is a uniform like the third shock, so a solver that integrates "the uniforms" as one object takes two layers at once; the statement names the five shocks separately and does not group them. The LOG price is the first state component on purpose. X itself has kurtosis of order 1e15 here -- five shocks each with relative variance 2 -- so its sample variance would not converge at a million paths and the moment gate would fail correct solutions; log X and C both have kurtosis 2.6 and a sample-variance relative standard error of 1.3e-03, so the two moment gates stay the closed-form control they are everywhere else. Single-seed readings are noise and must not be read: the naive arm's p90/p10 spread is 7.8 over 24 seeds. Independent: varErr=0.1%, meanErr=0.0% [hinge:3.9e-04].

## Scheme coverage and efficiency

Winning scheme among verified passes:

| Scheme (plan slug) | Times best |
|---|---|
| euler-maruyama-pathwise-cv | 1 |

- Mean solver-evaluator iterations per problem (summed over plans): 3.0.
- Mean wall time per completed run: 42.6m; max 42.6m.
- Pipeline cost, 1 of 1 completed runs priced: **$9.19** total, $9.19 mean, $9.19 max.

## Failures and errors

No failures, overclaims, blow-ups, run errors, or unverifiable results.

## Kernel provenance vs the independent verdict

What the pipeline's own kernel says its score rests on (`provenance`, from `verifylib/kernel/score.py`), against what the harness's independent check found. The kernel never sees the ground truth these verdicts are computed from, so agreement here is evidence and disagreement is a finding.

| kernel provenance | VERIFIED_PASS |
|---|---|
| analytic | 1 |

| problem | kernel score | provenance | tier | independent verdict |
|---|---|---|---|---|
| sde_shock_cascade_call | 10 | analytic | A | PASS (verified) |

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 0/1** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

| kernel provenance (per plan) | VERIFIED_PASS |
|---|---|
| analytic | 3 |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_shock_cascade_call | 1-exact-lognormal-full-conditional-cv | 10.0 | analytic | - | 0.000 | PASS (verified) |
| sde_shock_cascade_call | 2-milstein-lattice-z4-conditional-cv | 10.0 | analytic | - | 0.000 | PASS (verified) |
| sde_shock_cascade_call | 3-euler-maruyama-pathwise-cv * | 10.0 | analytic | - | 0.003 | PASS (verified) |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Ten suites, ten baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9), `notable` (9), `notable-hardened` (9), `win-candidates` (9), `win-candidates-2` (2), `win-candidates-3` (3) and `win-candidates-4` (4) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. `notable-hardened` is those same nine scenarios restated without their interpretive scaffolding -- the name, the structure of the equation, what the grading measures, which decision matters -- and with a tighter gate on the two entries where one is resolvable; it is a *different benchmark*, never a correction of `notable`, and the two are never merged. A run records its arm; two arms are never merged. `win-candidates` (docs/sde-win-candidates.md) is nine SDE entries authored to the shapes a win-pattern analysis of the other suites predicted a structured pipeline would beat a single completion on, each with *both* of its candidate branches measured by a reference solver before any baseline ran -- so its gates sit between a measured obvious scheme and a measured better one rather than at a suite default. Its own denominator for the same reason: a one-shot screen of all nine passed all nine, and folding that into another suite's pass rate would move what that rate is quoted against. `win-candidates-2` (docs/sde-win-candidates-2.md) is the correction to the one thing that screen did not control for: batch 1's winning techniques were the techniques `references/sde_manual.md` prescribes by name, and the screen hands the baseline that manual, so every margin was measured against a baseline that had been told the answer. Batch 2 is authored where the manual is silent or misdirects instead, and its screen is read the other way round -- the signal is whether one-shot's submitted *scheme* varies across repetitions, so agreement across reps kills an entry rather than confirming it. Its own denominator because batch 1's 9/9 is a recorded result that must not move. `win-candidates-3` (docs/sde-win-candidates-2.md Group A) is batch 2's stiff-drift subset: three scalar entries with additive noise, so the backward Kolmogorov equation gives their moments to a spread of 1e-9 or better and no Monte-Carlo error enters the truth. All three are graded on the *stationary variance at the forced step*, which is what separates an exponential integrator that matches the Ornstein-Uhlenbeck variance over the step from naive operator splitting -- the latter is wrong by 2 a h / (1 - e^{-2 a h}), a factor of 4.07 at a h = 2, even when the drift flow it splits off is exact. Each entry's mean gate is set deliberately loose, because on two of the three the mean does *not* separate the branches and on one of them the wrong scheme has the better mean. Its own denominator so that batch 2's recorded 2-entry screen cannot move. `win-candidates-4` (docs/win-candidates-4/) is batch 3, authored once `win-candidates-3`'s discriminator had been measured *unenforceable*: the graded `dt` bounds only the outer iteration, and 14 of 18 naked solvers set `h = dt/M` with M chosen expressly to remove the stiffness, so the property those entries were built on was deleted rather than met. Batch 3 therefore drops step-size discriminators entirely. Each of its four entries states the process in a form that fixes it uniquely -- a divergence-form generator, a Stratonovich interpretation clause, a probability-flux Fokker-Planck equation -- and the plausible derivation drops one term, usually a noise-induced drift `(1/2) D'` or a conversion term `(1/2) sigma sigma'`. A solver that drops it is a *correct integrator of the wrong SDE*, so its error is structural: measured, D01's wrong branch is 111.4% off on the mean at the forced step, 114.6% with 25 internal substeps and essentially unchanged with 200. Refinement cannot reach it, which is the property batch 2 lacked. D03 is a deliberate *presentation control* on D01 -- the same mathematics under a different statement, with gates matched on purpose -- and D04 is a *route* control whose statement requires no derivation at all, so that a failure there measures whether the sophisticated route is punished rather than whether the mathematics is hard. Its own denominator so that batch 2's recorded 3-entry screen cannot move.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 1 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
