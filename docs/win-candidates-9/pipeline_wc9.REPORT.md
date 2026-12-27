# Autonumerics Benchmark Report

_Generated 2026-12-27 02:36_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **83.8m**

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
| O1 | sde_lattice_vol_call | SDE | 3 | 10 | 1-conditional-lattice-collapse-cv | 3 | varErr=0.2%, meanErr=0.0% [hinge:2.3e-05] | PASS (verified) | 55.7m | $8.84 |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `O1 sde_lattice_vol_call` (vol_mixture_latent) — **PASS (verified)**. The atomic-lattice entry, authored 2026-12-27 against the one direction N1 left open (docs/why-the-pipeline-wins.md section 7.7, second bullet): a reduction that is NOT quadrature-shaped. N1 claimed that bullet and its own section 7.9 withdrew the claim -- its non-recallable jump convolution turned out to be worth nothing once the Poisson count was summed out (1.24x, 10/16, p = 0.455) -- so the bullet has never been answered. Here the quarterly variance is a 64-ATOM lattice plus a small continuous perturbation. The atoms are arithmetic, so the four-quarter sum depends on the configuration only through the integer index sum and its law is the four-fold DISCRETE CONVOLUTION of the weight vector: 253 atoms where the configuration tensor has 64^4 = 16,777,216. No quadrature rule applies to an atomic measure, and the weights are deliberately non-smooth in the index (2 + (j*j mod 23); successive-difference RMS is 1.46 times the vector's own), which closes the continuous-density approximation that would otherwise recover L1's and M1's machinery. The threshold on V is load-bearing and was measured, not assumed. Two earlier designs were built and discarded at $0 first. (i) With the payoff SMOOTH in V, collapsing the lattice is capped at 1.20x-1.48x -- section 7.2's cap 1/sqrt(1 - share) again, because collapsing an atomic latent exactly IS perfect stratification of it and removes its share and nothing else. (ii) Worse, a degree-6 polynomial control variate in V, whose moments need only E[u^m] -- a 64-term sum over the atoms, never the law of the sum -- then earns 10,041x against the collapse's 5.97x, so the lattice is not load-bearing at all. Moments of sums factor through the components; laws of sums do not. A discrete trigger on the configuration does not fix this either: stratifying on a regime count and running a per-stratum control variate with SUB-POPULATION moments reaches 70,999x-244,299x. Only a step in the scalar itself resists a polynomial, and that is the entry. Measured through the HARNESS (runner.run_solver + verify._functional_errs) at the 16 shared seeds both columns are resolved on, as a geometric mean of per-seed ratios with an exact two-sided sign test (docs/win-candidates-9/ref_seed_study.py): conditioning on the latents over the direct average 1.77x (11/16, p = 0.210, which the sign test does NOT resolve); the degree-6 control variate ALONE 4.53x (14/16, p = 0.004); the lattice collapse alone 14.02x (16/16, p = 0.00003); the control variate GIVEN the collapse 11.92x (15/16, p = 0.0005); the collapse GIVEN the control variate 36.93x (15/16); and the two together 167.13x (16/16) with stratification in place of the control variate 195.64x (16/16). The standalone probe at 24 seeds of its own (docs/win-candidates-9/probes/study.py) agrees in direction and disagrees on two rungs: it put the conditional-MC lever at a RESOLVED 3.00x (18/24, p = 0.023) and the control variate alone at an UNRESOLVED 2.56x (17/24, p = 0.064), both of which the harness reverses. The harness figures are the published ones, because they are the metric the columns are graded by. The composition is the content, and its mechanism is new to the corpus: collapsing the lattice replaces one sharp indicator in V by a sum of 253 small steps, which is nearly smooth in the continuous latent -- so the collapse does not merely remove variance, it REGULARISES the integrand, and that is why the same control variate is worth 4.53x before it and 11.92x after. The amplification is real but it is 2.6x, not the 5.0x the probe suggested, and the control variate alone is NOT worth nothing: that framing was the probe's and the harness withdraws it. Two hazards are recorded rather than designed away. Collapsing the lattice and ALSO integrating the four continuous latents by Gauss-Legendre is deterministic in the path count, and the two-count anti-hardcoding gate fails a deterministic functional as a `constant` while it is correct -- `hazard-quadrature` is seed-invariant at 2.756e-05 across all 24 seeds, so a FAIL here must be inspected before it is counted, as on L1, M1 and N1 where it never fired. Unlike those three, this entry PENALISES that route: the threshold makes the integrand kinked in each latent at locations the solver does not know, so the deterministic rule is 4.2x less accurate than the collapse-plus-control-variate estimator and 5.8x less accurate than the collapse-plus-stratification one, both of which sample. A solver therefore has no accuracy reason to take the deterministic route. And Euler-Maruyama at the graded 100 steps is not a discriminator either: the law is exactly samplable and V is a finite sum of per-quarter terms, so the harness-graded Euler median (2.922e-03) sits ALONGSIDE the direct average's (2.852e-03) rather than below it. The moment gates are closed form and exact and remain a pure control. Single-seed readings are noise and must not be read: at seed 1000 the conditional estimator draws 6.429e-05 against its own median of 9.617e-04, a 15.0x misread, and that draw alone made the collapse look worth 2.9x where 16 paired seeds put it at 14.02x. Independent: varErr=0.2%, meanErr=0.0% [hinge:2.3e-05].

## Scheme coverage and efficiency

Winning scheme among verified passes:

| Scheme (plan slug) | Times best |
|---|---|
| conditional-lattice-collapse-cv | 1 |

- Mean solver-evaluator iterations per problem (summed over plans): 3.0.
- Mean wall time per completed run: 55.7m; max 55.7m.
- Pipeline cost, 1 of 1 completed runs priced: **$8.84** total, $8.84 mean, $8.84 max.

## Failures and errors

No failures, overclaims, blow-ups, run errors, or unverifiable results.

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 0/1** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

| kernel provenance (per plan) | VERIFIED_PASS |
|---|---|
| analytic | 3 |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_lattice_vol_call | 1-conditional-lattice-collapse-cv * | 10.0 | analytic | - | 0.000 | PASS (verified) |
| sde_lattice_vol_call | 2-milstein-cv | 10.0 | analytic | - | 0.054 | PASS (verified) |
| sde_lattice_vol_call | 3-euler-maruyama | 10.0 | analytic | - | 0.032 | PASS (verified) |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Ten suites, ten baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9), `notable` (9), `notable-hardened` (9), `win-candidates` (9), `win-candidates-2` (2), `win-candidates-3` (3) and `win-candidates-4` (4) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. `notable-hardened` is those same nine scenarios restated without their interpretive scaffolding -- the name, the structure of the equation, what the grading measures, which decision matters -- and with a tighter gate on the two entries where one is resolvable; it is a *different benchmark*, never a correction of `notable`, and the two are never merged. A run records its arm; two arms are never merged. `win-candidates` (docs/sde-win-candidates.md) is nine SDE entries authored to the shapes a win-pattern analysis of the other suites predicted a structured pipeline would beat a single completion on, each with *both* of its candidate branches measured by a reference solver before any baseline ran -- so its gates sit between a measured obvious scheme and a measured better one rather than at a suite default. Its own denominator for the same reason: a one-shot screen of all nine passed all nine, and folding that into another suite's pass rate would move what that rate is quoted against. `win-candidates-2` (docs/sde-win-candidates-2.md) is the correction to the one thing that screen did not control for: batch 1's winning techniques were the techniques `references/sde_manual.md` prescribes by name, and the screen hands the baseline that manual, so every margin was measured against a baseline that had been told the answer. Batch 2 is authored where the manual is silent or misdirects instead, and its screen is read the other way round -- the signal is whether one-shot's submitted *scheme* varies across repetitions, so agreement across reps kills an entry rather than confirming it. Its own denominator because batch 1's 9/9 is a recorded result that must not move. `win-candidates-3` (docs/sde-win-candidates-2.md Group A) is batch 2's stiff-drift subset: three scalar entries with additive noise, so the backward Kolmogorov equation gives their moments to a spread of 1e-9 or better and no Monte-Carlo error enters the truth. All three are graded on the *stationary variance at the forced step*, which is what separates an exponential integrator that matches the Ornstein-Uhlenbeck variance over the step from naive operator splitting -- the latter is wrong by 2 a h / (1 - e^{-2 a h}), a factor of 4.07 at a h = 2, even when the drift flow it splits off is exact. Each entry's mean gate is set deliberately loose, because on two of the three the mean does *not* separate the branches and on one of them the wrong scheme has the better mean. Its own denominator so that batch 2's recorded 2-entry screen cannot move. `win-candidates-4` (docs/win-candidates-4/) is batch 3, authored once `win-candidates-3`'s discriminator had been measured *unenforceable*: the graded `dt` bounds only the outer iteration, and 14 of 18 naked solvers set `h = dt/M` with M chosen expressly to remove the stiffness, so the property those entries were built on was deleted rather than met. Batch 3 therefore drops step-size discriminators entirely. Each of its four entries states the process in a form that fixes it uniquely -- a divergence-form generator, a Stratonovich interpretation clause, a probability-flux Fokker-Planck equation -- and the plausible derivation drops one term, usually a noise-induced drift `(1/2) D'` or a conversion term `(1/2) sigma sigma'`. A solver that drops it is a *correct integrator of the wrong SDE*, so its error is structural: measured, D01's wrong branch is 111.4% off on the mean at the forced step, 114.6% with 25 internal substeps and essentially unchanged with 200. Refinement cannot reach it, which is the property batch 2 lacked. D03 is a deliberate *presentation control* on D01 -- the same mathematics under a different statement, with gates matched on purpose -- and D04 is a *route* control whose statement requires no derivation at all, so that a failure there measures whether the sophisticated route is punished rather than whether the mathematics is hard. Its own denominator so that batch 2's recorded 3-entry screen cannot move.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 1 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
