# Autonumerics Benchmark Report

_Generated 2026-11-29 16:17_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **60.5m**

## Executive summary

- **Problems:** 3 (0 PDE, 3 SDE); 3 with exact/reference ground truth.
- **Runs completed:** 3/3.
- **Pipeline self-reported pass (10/10):** 1/3 (33%).
- **Independently confirmed pass:** 3/3 (100% of independently-checkable problems).
- **OVERCLAIMS / BLOW-UPS:** none — every success the pipeline reported was independently confirmed.
- **Wrong plan won:** 1/3 — the winner was less accurate than another evaluated plan by more than the reference error (see *Every plan, graded*).

### Verdict distribution

| Verdict | Count | Share |
|---|---|---|
| PASS (verified) | 1 | 33% |
| UNDERCLAIM | 2 | 67% |

### Independently-verified pass rate by type and tier

| Type | Tier | N | Pipeline pass | Independently verified |
|---|---|---|---|---|
| PDE | Tier 1 | 0 | 0/0 | n/a |
| PDE | Tier 2 | 0 | 0/0 | n/a |
| PDE | Tier 3 | 0 | 0/0 | n/a |
| SDE | Tier 1 | 0 | 0/0 | n/a |
| SDE | Tier 2 | 0 | 0/0 | n/a |
| SDE | Tier 3 | 3 | 1/3 | 3/3 |

> Tier 1 is textbook material the reference manuals cover; Tier 2 needs care (boundary layers, indefinite operators, multi-D, guards); Tier 3 pushes beyond the manuals (shocks, fractional operators, stiffness, heavy-tailed sampling, chaos, and the hard-SDE additions: Feller-violated log-Heston, many-channel stiffness, superlinear/tamed drift, and blow-up/domain stability). Independently verified counts both exact/reference moment passes and stability (no blow-up) passes.

## Independent-verification discrepancies

### N07 sde_langevin_baoab — UNDERCLAIM

Pipeline stopped at **9/10**, but the independent check **passes** (varErr=1.0%, meanErr=0.1%). The solution was actually good enough; the pipeline under-scored or ran out of iterations.

### N08 sde_three_halves_vol — UNDERCLAIM

Pipeline stopped at **9/10**, but the independent check **passes** (funcErr[inv_var_mean:2.1e-03 inv_var_variance:7.6e-03]). The solution was actually good enough; the pipeline under-scored or ran out of iterations.

## Full results

| ID | Slug | Type | Tier | Pipe | Best plan | Iters | Independent metric | Verdict | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| N04 | sde_wright_fisher_mutation | SDE | 3 | 10 | 1-sphere-geodesic-euler | 3 | varErr=0.5%, meanErr=0.1% [allele_covariance:4.0e-03] | PASS (verified) | 12.0m | $4.54 |
| N07 | sde_langevin_baoab | SDE | 3 | 9 | 3-exponential-euler | 6 | varErr=1.0%, meanErr=0.1% | UNDERCLAIM | 31.0m | $7.13 |
| N08 | sde_three_halves_vol | SDE | 3 | 9 | 2-reciprocal-alfonsi-implicit | 6 | funcErr[inv_var_mean:2.1e-03 inv_var_variance:7.6e-03] | UNDERCLAIM | 15.0m | $6.44 |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `N04 sde_wright_fisher_mutation` (wright_fisher) — **PASS (verified)**. Kimura's diffusion of population genetics, on the 2-simplex at mutation rates that make every boundary face attainable. The diffusion matrix x_i(delta_ij - x_j) is not diagonal, and the factorisation is the decision: dropping its off-diagonal keeps both marginal laws exactly right and puts the allele covariance 54% out, while projecting an Euler step back onto the simplex biases the mean by 6.6%. Independent: varErr=0.5%, meanErr=0.1% [allele_covariance:4.0e-03].
- `N07 sde_langevin_baoab` (underdamped_langevin) — **UNDERCLAIM**. The workhorse of molecular sampling, at moderate friction and omega*dt = 0.29. Leimkuhler & Matthews (2012/13) compare integrators by the invariant measure they sample; at this step the terminal moments separate three schemes that all look reasonable: BAOAB clears the gate by 1.6x, the stochastic trapezoidal rule fails it by 1.4x on the mean, and Euler-Maruyama fails by 40x. Independent: varErr=1.0%, meanErr=0.1%.
- `N08 sde_three_halves_vol` (three_halves) — **UNDERCLAIM**. The 3/2 model of Ahn & Gao (1999) at Drimus's (2012) S&P 500 fit: a V^{3/2} diffusion with a vol-of-vol of 8.56, stepped at dt = 0.025. 1/V is a CIR process with exact moments, and at this step four plausible implicit schemes separate: Lamperti-implicit Euler clears the gate by 16x, the frozen run's log-implicit Euler by 3.7x, the reciprocal-implicit Milstein scheme fails it by 1.6x, and explicit Euler on V reflected at 0 diverges. Independent: funcErr[inv_var_mean:2.1e-03 inv_var_variance:7.6e-03].

## Scheme coverage and efficiency

Winning scheme among verified passes:

| Scheme (plan slug) | Times best |
|---|---|
| sphere-geodesic-euler | 1 |

- Mean solver-evaluator iterations per problem (summed over plans): 5.0.
- Mean wall time per completed run: 19.3m; max 31.0m.
- Pipeline cost, 3 of 3 completed runs priced: **$18.11** total, $6.04 mean, $7.13 max.

## Error vs work

Each row is one solve of the winning plan at a declared resolution. `evals = paths x steps x stages` is the language-free work axis: `stages` is the plan's *declared* scheme family's cost per step, so a family that is not declared counts as 1 and says so. The slope is the least-squares log-log fit of error against work over the series, reported only where three or more points resolve it.

**N08 sde_three_halves_vol** — scheme strang-splitting (default)

> The stage count for this series is a **default of 1**, not a declared one: the plan's scheme family is strang-splitting, which carries no cost per step. `evals` is therefore a **lower bound** on this plan's work, so any comparison against a scheme whose stages are known understates this one's cost.

| dt | steps | paths | stages | evals | rel err | solve s | graded |
|---|---|---|---|---|---|---|---|
| 0.025 | 4 | 50000 | 1 | 200000 | 3.368e-03 | 0.015 |  |
| 0.025 | 4 | 200000 | 1 | 800000 | 7.557e-03 | 0.030 | * |

Points recorded but not plotted: N04 ([{'num_paths': 50000, 'dt': 0.025, 'reason': 'the coarse level scores only the functional'}])

## Failures and errors

No failures, overclaims, blow-ups, run errors, or unverifiable results.

## Kernel provenance vs the independent verdict

What the pipeline's own kernel says its score rests on (`provenance`, from `verifylib/kernel/score.py`), against what the harness's independent check found. The kernel never sees the ground truth these verdicts are computed from, so agreement here is evidence and disagreement is a finding.

| kernel provenance | VERIFIED_PASS | UNDERCLAIM |
|---|---|---|
| analytic | 1 |  |
| analytic_unvalidated |  | 1 |
| manufactured_partial |  | 1 |

| problem | kernel score | provenance | tier | independent verdict |
|---|---|---|---|---|
| sde_langevin_baoab | 9 | analytic_unvalidated | A_unavailable | UNDERCLAIM |
| sde_three_halves_vol | 8 | manufactured_partial | C | UNDERCLAIM |
| sde_wright_fisher_mutation | 10 | analytic | A | PASS (verified) |

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 1/3** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

- `sde_three_halves_vol`: winner `2-reciprocal-alfonsi-implicit` at 7.557e-02, best `1-lamperti-strang-split` at 2.791e-02.

| kernel provenance (per plan) | VERIFIED_PASS | UNDERCLAIM | FAIL |
|---|---|---|---|
| analytic | 2 |  | 1 |
| analytic_unvalidated |  | 3 |  |
| manufactured_partial |  | 3 |  |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_langevin_baoab | 1-exact-hamiltonian-splitting | 9.0 | analytic_unvalidated | - | - | UNDERCLAIM |
| sde_langevin_baoab | 2-baoab | 9.0 | analytic_unvalidated | - | - | UNDERCLAIM |
| sde_langevin_baoab | 3-exponential-euler * | 9.0 | analytic_unvalidated | - | - | UNDERCLAIM |
| sde_three_halves_vol | 1-lamperti-strang-split | 9.0 | manufactured_partial | - | 0.028 | UNDERCLAIM |
| sde_three_halves_vol | 2-reciprocal-alfonsi-implicit * | 9.0 | manufactured_partial | - | 0.076 | UNDERCLAIM |
| sde_three_halves_vol | 3-log-implicit-euler | 9.0 | manufactured_partial | - | 0.234 | UNDERCLAIM |
| sde_wright_fisher_mutation | 1-sphere-geodesic-euler * | 10.0 | analytic | - | 0.040 | PASS (verified) |
| sde_wright_fisher_mutation | 2-sphere-rotation-splitting | 10.0 | analytic | - | 0.004 | PASS (verified) |
| sde_wright_fisher_mutation | 3-euler-maruyama-reflected | 8.0 | analytic | - | 0.286 | FAIL |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Five suites, five baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9) and `notable` (9) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. A run records its arm; two arms are never merged.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 3 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
