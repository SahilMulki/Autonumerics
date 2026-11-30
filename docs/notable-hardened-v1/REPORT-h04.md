# Autonumerics Benchmark Report

_Generated 2026-11-30 01:06_

Pipeline invocation: `claude --plugin-dir . -p "/conductor workspace/{slug}/problem.md"`

Active time, most recent run invocation: **76s**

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

### H04 sde_wright_fisher_mutation_hardened — UNDERCLAIM

Pipeline stopped at **9/10**, but the independent check **passes** (varErr=0.4%, meanErr=0.0% [allele_covariance:2.1e-03]). The solution was actually good enough; the pipeline under-scored or ran out of iterations.

## Full results

| ID | Slug | Type | Tier | Pipe | Best plan | Iters | Independent metric | Verdict | Time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| H04 | sde_wright_fisher_mutation_hardened | SDE | 3 | 9 | 1-geodesic-sphere-weak2 | 3 | varErr=0.4%, meanErr=0.0% [allele_covariance:2.1e-03] | UNDERCLAIM | - | — |

## Tier-by-tier detail

### PDE

### SDE

**Tier 3**

- `H04 sde_wright_fisher_mutation_hardened` (wright_fisher) — **UNDERCLAIM**. Kimura's diffusion of population genetics, on the 2-simplex at mutation rates that make every boundary face attainable. The diffusion matrix x_i(delta_ij - x_j) is not diagonal, and the factorisation is the decision: dropping its off-diagonal keeps both marginal laws exactly right and puts the allele covariance 54% out, while projecting an Euler step back onto the simplex biases the mean by 6.6%. [notable-hardened: the statement withholds that a fixed-step Euler-Maruyama update leaves the simplex and that what a scheme does at the boundary decides its moments; and the solution route (polynomial generator, closed triangular ODE system, Dirichlet stationary law).] Independent: varErr=0.4%, meanErr=0.0% [allele_covariance:2.1e-03].

## Scheme coverage and efficiency

- Mean solver-evaluator iterations per problem (summed over plans): 3.0.

## Failures and errors

No failures, overclaims, blow-ups, run errors, or unverifiable results.

## Kernel provenance vs the independent verdict

What the pipeline's own kernel says its score rests on (`provenance`, from `verifylib/kernel/score.py`), against what the harness's independent check found. The kernel never sees the ground truth these verdicts are computed from, so agreement here is evidence and disagreement is a finding.

| kernel provenance | UNDERCLAIM |
|---|---|
| analytic_unvalidated | 1 |

| problem | kernel score | provenance | tier | independent verdict |
|---|---|---|---|---|
| sde_wright_fisher_mutation_hardened | 9 | analytic_unvalidated | A_unavailable | UNDERCLAIM |

## Every plan, graded

The harness grades every plan directory with a `solver.py`, not only the winner. **`wrong_plan_won`: 0/1** -- the conductor's winner was less accurate than another evaluated plan by more than the reference's own error. This is the number the Path-B ranking rules exist to drive to zero, and it is invisible in a winner-only record.

| kernel provenance (per plan) | UNDERCLAIM | UNVERIFIED |
|---|---|---|
| analytic_unvalidated | 2 | 1 |

| problem | plan (* winner) | kernel score | provenance | harness rel err | harness err / gate | verdict |
|---|---|---|---|---|---|---|
| sde_wright_fisher_mutation_hardened | 1-geodesic-sphere-weak2 * | 9.0 | analytic_unvalidated | - | 0.021 | UNDERCLAIM |
| sde_wright_fisher_mutation_hardened | 2-projected-em-sphere | 9.0 | analytic_unvalidated | - | 0.053 | UNDERCLAIM |
| sde_wright_fisher_mutation_hardened | 3-levy-free-milstein-reflected | 9.0 | analytic_unvalidated | - (drifted) | - | UNVERIFIED |

## Methodology and reproducibility

- **Pipeline pass** = the conductor's best plan reached the terminal self-score of 10/10 (PDE: rel L2 < 1%; SDE: variance rel err < 10% and, unless the mean is near zero, mean rel err < 5%).
- **Independent verification** re-imports the best plan's `solver.py`, re-runs it, and compares the raw numerical output to ground truth authored and validated in `benchmark/problems.py` — never to the formulator's extracted solution. SDE moments use the fixed `(num_paths, dt, seed)` recorded in the manifest; PDE errors use the RMS-based relative L2 norm from `pde_manual.md`.
- **Ground-truth kinds:** *exact* (closed-form / machine-precision moments or analytic solution); *reference* (no elementary moment formula — the ground truth is a discretization-free Monte-Carlo of the known exact solution, compared within an SE-aware tolerance); *stability* (no ground truth — the independent check only confirms a correct scheme stays finite / in its domain, which is what a naive scheme gets wrong).
- **Six suites, six baseline denominators.** `main` (49) is the default; `no-closed-form` (7), `benchop` (10), `sciml` (9), `notable` (9) and `notable-hardened` (9) each run only when asked for by `--suite`, because mixing them into the main suite would move the denominator every published pass rate is quoted against. `benchop` is graded against 24 published reference values; `sciml` is graded against truth this repo owns and *compared* against another library's schemes, which is why it carries the `scheme-matched` / `unrestricted` arm distinction and the `ANALYTIC_TRANSCRIPTION` exclusion; `notable` is nine recognisable, cited SDE problems each punishing one numerical decision, run in both arms, with the arm staged into the brief and the workspace path on every route. `notable-hardened` is those same nine scenarios restated without their interpretive scaffolding -- the name, the structure of the equation, what the grading measures, which decision matters -- and with a tighter gate on the two entries where one is resolvable; it is a *different benchmark*, never a correction of `notable`, and the two are never merged. A run records its arm; two arms are never merged.
- **Problems with no closed form** (`closed_form: False`) run as their own suite (`--no-closed-form`) and are excluded by default, so the main benchmark's baseline denominators stay comparable. They are still independently checked, by one of four routes: a harness-owned high-resolution *reference field* (two independent method families agreeing far below the pass tolerance, built by `make_references.py` and recorded as the problem's `reference_error`, which widens the tolerance so the answer key's own error cannot fail a correct solver); *semi-analytic exact* truth from a quadrature, series or eigen-expansion; a scalar *functional* (`functional_truth`); and structural gates. See `benchmark/design/NO_CLOSED_FORM_CANDIDATES.md`.
- Ground truth for all 1 exact/reference problems is validated independently (SDE moments against moment-ODE integration, matrix-exponential / affine systems, and direct simulation; the Ginzburg-Landau reference anchored to the literature value E[X_1^2]=0.8114 at sigma=2; PDE solutions against their defining identities).
- Runs are **sequential**; each problem has a wall-clock timeout and its full transcript is saved under `benchmark/results/logs/`.
