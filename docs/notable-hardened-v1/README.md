# Notable SDE suite, hardened condition (`notable-hardened-v1`)

The three entries that survived `docs/plan-harden-notable.md` §6's hardening, re-run end to
end at the hardened parameters. This is **not** a correction of the frozen run's 2-6-1 line
(`../notable-frozen-v5/README.md`); it is a different measurement, and the frozen run stays
the record of the suite as authored (§8).

- **Code**: this working tree, commit pending. The three statements differ from
  `notable-frozen-v5` exactly as that folder's "the live suite has moved on" table says:
  N04 is the three-allele diffusion on the 2-simplex, N07 runs at `omega = 7.25`, N08 at
  `dt = 0.025`.
- **Arm**: `scheme-matched`. **Models**: `mixed:opus+sonnet` (agent defaults, no `--model`
  override) -- the frozen run's condition, which is what lets the two tables sit together.
- **Cost**: **$18.11**, 60.5 min of pipeline wall time, three problems, three plans each.
- **Data**: `notable_hardened_v1.json` (copied here because `benchmark/results/*` is
  gitignored), `REPORT.md` the generated report.
- **Pools**: `workspace/`, all **9** plan directories. Taken out of the gitignored live
  tree immediately after the run: all nine `kernel.solver_sha256` values match a fresh
  hash of the preserved `solver.py`, and all nine mtimes fall inside the run's
  start/end window. That check is what makes these the artifacts behind the numbers.
- **Baseline**: `oneshot_c0_opus_naked.json`, the $1.40 three-rep Opus control from §7
  step 5, with its nine solvers under `oneshot/`. The existing frozen baseline is **void**
  for all three entries, which is why it was re-measured.

## Outcome

`verified-pass 1 | underclaim 2 | overclaim 0 | fail 0 | blow-up 0 | run-error 0`.

| id | slug | winning plan | verdict | kernel | harness |
|---|---|---|---|---|---|
| N04 | `sde_wright_fisher_mutation` | `1-sphere-geodesic-euler` | VERIFIED_PASS | 10 | 10/10 |
| N07 | `sde_langevin_baoab` | `3-exponential-euler` | UNDERCLAIM | 9 | 10/10 |
| N08 | `sde_three_halves_vol` | `2-reciprocal-alfonsi-implicit` | UNDERCLAIM | 8 | 10/10 |

Every verdict, every kernel score and both abstention reasons are **identical to the frozen
run's** on these three entries. §9 prediction 6 -- "at least one hardened entry exposes a
new kernel abstention" -- is **refuted**: N04 certifies at 10, N07 abstains on the same
unreadable Dynkin residual, N08 on the same `cross_plan_disagreement`. Hardening moved no
verdict.

## `wrong_plan_won: true` on N08 -- the suite's first

The frozen run recorded `wrong_plan_won: false` on all nine. N08 hardened records **true**:

| | plan | graded error / gate |
|---|---|---|
| ranker shipped | `2-reciprocal-alfonsi-implicit` | 0.0756 |
| harness prefers | `1-lamperti-strang-split` | 0.0279 |

The gap is 0.0477 against a margin of 0.0242 -- 1.97x the bar, so this is a ranking failure
the measurement can resolve, not noise. Both plans pass 10/10; the ranker preferred a plan
2.7x further from the truth. This is the one thing the hardening bought, and it is a
diagnostic rather than a win.

## The design target T1, measured: hardening *narrowed* every pool

T1 asked that the leading group separate. The deciding statistic is each plan's worst
graded error over its own gate, so the column is dimensionless and 1.0 is the pass line.

| id | frozen pool | hardened pool | spread, frozen -> hardened |
|---|---|---|---|
| N04 | 0.017, 0.363, **1.737** | 0.047, 0.035, **2.263** | 102.7x -> **64.2x** |
| N07 | 0.131, 0.135, **8.648** | 0.111, 0.111, 0.105 | 66.0x -> **1.06x** |
| N08 | 0.286, 0.055, 0.013 | 0.028, 0.076, 0.234 | 22.9x -> **8.4x** |

(Bold entries fail the harness.) **The spread fell on all three.** T1 is met on none of
them:

- **N04** keeps its 2-pass/1-fail shape, but the two leaders are 0.047 and 0.035 -- a gap
  of 0.012 against a margin of 0.040. The leading group does not separate; it is a tie the
  measurement cannot resolve.
- **N07 lost the separation it had.** At `omega = 4` one plan was plain Euler-Maruyama at
  8.6x its gate. At 7.25 all three plans pass, inside 1.06x of each other. Worse, plans 1
  and 2 (`1-exact-hamiltonian-splitting`, `2-baoab`) are **bit-identical to all 17 digits**
  from two different source files -- so the three-plan pool held two distinct candidates.
- **N08** still fails nobody.

The mechanism is the one §17 found on the one-shot, acting a stage earlier: the hardened
parameter is visible in the brief, and the planner adapts to it. Raising `omega` did not
make the problem harder to get right -- it made the *naive candidate stop being proposed*.
Both halves of this condition now say the same thing by different routes. The one-shot
re-chooses its scheme (§17); the planner re-chooses its candidate set (§18).

## Against the one-shot Opus baseline

Same arm, same harness, three reps, both sides scored as worst graded metric over its own
gate. A gap smaller than `harness_error_margin` is recorded as a tie.

| id | pipeline | Opus (median) | gap | margin | ratio | call |
|---|---|---|---|---|---|---|
| N04 | 0.04742 | 0.31220 | -0.26478 | 0.04028 | **6.59x** | **win** |
| N07 | 0.10496 | 0.10940 | -0.00444 | 0.04402 | 1.04x | tie |
| N08 | 0.07557 | 0.02610 | +0.04947 | 0.02419 | 0.35x | **loss** |

**1 win, 1 tie, 1 loss**, geometric mean **1.333x better** -- against 1.44x over the frozen
nine. The three caveats from the frozen README's table carry forward unchanged, and the
first one applies here with more force, not less: the aggregate is one entry. Drop N04 and
the geometric mean is **1.66x worse**.

Three things about this table need saying wherever it is cited.

1. **N04 is the whole aggregate, and it is the one place the hardening worked.** In the
   frozen run N04 was a tie *at an identical number* -- Opus was bit-reproducible across
   its three reps and landed exactly where the pipeline did. Hardened, Opus is no longer a
   fixed point there: three reps wrote three different schemes at 0.196, 0.312 and
   **0.984** -- the worst 1.6% from failing outright -- while the pipeline sits at 0.047.
   An entry where the one-shot is a lottery and the pipeline is 20x inside the gate is the
   most defensible pro-pipeline result in the suite.
2. **N08's loss is the ranking failure, not a solve failure.** The pipeline's pool
   *contains* a plan at 0.028, which would have beaten Opus's 0.026 to a tie. It shipped
   0.076 instead. The loss is `wrong_plan_won` priced in accuracy, and it is the one entry
   where hardening moved the head-to-head against the pipeline.
3. **The margins are single-sided**, as in the frozen table: each is the bar on the
   pipeline's own measurement, so honest tie bands are roughly sqrt(2) wider. That only
   moves entries toward "tie" -- here it would not rescue N08, whose gap is 1.97x the
   single-sided bar.

## Carried-forward caveats

From `../notable-frozen-v5/README.md`, all three still apply: the aggregate is carried by
few entries (above), margins are single-sided (above), and the kernel's score separates no
leading group in the suite, so a tie-break decides every entry (§1c). The last is now
measured on this condition too -- see the T1 table, where no pool's leaders separate.

## Known defect under these rows

**The score rubrics band absolutely and ignore the declared per-entry gate**, which is
visible twice here:

- N08's `3-log-implicit-euler` scores **8** while `passed: true`: its functional error is
  2.3% of a declared 10% gate, inside the gate but outside the rubric's 1%/5% bands.
- N04's `3-euler-maruyama-reflected` scores **7** and genuinely fails.

So on N08 the score ordering (10, 10, 8) and the pass/fail ordering disagree, and a reader
taking the score as the gate verdict would call plan 3 a failure. The defect is documented
and deliberately unfixed: changing the bands moves scores on three suites and needs its own
before-and-after.

---

# The `notable-hardened` pipeline runs (added 2026-11-30)

Everything above describes the **statement-hardening study** that produced the suite.
These files are the first *runs on* it, copied here because `benchmark/results/` is
gitignored (`.gitignore:31`) and git does not descend into an ignored subdirectory, so
no negation can un-ignore a file under `results/pipeline/`. A measurement that exists
only there is one `rm -rf` from gone, which is the same hazard that put the frozen-v5
records in `docs/` in the first place.

| file | what it is |
|---|---|
| `notable_hardened_h10.json` | H10's pipeline run — the suite's only usable result |
| `oneshot_notable_hardened_h10.json` | H10's C0 baseline |
| `notable_hardened_h04.json` | H04's pipeline run — **timed out, and leaked; see below** |
| `oneshot_notable_hardened_h04.json` | H04's C0 baseline (unaffected by the leak) |
| `workspace/sde_sphere_brownian_hardened/` | H10's three plans, specs, evaluations, STATE |
| `workspace/sde_wright_fisher_mutation_hardened/` | H04's three plans; no `REPORT.md` — the run was killed before the reporter ran |
| `oneshot_notable_hardened_h01_h09.json` | the other eight entries' C0 baselines (§29) |
| `notable_hardened_h01.json` | H01's pipeline run — **an exact tie**, and the first run with the fence closed (§30) |
| `workspace/sde_clark_cameron_hardened/` | H01's three plans, specs, evaluations, STATE |
| `notable_hardened_h08.json` | H08's pipeline run — **the suite's first resolved win**, 16.41x at 35.96 sigma (§31) |
| `workspace/sde_three_halves_vol_hardened/` | H08's three plans, specs, evaluations, STATE |
| `notable_hardened_h07.json` | H07's pipeline run — **the suite's first resolved loss**, 8.84x, almost all of it a ranking defect since fixed (§33) |
| `workspace/sde_langevin_baoab_hardened/` | H07's three plans, specs, evaluations, STATE |
| `notable_hardened_h07_rerun.json` | H07's re-run with the ranker fixed — **a dead heat, 0.977x**, but the fix is not why: plan 3 repaired its own bias (§34) |
| `workspace/sde_langevin_baoab_hardened_rerun/` | H07 re-run's plans, specs, evaluations, STATE |
| `notable_hardened_h06.json` | H06's pipeline run — **certified score 10, and a tie**: the baseline's *median* is good despite a 455x rep spread (§35) |
| `workspace/sde_sis_epidemic_hardened/` | H06's four plans, specs, evaluations, STATE |
| `notable_hardened_h05.json` | H05's pipeline run — **certified score 10, a tie, and §4's structural prediction confirmed**: the ranker shipped a plan 3.79x worse than plain Euler-Maruyama (§36) |
| `h05_baseline_seed_band.json` | H05's baseline 12-seed band — the registered median is an unlucky draw by 2.3x |
| `workspace/sde_merton_jump_call_hardened/` | H05's three plans, specs, evaluations, STATE |
| `notable_hardened_h03.json` | H03's pipeline run — **certified score 10, a tie at 0.39σ with 12-seed bands on both sides** — the suite's best-measured comparison (§37) |
| `workspace/sde_aitsahalia_rate_hardened/` | H03's three plans, specs, evaluations, STATE |
| `notable_hardened_h02.json` | H02's pipeline run — **certified score 10, a tie at 0.77σ, and the suite's first genuine gate FAILURE**: a wrong-calculus plan at 3.08x its gate (§38) |
| `workspace/sde_kubo_oscillator_hardened/` | H02's three plans, specs, evaluations, STATE |
| `notable_hardened_h09.json` | H09's pipeline run — **certified score 10, a tie**: a nominal 2.59x win that is 0.53σ, the pipeline's draw landing on the baseline band's minimum (§39) |
| `workspace/sde_geometric_asian_hardened/` | H09's three plans, specs, evaluations, STATE |
| `unrun_baseline_seed_bands.json` | 12-seed baseline bands for H02 / H03 / H09; H03's registered point understates its difficulty 2.91x |
| `h01_baseline_seed_band.json`, `h08_baseline_seed_band.json`, `h10_seed_scatter.json` | the 12-seed bands the head-to-heads are read against (§28, §30, §31) |
| `REPORT-h10.md`, `REPORT-h04.md` | the write-ups |

The baseline column is complete as of 2026-11-30: all ten entries, registered C0 config,
3 reps each (H10 has 9). The one-shot passes **8 of 10** outright. See
`../plan-harden-notable.md` §29 for the table and the resolvability screen — which rules
out H03 and H09 as head-to-head entries outright, since on those the grading margin
*exceeds* the error being measured.

## H10 — a completed run, not a usable head-to-head

VERIFIED_PASS, kernel 10, provenance `analytic`, certified, tier A, 688.5 s, $1.83, and
its leakage scan is clean on every axis. That much stands.

**The accuracy comparison does not.** The recorded baseline 0.3572 against the winner
`2-geodesic-exponential-map` at 0.17139 — "2.08×" — is a **single grading draw** on a
statistic whose per-draw standard deviation on this entry is 0.07–0.13. Over 12 grading
seeds at the declared 200,000 paths the four correct-calculus sides form one cluster:

| side | median | stdev |
|---|---|---|
| plan 1 `noise-flow-splitting` | 0.15392 | 0.12299 |
| baseline rep2 (order-2 variant) | 0.15807 | 0.06999 |
| plan 2 `geodesic-exponential-map` (ranker's pick) | 0.16703 | 0.12839 |
| baseline rep1 (order-1 variant) | 0.19278 | 0.10081 |
| plan 3 `projected-euler-maruyama` (wrong calculus) | 0.50550 | 0.15694 |

Pairwise among the first four: **0.21–0.98 σ**. Wrong-calculus against right:
**3.03×, 5.78 σ, resolved.** So the entry discriminates the decision it was built
around and cannot discriminate the one the head-to-head turns on (order 1 vs order 2).
See `../plan-harden-notable.md` §28 for the full arithmetic, the 4×/10× re-grades that
contradicted each other, and why the margin itself is sound (0.57–1.24× of observed
scatter — nothing under frozen-v5 moves).

Nine baseline reps exist in the file rather than three. They were added to narrow the
gap and **cannot**: the margin is a property of the grading seed and path count, not of
the rep, and it is 0.1224 in all nine. Grade over seeds (`--seed-study`), not reps.

One design assumption was genuinely refuted: **the `on_unit_sphere` gate discriminates
nothing** — all three plans and all baseline reps sit at 2.2e-16. It ships anyway,
because a wrong-calculus scheme that renormalises also passes it, which is why it was
never meant to ship alone. The parallel claim about the kernel score is withdrawn: the
3.08× accuracy spread it supposedly failed to see was mostly not there.

## H04 — withdrawn, not just incomplete

Two independent reasons, and the second is the serious one.

1. It **timed out** at 2400 s. The front end alone took 1591 s (formulator 717 s +
   plan-creator 874 s), 66% of the budget, and the evaluators finished 27–71 s after
   the kill. Re-grading it with `--skip-run` silently laundered the record — `status`
   timeout → completed, `timed_out` true → false, `wall` 2400 → null, verdict
   RUN_ERROR → UNDERCLAIM — because `graded_incomplete` was written by the runner and
   read by nothing. The record here is the hand-restored one and carries
   `regraded_after_timeout: true`. The verdict now consults the flag.

2. Its formulator **ran `diff` against the un-hardened original** and recovered all
   five withheld phrases verbatim, then disclosed it in its own report. The
   sibling-workspace fence existed and was correctly generated; `diff` was simply not
   on the fourteen-command reader list the rules are built from. See
   `../plan-harden-notable.md` §27 for the transcript, the fix, and the
   `run.leakage_scan` detector that now stamps every record. H04's pipeline number is
   **not** a hardened measurement and nothing should be built on it.

The baseline is unaffected: C0 is a single tool-less completion, so there is no route
by which it could have read anything.
