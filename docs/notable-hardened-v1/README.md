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
