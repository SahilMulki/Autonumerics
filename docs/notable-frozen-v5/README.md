# Notable SDE suite, frozen run

The whole nine-problem notable suite, run at one revision in one logical invocation, with
the winning solver for every entry. This is the run `../notable-sde-artifacts/README.md`
said was needed: that folder holds six of nine winners because a same-arm re-run
overwrites a plan directory, and N01, N06 and N08 had been lost that way.

- **Code**: tag `notable-frozen-v4`, commit `0435bf2`. (The tag's number trails the data
  file's by one; they are the same revision.)
- **Data**: `notable_frozen_v5.json`, copied here because `benchmark/results/*` is
  gitignored, so the repo otherwise keeps no record of it. `REPORT.md` is the generated
  report for the same file.
- **Arm**: `scheme-matched`. **Models**: `mixed:opus+sonnet` (agent defaults, no
  `--model` override).
- **Cost**: $44.32, 2.0 h of pipeline wall time, nine problems, three plans each.
- **Pools**: `workspace/`, added 2026-11-27 -- all **27** plan directories, not just the
  nine winners the `N0*/` folders hold. Taken out of the gitignored live `workspace/`
  while the record still matched it plan-for-plan: the record's `solver_sha256`, the
  `SOLUTION.md` metrics block's copy and a fresh hash of `solver.py` agreed on 27 of 27,
  and the next `--fresh` run would have ended that. Any pool-level or ranking replay needs
  all three plans of a pool, so this is what `benchmark/rank_study.py --corpus notable`
  and `benchmark/pool_study.py --corpus notable` read.
- **Baseline**: `oneshot_notable_scheme_matched.json`, the one-shot Opus control the
  table below compares against, copied here for the same reason the results file was --
  `benchmark/results/*` is gitignored, so the control half of the comparison would
  otherwise live only on one machine.
- **Replays**: `stage0/`, the two free replays over those pools
  (`docs/plan-harden-notable.md` §12h), pinned by `benchmark/tests/test_rank_study.py`
  and `benchmark/tests/test_pool_study.py` so the numbers below cannot drift unnoticed.
  The rank replay reproduces the 1.44x in this file's comparison table from a different
  code path, and prices an oracle ranker over the same pools at **1.651x**.

Each winner's `solver.py` mtime falls inside the start/end window of the run that reported
it -- checked for all nine -- which is what makes these the artifacts behind the numbers
rather than a later run's.

## Outcome

`verified-pass 5 | underclaim 4 | overclaim 0 | fail 0 | blow-up 0 | run-error 0`, and
`wrong_plan_won: false` on all nine: the ranker never shipped a plan the harness grades
worse than a sibling by more than the sampling noise on the deciding statistic.

| id | slug | winning plan | verdict | kernel | harness |
|---|---|---|---|---|---|
| N01 | `sde_clark_cameron` | `1-levy-area-milstein-drift-corrected` | UNDERCLAIM | 9 | 10/10 |
| N02 | `sde_kubo_oscillator` | `2-stochastic-heun` | UNDERCLAIM | 9 | 10/10 |
| N03 | `sde_aitsahalia_rate` | `1-lamperti-trapezoidal` | VERIFIED_PASS | 10, surrogate | 10/10 |
| N04 | `sde_wright_fisher_mutation` | `1-beta-moment-matched` | VERIFIED_PASS | 10 | 10/10 |
| N05 | `sde_merton_jump_call` | `1-milstein-cv` | VERIFIED_PASS | 10 | 10/10 |
| N06 | `sde_sis_epidemic` | `1-logit-strang-heun` | VERIFIED_PASS | 10, surrogate | 10/10 |
| N07 | `sde_langevin_baoab` | `2-stochastic-trapezoidal` | UNDERCLAIM | 9 | 10/10 |
| N08 | `sde_three_halves_vol` | `3-log-implicit-euler` | UNDERCLAIM | 8 | 10/10 |
| N09 | `sde_geometric_asian` | `1-milstein-bridge-cv` | VERIFIED_PASS | 10 | 10/10 |

**No entry overclaims, and all four underclaims pass the external harness at 10/10.** The
four are not pipeline errors; each is a refusal to certify:

- **N01, N02** -- `strong_gate_not_measured`. The problem declares a pathwise strong-error
  gate; the kernel's strong error is `crn.strong_error`'s self-convergence estimate, which
  ranks the pool but is not calibrated to decide a gate, so the gate goes unevaluated.
- **N07** -- the generator (Dynkin) check ran and could not reach a verdict: the
  residual's own convergence rate was unreadable.
- **N08** -- `cross_plan_disagreement`. Two plans differ by 0.234 against a 0.1 threshold,
  so no winner may be certified until a third family or a refinement breaks the tie.

## Against the one-shot Opus baseline

`../../benchmark/results/baselines/oneshot_notable_scheme_matched.json`, three reps per
problem, same arm, same harness. Both sides are scored as *worst graded metric divided by
its own gate*, so the column is dimensionless and 1.0 is the pass line. A gap smaller than
`harness_error_margin` -- the Monte-Carlo standard error of the deciding statistic -- is
not a difference this measurement can resolve, and is recorded as a tie.

| id | pipeline | Opus (median) | gap | margin | ratio | call |
|---|---|---|---|---|---|---|
| N01 | 0.22338 | 0.22338 | +0.00000 | 0.00499 | 1.00x | tie |
| N02 | 0.00264 | 0.08114 | -0.07850 | 0.00004 | **30.74x** | **win** |
| N03 | 0.04424 | 0.01236 | +0.03188 | 0.06704 | 0.28x | tie |
| N04 | 0.01691 | 0.01691 | -0.00000 | 0.03727 | 1.00x | tie |
| N05 | 0.37179 | 0.19537 | +0.17642 | 0.21171 | 0.53x | tie |
| N06 | 0.07265 | 0.05505 | +0.01760 | 0.04994 | 0.76x | tie |
| N07 | 0.13505 | 0.10858 | +0.02646 | 0.02577 | 0.80x | loss |
| N08 | 0.01252 | 0.24165 | -0.22914 | 0.00519 | **19.31x** | **win** |
| N09 | 0.28662 | 0.14339 | +0.14322 | 0.23962 | 0.50x | tie |

**2 wins, 6 ties, 1 loss.** Opus is bit-reproducible across its three reps on every entry
but N03, where two reps give 1.236e-3 and one gives 8.163e-3; the median is used.

Three things about this table need saying wherever it is cited.

1. **The aggregate is carried by two entries.** The geometric mean of the ratio column is
   **1.44x better** across all nine; drop N02 and N08 and it is **1.56x worse**. On the
   other seven the pipeline ties twice at the identical number and sits behind on the
   point estimate five times -- inside the noise every time, but consistently in the same
   direction. Anyone can compute this, so it belongs in the claim rather than beneath it.
2. **N07's loss is marginal**: the gap is 0.02646 against a margin of 0.02577, 1.03x the
   bar. One more rep either way could make it a tie.
3. **The margins here are single-sided.** Each is the bar on the pipeline's own
   measurement; a pipeline-vs-Opus comparison carries that noise on both sides, so the
   honest tie bands are roughly sqrt(2) wider than shown. That only moves entries toward
   "tie", never away from it.

N08 is the entry worth reading twice. The pipeline wins 19.31x; it is also the only
baseline entry where Opus does not reach 10 on the harness (`verified_score 8`, all three
reps) while the pipeline's winner passes 10/10. And the pipeline's own kernel scores it
**8** and refuses to certify, on a cross-plan disagreement. The largest accuracy win in
the suite is one the system declined to claim.

## The live suite has moved on from this run (2026-11-28)

Three entries in `benchmark/problems.py` are **no longer the problems this record was run
on**, so a re-run at a later revision is a different measurement, not a repeat of this one
(`docs/plan-harden-notable.md` §16, and §8 there: the hardened condition is published
separately as `notable-hardened-v1`):

| id | this run | the live spec |
|---|---|---|
| N04 | the scalar two-allele Wright-Fisher diffusion | the **three-allele** diffusion on the 2-simplex, with a covariance gate (§16g) |
| N07 | `omega = 4` | `omega = 7.25` (§16b) |
| N08 | `dt = 0.004` | `dt = 0.025` (§16c) |

Everything in this folder -- the pools under `workspace/`, the one-shot baseline, the two
replays under `stage0/` -- is the frozen condition and is unaffected: it carries its own
`problem_spec.json` per entry, which is what the replays read. The six other entries'
statements are unchanged, including N01's and N02's, whose hardenings were measured and
refused (§16f, §16d).

**That condition is now published**: `../notable-hardened-v1/`, both halves run
(`docs/plan-harden-notable.md` §17-§18). It re-measures only these three entries, at
$19.51, and it leaves every number in this file standing -- the verdicts and kernel scores
come back identical on all three. What it adds is the suite's first `wrong_plan_won: true`
(N08) and the measured refutation of the hardening's own premise: pool spread *fell* on all
three entries, because the hardened parameter is visible in the brief and the planner adapts
to it.

## Known defects under these rows

Two kernel bugs are currently worked around at the spec level rather than fixed, and both
sit under published entries:

- **N03 and N06 are both certified on `provenance: surrogate`**, "a surrogate reference
  passed its trust guard and the moments match it" -- and on `sde_aitsahalia_rate` the
  Kolmogorov truncation guard's 1.5x widening crosses `X = 0`, the shift comes back NaN,
  and the guard reports `surrogate_ok: true` on it. NaN comparisons are false, so a guard
  written as "fail if the shift exceeds the tolerance" passes everything.

  **Fixed 2026-11-28 (`docs/plan-harden-notable.md` §15b), and it was N03 alone.** N06 uses
  the same route and its shifts are 3.0e-07 and 1.6e-07 -- finite, tiny, a guard that
  genuinely ran. Re-grading the six plans with the fix in moves **N03's three plans from
  score 10 / `certified: true` / `surrogate` to 9 / false / `manufactured_partial`**, and
  leaves N06 untouched. So at the current revision the verdict line above reads
  `verified-pass 4 | underclaim 5` and N03 is an UNDERCLAIM.

  **Every number in the Outcome and comparison tables below stands**, because all of them
  come from the external harness, which never used this guard: N03 still passes 10/10 at
  `harness_error` 0.04424, and the 2 wins / 6 ties / 1 loss line is unchanged. What moved
  is the pipeline's own willingness to certify, in the conservative direction, with
  overclaims still at zero. The tables are left as measured; this note is the diff.
- **N05** needed a spec workaround for the `generator_nd` d=1 broadcast bug (a dict
  generator with bare `"X"` test functions broadcasts to `(M, M)` and times the Dynkin
  check out pool-wide).
