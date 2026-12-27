# `win-candidates-5` — three entries authored (2026-12-12)

Two documents, in this order:

* **[`BUILD.md`](BUILD.md)** — what was built and what the build measured. Start here.
  `V1 sde_jump_series_moderate`, `V5 sde_jump_series_common` and
  `U2 sde_jump_series_subfloor` are authored into `benchmark/problems.py`; the truth
  engines are in `benchmark/wincand.py` and 14 tests in
  `benchmark/tests/test_win_candidates_5.py`. 812 tests pass.
* **[`PROPOSAL.md`](PROPOSAL.md)** — the pre-registered proposal of 2026-12-11,
  unedited. Seven entries were proposed; three were built and three of the proposal's
  predictions are now known to be wrong, which is why it has not been rewritten.

No screen has run against a model. **Still no API spend.** `solvers/mk.py` writes the
nine reference solvers that were graded end to end through `verify.py` locally.

`probes/` holds seventeen probes: eight the proposal's §2 reports, and nine the build
added. All are **$0 to re-run** — pure numpy/scipy, no model calls.

The nine build probes, newest first in the order they were needed:

| probe | question | answer |
|---|---|---|
| `final.py` | the headline margins, 24 seeds, paired | **35.7x / 18.4x / 100.3x** for the fully worked estimator on V1 / V5 / U2 |
| `ladder.py` | which step of the estimator earns the margin? | the **enumeration**; the manual's rule 0b earns 1.2-2.1x and at V5's intensity is worse than nothing |
| `floor.py` | can brute force reach the gate? Exactly, by enumerating the payoff's second moment | at K = 4.0 a 2% gate is **0.5 s of brute force** — the proposal's U2 was unbuildable |
| `alloc.py` | how much is allocation across jump counts worth? | **2x**, and it is observable from inside the solve |
| `deep.py` | measured brute-force throughput, and does the good estimator survive a deep strike? | 22.1e06 paths/s; both estimators degrade together, so no gate separates them below K = 12 |
| `u2.py` | where do brute force, the good estimator and the two-count band all have margin? | **K = 16 at a 6% gate** — 2.2x / 1.85x / 3.7x |
| `fourier.py` | is the truth right? Carr-Madan against the Poisson series | **4e-13** at K = 2.2, damping-independent to 3e-15 |
| `mom.py` | are the moment gates a control every correct solver passes? | yes — worst sampling error 1.26%, Euler at the graded step no worse |
| `calib2.py` | the first 16-seed calibration, superseded by `final.py` | kept because it is why the paired form was needed: its unpaired medians disagreed with `ladder.py`'s by 1.8x |

The eight design probes the proposal's §2 reports. They measure available
headroom, not a baseline, and they are **$0 to re-run** (pure numpy/scipy, no model
calls, 5 s to 60 s each):

| probe | question | answer |
|---|---|---|
| `probe_lever.py` | is stratification worth C2-sized money on a path average? | **no — 5.4x**, it self-averages |
| `probe_tail.py` | on a tail-dominated payoff? | **yes — 127x at 4 sd, 406x at 5 sd**; and the inflation needed to match it is past the work budget |
| `probe_truth.py` | can a deep-tail hinge on a CEV base be graded? | no — tail too fat, truth spread 0.3-0.8% |
| `probe_cubic.py` | on a quartic-tail base? | no — tail too light, payoff 1e-10 |
| `probe_tanh.py` | on an asymptotically linear base? | no — the Euler tail bias swamps the lever at the graded step (1.1x vs 12.6x) |
| `probe_jump2.py` | is the rare-multi-jump truth engine correct? | **yes** — matches a 20M-path sample to its own standard error; densities exact to 8 digits |
| `probe_jump3.py` | how much headroom does it carry? | **8-39x** with a crude estimator; and the same dial gives a forced-failure gate |
| `probe_nested.py` | how biased is reflex nested MC, and is the bias visible? | **+370% at `M_inner=5`**, and the reported SE excludes the truth by 4-76 SEs |

Four candidate constructions were killed by those probes before anything was authored,
which is the point of running them first.

Build order, cost rationale and the pre-registered predictions are in `PROPOSAL.md`
§5-§7; what became of them is in `BUILD.md` §3 and §8.

---

## The Opus one-shot column (2026-12-21) — 18/18 PASS, U2 broken

```
uv run python benchmark/oneshot.py --suite win-candidates-5 --condition c0 \
    --manuals both --reps 3 --model opus \
    --results-json docs/win-candidates-5/oneshot_wc5_screen_opus.json
```

18 units (3 entries x 2 knowledge settings x 3 reps), **$3.91**, 10.8 minutes, every
unit one turn. Record: `oneshot_wc5_screen_opus.json`; the solvers and their
per-unit `verify.json` are archived under `solvers/opus/<slug>/<arm>/rep<N>.py`,
because `workspace_oneshot/` is gitignored and a previous Opus run destroyed an
earlier baseline's solvers from exactly that hole.

Hinge error as a fraction of each entry's **own** declared gate:

| id | gate | naked rep1/2/3 | manual rep1/2/3 | worst |
|---|---|---|---|---|
| V1 `moderate` | 8% | 0.075 / 0.147 / 0.069 | 0.147 / 0.147 / 0.147 | 0.147x |
| V5 `common` | 2.5% | 0.005 / 0.005 / 0.180 | 0.054 / 0.054 / 0.005 | 0.180x |
| U2 `subfloor` | 6% | 0.036 / 0.134 / 0.128 | 0.112 / **0.0007** / 0.013 | 0.134x |

### U2 is dead, and the measurement that built it was not wrong

BUILD.md's end-to-end table still holds: at K=16 the direct average returns exactly
zero and fails 24/24 seeds, equal allocation fails 2/24, and only the fully
stratified estimator passes. What was wrong is the **inference** — that a gate 4.5x
inside the i.i.d. floor therefore forces a one-shot to fail. It does not. Opus wrote
the estimator, naked, in one turn, for $0.31.

`solvers/opus/sde_jump_series_subfloor/c0-manual/rep2.py` is the one to read. It
stratifies on the Poisson count, integrates the Brownian part out in closed form,
**and** importance-samples the Beta jump sizes with a proposal shape `b'` derived
from a Gaussian hazard-rate approximation to the tilted threshold — three layers,
one more than the `r3'` reference this suite was calibrated against, at **4.0e-05 =
0.0007x of the gate**. `c0-naked/rep1.py` tilts the Poisson intensity from 0.30 to
**9.0**, which is the exponential-tilting lever PROPOSAL.md §4 reserved as V2's
entire basis for a future entry.

So the rule that killed C1 — headroom offered and not taken — does not apply here.
The headroom was offered and **taken**.

### The naked/manual split measured nothing, which is the confirmation

Technique tracks the entry's difficulty, not the knowledge setting:

| entry | techniques seen across its 6 units |
|---|---|
| V1 | conditional MC on 4, nothing on 2 |
| V5 | conditional MC on 3, a control variate on 1, nothing on 2 |
| U2 | conditional MC on 6, **stratification on 2, importance sampling on 1** |

The manual contains no stratification, no importance sampling and no tilting:
`grep -ic` over `references/sde_manual.md` returns **0** for each of `stratif`,
`importance`, `tilt`, `quasi-monte`, `sobol`, `girsanov`, `likelihood ratio` and
`quadrature` (re-checked 2026-12-21; conditional MC, control variates and
antithetics are the levers it does name). So the manual arm could not have supplied
them —
and the measured identity of naked and manual on V1 is what says the lever Opus used
came from the model, not the reference material.

### Seed-resolved on the hinge — `fnl_seed_study.py`, k=16, $0

The screen's single graded seed is not readable. `--seed-study` could not do this:
the harness's own study reports `moment_frac_tol`, and on this suite the moments are
the axis nobody loses on. So `fnl_seed_study.py` re-grades all 18 archived solvers
at `verify.seed_study_seeds()` (1000..1015) on the **hinge**, after first requiring
each to reproduce the error the screen recorded for it at the contract seed. 18
studied, 0 skipped. Record: `fnl_seed_study.json`.

**The single graded seed misreads a unit by up to 29.8x.** `V5 naked rep1` graded at
0.0047x of its gate and has a median of 0.1404x; `V5 naked rep3` graded at 0.1795x
and has a median of 0.0408x — the same solver family read as near-exact on one draw
and as the worst of its arm on another. Per-unit `p90/p10` spreads run 3.6x to 16.1x.

Median hinge error at k=16, against the `r0`/`r3'` ladder this suite was calibrated
on (BUILD.md §2):

| id | Opus's best seed-resolved median | `r0` direct average | `r3'` reference ceiling | Opus over `r0` | **margin left to `r3'`** |
|---|---|---|---|---|---|
| V1 | 0.721% | 1.587% | 0.043% | 2.20x | **16.8x** |
| V5 | 0.102% | 0.310% | 0.010% | 3.04x | **10.2x** |
| U2 | 0.0767% | 100% | 0.998% | 1304x | **0.1x — Opus beats the reference by 13x** |

### This corrects the single-seed reading of all three entries

**V1 and V5 are C2-shaped, not C1-shaped.** The single-seed screen suggested Opus sat
at 1.2% on V1 with little left; seed-resolved it sits at **0.721%**, having taken
only **2.20x of the 35.7x** available. A 16.8x reference margin is far above the
2.409x D04 was a resolved win on. Both entries are live win candidates, and the
reason is that Opus writes conditional MC — the one lever the manual *does* name,
and the lever BUILD.md §2 measured as worth 1.4x — while the margin lives in
enumerating the Poisson count, which it does not reach for when the entry is easy
enough to pass without it.

**U2 is dead beyond rescue, and `r3'` was never the ceiling.** Opus's best unit sits
at 0.0767%, **13x better than the `r3'` estimator this suite treated as the best
available**, and 1304x better than the direct average. The one consolation is that
`naked rep1`'s importance-sampling solver fails **2 of 16 seeds** (p90 = 1.110x of
gate), so the entry is not uniformly passed — but 5 of 6 units pass 16/16, and a
breaker that depends on which solver the model happens to draw is not a breaker.

So the U2 lesson is sharper than "the gate was reachable": **the reference estimator
a forced-failure gate is calibrated against must itself be assumed beatable.** U2's
6% gate was set at 3.7x inside what `r3'` could do, and Opus went 13x past `r3'`.

---

## The pipeline column (2026-12-21) — two resolved wins, both clearing best-of-3

```
AUTONUMERICS_ACCURACY_SEEDS=16 uv run python benchmark/run.py --only V1,V5 \
    --fresh --seed-study 16 --timeout 3600 \
    --results-json docs/win-candidates-5/pipeline_wc5.json
```

Same `mixed:opus+sonnet` agent defaults as the recorded wc3/wc4 columns. U2 was
dropped: Opus already beats the `r3'` reference on it by 13x, so there is nothing
left to contest.

| | verdict | score | cost | wall |
|---|---|---|---|---|
| V1 `sde_jump_series_moderate` | VERIFIED_PASS | 10 | **$6.0801** (opus $3.8791 + sonnet $2.2010) | 19.3m |
| V5 `sde_jump_series_common` | VERIFIED_PASS | 10 | **$6.8497** (opus $4.6162 + sonnet $2.2334) | 20.4m |
| total | 2/2 verified-pass | | **$12.9298** | 53.0m |

Both costs recorded non-null, unlike C1's in the batch-1 run, where the conductor
timed out before the cost block was written.

### Seed-resolved, paired, on the functional axis

`--seed-study 16` was passed for parity but measures `moment_frac_tol`, the axis every
branch on this suite passes. The column is resolved by `fnl_seed_study_pipeline.py`
against `fnl_seed_study.py`: both sides re-graded on the **hinge** at the same 16
seeds, paired seed by seed, reduced as the rest of the corpus is (geomean of per-seed
ratios + two-sided sign test). Baseline = the Opus **naked** arm's three draws.

| | pipeline median | Opus med3 | Opus best3 | vs Opus med3 | vs Opus best3 |
|---|---|---|---|---|---|
| V1 | 0.00219x gate (0.0175% err) | 0.1209x | 0.0386x | **65.539x, 16/16, p=0.00003 ✔** | **21.053x, 15/16, p=0.00052 ✔** |
| V5 | 0.00504x gate (0.0126% err) | 0.1404x | 0.0408x | **32.682x, 16/16, p=0.00003 ✔** | **8.260x, 16/16, p=0.00003 ✔** |

The manual arm agrees and is *weaker* for the baseline, so the naked arm is reported
as the conservative read: V1 50.478x/50.478x, V5 36.485x/28.866x, all 16/16.

### Why these are only the second and third entries to beat best-of-3

Before this column, **C2 was the only entry in 21 that cleared Opus's best of three.**
V1 and V5 now do too, and for the same structural reason: the margin is an *estimator*
margin on an exactly-samplable law, so it is available to a solver that reaches for it
and invisible to one that does not. The screen showed Opus reaching for conditional MC
— the one lever the manual names, worth 1.4x — and stopping there.

What the pipeline shipped instead:

| entry | shipped plan | the lever |
|---|---|---|
| V1 | `1-exact-transition-conditional-cv` | integrate X out given the jump sum, then a **least-squares regression control variate** on the count indicators and `A, e^A, e^{2A}`, with control means from the Kummer `1F1` MGF in closed form |
| V5 | `1-exact-logstep-conditional-strati` | conditional MC + **stratification** |

Neither is `r3'`, the reference this suite was calibrated against, and V1's shipped
plan **beats** `r3'`: 0.0175% against 0.043%. That is the second time in this batch
that a model-written estimator passed the ceiling I set for it — the first was Opus on
U2 — and it is the clearest argument in the record against ever treating one's own
best reference estimator as a bound.

### The ranker chose correctly, which is not the default here

Per-plan seed-resolved medians (fraction of gate):

| entry | shipped | alternative 1 | alternative 2 |
|---|---|---|---|
| V1 | **0.002x** | 0.097x (`2-milstein`) | 0.099x (`3-euler-maruyama`) |
| V5 | **0.005x** | 0.012x (`2-milstein-stratified-cv`) | 0.165x (`3-euler-maruyama`) |

The winner is 44x better than the next plan on V1. Worth stating because the corpus
records the opposite failure twice — G03's 185x regret and H07's 5.76x loss were both
*ranking* defects, where the better plan existed and was not shipped.
