# The selection ceiling: oracle on both sides

**Date:** 2026-12-05. **Spend: $0** — every number here is a re-reduction of recorded files.

## The question

`rebaseline-manual-arm/README.md` flagged an asymmetry it could not resolve:

> the pipeline's ship is a blind pick among ~3 plans while the baseline gets the median
> of 3 attempts, so the comparison is asymmetric in the pipeline's favour

and measured that handing the baseline its **best** of 3 manual draws instead of its
median flips both suites (0.611x, 0.696x). That is oracle selection on one side only,
so it answers nothing by itself. The symmetric question had never been asked:

> Give **both** sides their best of ~3 candidates. Who wins?

This is the question that decides whether selection is the project's gap. If the
pipeline wins under matched selection, the deficit is a ranker defect and the fix is
engineering on recorded data. If it does not, no ranker fix can reach it.

## Metric and method

One unit on both sides: **harness error as a fraction of that entry's own gate**,
computed by `rank_study._c0_error` and `harness_by_plan.plans[*].harness_error` — the
pipeline's own code, so the metric cannot drift between the halves.

* **pipeline oracle** = the lowest harness error among the ~3 plans the run actually
  wrote (`pools()['best']`). Achievable without writing a better solver.
* **baseline best** = the lowest of the 3 recorded one-shot draws.

Both are "best of ~3 candidates". Neither side gets a blind pick.

### Validation gate

The reduction reproduces the published pipeline column before reporting anything new:

| suite | reproduced | note |
|---|---|---|
| BENCHOP (2.1) | **10/10** | needs `benchop_b03_sonnet_run4.json`; B03's pool is in its own file |
| SciML (2.2) | **8/9** | M09 explained below |

Two file-level corrections this gate forced, both of which would have silently produced
a wrong answer:

1. **`rank_study.SCIML` is the wrong pipeline run for this join.** It scores the
   *probe* pools; the published SciML column is **run 3**
   (`pipeline/sciml_run3/sciml_run3.json`). Different run, different winning plans —
   the probe ships `2-milstein` on M05, run 3 ships `1-ito-taylor-1p5`. Confirmed by
   name: run 3's winners reproduce 2.2's "winning plan" column entry for entry.
2. **M09's miss is an artifact of the *check*, not the join.** M09 carries three
   functionals with three different tolerances (0.02 / 0.016 / 0.029), and its
   gate-relative worst (`cross_moment_x1x2`) is a *different* functional than its raw
   worst (`second_moment_x2`). So un-normalising a fraction-of-gate by one scalar gate
   is ill-defined there. The join never un-normalises. Note which way this cuts: 2.2's
   published column is the **raw** worst error, while the gate-relative worst is what
   the harness actually gates on — the join's metric is the more defensible of the two.

## Result

`ratio = baseline error / pipeline error`; **above 1.0 favours the pipeline.**

| suite | baseline arm | shipped vs base median *(published frame)* | **ORACLE vs base BEST** *(symmetric)* | pipeline wins |
|---|---|---|---|---|
| SciML | manual x3 | 3.991x | **0.736x** | 2/9 |
| BENCHOP | manual x3 | 1.867x | **1.092x** | 4/10 |
| *geomean, both* | | *2.730x* | ***0.896x*** | |
| notable | naked x3 *(no manual arm exists)* | 1.440x | 1.651x | 3/9 |
| SciML | naked x3 *(reference)* | 6.068x | 4.279x | 6/9 |

### Decomposition, against the same baseline best draw

| suite | as it ships (blind) | perfect ranker | **ranking headroom** |
|---|---|---|---|
| SciML (run 3) | 0.678x | 0.736x | **1.086x** |
| BENCHOP | 0.749x | 1.092x | **1.457x** |
| notable | 1.440x | 1.651x | **1.147x** |

## Findings

**1. At matched selection power the two are a wash: 0.896x across the two
manual-equipped suites.** Not a pipeline win, not a rout. The published 2.730x is
almost entirely the selection asymmetry the re-baseline suspected.

**2. The ranker headroom is 1.09x-1.46x, not 3.12x.** `rank_study --corpus sciml`
reports a regret geomean of 3.120 and an oracle ceiling of 0.377 — but **those are the
probe pools.** On run 3, the run the published column comes from, the ranker is already
near-optimal: shipped and oracle are *identical* on 6 of 9 entries, worth 1.086x in
total. The large regret numbers live on a run that was superseded. This corrects the
headroom estimate I gave before running the join, which came from the probe.

**3. The asymmetry was never the pipeline's to lose — it was the baseline's to gain.**
Moving to oracle-vs-oracle costs the pipeline little (it was already picking well on
run 3) and buys the baseline a great deal: SciML's baseline improves 5.4x from median
to best-of-3, BENCHOP's 1.7x. **The baseline's draw-to-draw variance is the pipeline's
real competitor**, and a structured 3-plan pipeline is, on accuracy alone, about as
good as drawing 3 times and keeping the best.

**4. But best-of-3 is an oracle the baseline cannot actually run.** Picking the best of
3 draws requires knowing the answer. The pipeline's pick is *blind* and achievable; the
baseline's is not. So 0.896x is not a deliverable comparison in either direction — it
is an upper bound on the baseline that no user of a one-shot can realise. The
deliverable comparison is still shipped-vs-median, and that is 2.730x.

**This is the claim that survives:** the pipeline's asset is not better plans, and not
better ranking of them — at matched selection power both are a wash. It is that the
pipeline **can select at all without ground truth.** Which is the verification thesis,
now with a measured bound on what it is worth.

## Caveats, all of which cut against the numbers above

* **Single seed.** These are single-seed harness errors.
  `paper-results-review.md` SS4.1 is the standing objection: notable's seed-resolved
  entries geomean 0.74x while its single-seed entries geomean 6.58x. Every ratio in
  this document inherits that. The notable row especially.
* **notable has no manual-equipped baseline**, so its 1.651x is measured against a
  weaker (naked) opponent and is *not* comparable to the SciML and BENCHOP rows. It is
  listed for the decomposition only.
* **BENCHOP is cross-model** — pipeline @ Sonnet, baseline @ Opus. Pre-existing and
  documented at `where-the-pipeline-wins.md` 2.1.
* **"Best of ~3" is not the same object on both sides.** The pipeline's 3 plans come
  from one run and share its context; the baseline's 3 draws are independent. Shared
  context plausibly makes 3 plans *less* diverse than 3 draws, which would favour the
  baseline's ceiling for a reason that has nothing to do with quality.

## The experiment this leaves open

Finding 4 names the one control nobody has run: **give the baseline 3 draws *and* the
pipeline's own verification-based picker.** That is the honest head-to-head — blind
selection on both sides, which is what both would actually ship. It cannot be done at
$0: the recorded one-shot draws carry harness verdicts but not the self-reported
diagnostics a truth-free picker reads. It needs a run.

Its outcome is the project's headline. If the pipeline's selection beats a one-shot's
self-selection, the verification thesis is demonstrated rather than argued. If it does
not, the pipeline is a more expensive best-of-3.

## Files

* `join.py` — the join, with the validation gate. Re-runs at $0.
* `join-output.txt` — its output, as of 2026-12-05.
