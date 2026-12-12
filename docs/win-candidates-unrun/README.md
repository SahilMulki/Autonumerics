# The nine un-run win candidates, run (2026-12-11)

`AUTONUMERICS_ACCURACY_SEEDS=16 python3 benchmark/run.py --only C1,D03,W02,W03,W04,W05,W08,W10,W15
--fresh --seed-study 16 --timeout 3600 --results-json benchmark/results/pipeline/wc_unrun9.json`

Every registered win-candidate entry has now been through the pipeline: 16 of 16. **$42.97
recorded** (C1's cost is unrecorded -- its conductor timed out before the cost block was
written -- so the true total is roughly $48-50), about 3.7 hours of wall clock. All 27
solvers, the three `STATE.md`s per entry, the results JSON and the report are here.

**8 of 9 completed; C1 hit the 3600 s timeout** with `phase: running` and plan 3 still at
`await_evaluator`, so its verdict is RUN_ERROR. It was graded anyway (`graded_incomplete:
true`), and its winner was chosen by **fallback**, not by the ranker -- see the C1 section,
because its result does not depend on the part that was cut off.

Verification: **all 9 pass at score 10.** 5 VERIFIED_PASS (W03, W08, W10, W15, D03), 3
UNDERCLAIM (W02, W04, W05), 1 RUN_ERROR (C1).

## The head-to-head

The baseline is the registry screen: 3 reps x 2 models, **manual arm** (`manuals:
['manual']`, `c0-manual/` -- batch 1 was NOT naked; only wc3's G and wc4's D were). The W
rows below are **single seed on both sides** and were superseded within the day by the
16-seed functional studies in `w{08,10,15}_paired.txt` -- see "The single-seed W rows were
noise". Three of them are now known to be wrong, one of them badly. They are kept here as
recorded.

| id | route | pipeline | gate | Opus med3 | Opus best3 | Sonnet med3 | Sonnet best3 | vs O.med3 | vs O.best3 |
|---|---|---|---|---|---|---|---|---|---|
| W02 | pathwise | 0.07558 | 0.1 | 0.07539 | 0.07539 | 0.07539 | 0.07539 | 0.997× | 0.997× |
| W03 | pathwise | 0.01539 | 0.03 | 0.01539 | 0.01539 | 0.01539 | 0.01539 | **1.000×** | 1.000× |
| W04 | pathwise | 0.04884 | 0.1 | 0.04879 | 0.04879 | 0.04879 | 0.04879 | 0.999× | 0.999× |
| W05 | pathwise | 0.005188 | 0.03 | 0.005188 | 0.005152 | 0.005188 | 0.005152 | **1.000×** | 0.993× |
| W08 | functional | 8.470e-04 | 0.02 | 3.011e-04 | 3.011e-04 | 3.011e-04 | 3.011e-04 | ~~0.355×~~ | ~~0.355×~~ |
| W10 | functional | 1.560e-06 | 1e-04 | ~~1.602e-04~~ | ~~1.400e-04~~ | ~~1.602e-04~~ | ~~4.906e-05~~ | ~~103×~~ | ~~89.8×~~ |
| W15 | functional | 1.406e-03 | 0.01 | 2.366e-04 | 1.020e-04 | 9.913e-04 | 2.677e-04 | ~~0.168×~~ | ~~0.073×~~ |
| D03 | moments, 16 seeds | 0.02220 | 1.0 | 0.03105 | 9.730e-04 | 0.03317 | 0.03288 | 1.40× | 0.044× |
| C1 | moments, 16 seeds | 0.26206 | 1.0 | 0.26206 | 0.18982 | 0.26206 | 1.166e-13 | **1.000×** ⁰/₁₆ | 0.544× |

**Zero resolved wins. One resolved LOSS, W10 -- see below; the 103× in that row is an artifact and the corrected number is 0.118× against the pipeline.**

## The agreement test now includes the pipeline

Four of the seven W entries put the pipeline on the baseline's number to 3-6 significant
figures: W03 and W05 to **six** (0.0153865 and 0.00518762, matching Opus rep1/rep2 exactly),
W04 to four, W02 to three. The mechanism that killed the W block as a *baseline* screen --
both models write the same technique, the fixed seed hands it the same sample, the two
programs compute the identical estimator -- extends to a third, agentic writer with a plan
pool and nine evaluator iterations. The pipeline is not a different kind of writer here; it
is a third draw from the same distribution.

W03 is the one entry whose pool discriminated: `3-milstein` **failed** in-pool at score 6,
the only in-pool failure in the nine. Both one-shots wrote the passing scheme anyway.

## C1: the 783× was measured, offered, and not taken

This is the result that matters most, and it does not depend on the timeout.

C1's pipeline 16-seed median is **0.2620623451607603**. The i.i.d. exact-law floor measured
in `../win-candidates-3/floors_c.json` is **0.262062345160739**. They agree to **12
digits** (max per-seed relative difference 4.34e-12), and both equal Opus's and Sonnet's
median-of-3 -- paired geomean **1.000×**, 0/16 seeds for Sonnet, 4/16 for Opus.

Against the stratified floor the pipeline is **0.001277×, 0/16 seeds, p<0.001** -- i.e. it
left the entire **783×** on the table, the headroom that was the whole reason to run C1.

It is not a ranking failure. All three plans sit at or behind that number -- 0.2621 /
0.3169 / 0.2813 on 16 seeds -- so the pool oracle is the same i.i.d. sampler and a perfect
ranker gains nothing. The winner was picked by `fallback` at a tie, and it happened to be
the pool's best.

The winning solver (`C1/1-exact-gaussian-kernel.solver.py`) explains the miss in its own
comment. Its graded path is one line:

```python
X = mT + sT * rng.standard_normal(num_paths)
```

and above it:

> `# No antithetic pairing: pairs (Z, -Z) make the mean exact but duplicate the squares,`
> `# halving the effective sample of the variance estimator, which is the binding moment`

So it **did** consider variance reduction, rejected antithetics for a correct reason, and
never considered **stratifying** the one Gaussian it draws -- which is exactly the move that
is worth 710× here and which the C2 pool found unprompted twice in two runs. The gap
between C1 and C2 is not the mathematics; both reduce to a single Gaussian coordinate.

Two smaller things from C1's record. Its single-seed grading ranked `3-euler-maruyama-
substepped` **4.5× better** than the winner (0.043 vs 0.193); the 16-seed study reverses it
to 7% *worse* (0.2813 vs 0.2621) -- `plan-notable-sde.md` §8g again, on a fresh entry. And
`--timeout 3600` was not enough: C1 is the first entry in the corpus to exhaust it.

## The single-seed W rows were noise, and one of them inverted

`verify.sde_seed_study` returns `not_applicable` on a functional entry -- it re-grades graded
moments, and W08/W10/W15 declare none. `functional_seed_study.py` is the same study on the
functional: re-run each solver at the same 16 seeds, score it with `V._functional_errs` and
the entry's own `_functional_tols`. Both sides, all nine solvers per entry. $0, 11 minutes
for the three. Every solver re-grades at its contract seed to the value its run recorded.

| entry | single seed said | 16 seeds say | ranker regret, single seed -> 16 seeds |
|---|---|---|---|
| **W10** | **103×** for the pipeline | **0.118× against it**, 1/16, **p=0.001** (opus med3); best3 0.053× | 2.19× (p=0.210) |
| W15 | 0.168× against it | 1.518×, 12/16, p=0.077 | **13.78× -> 1.478×** (p=0.804) |
| W08 | 0.355× against it | 1.565×, 9/16, p=0.804; best3 0.985× | 1.867× -> 1.231× (p=0.804) |

Three readings, three reversals of sign, and **the p90/p10 spread on these entries runs
6×-71×** -- a single draw on the functional route carries no information at all here.

### W10's 103× was a stale truth, not just noise

The batch-1 screen graded W10 against **`functional_tol` 0.005 and a superseded `bond`
truth**; the current spec declares 1e-04 and `bond = 0.6951788881845377`. The *same six
solvers* re-graded against the current truth are at 8.4e-08 to 4.2e-06 rather than the
screen's 1.4e-04 to 1.6e-04 -- a fact already on disk in
`benchmark/results/baselines/oneshot_w10_tightgate_{opus,sonnet}.json`, which I did not read
before quoting the row. So the 103× compared the pipeline on the corrected truth against
baselines on the old one. W10 is the only entry of the nine whose gate moved; W02-W05, W08
and W15 screens are on current gates.

Corrected, with both sides on the current truth and 16 seeds:

| side | median frac-of-gate | p10 | p90 | spread |
|---|---|---|---|---|
| pipeline `1-exact-chi2-substep-cv` | 0.0941 | 0.0116 | 0.234 | 20.1× |
| pipeline `2-exact-chi2-bessel-bridge-cv` (shipped) | 0.1056 | 0.0137 | 0.329 | 24.0× |
| pipeline `3-milstein-truncated-cv` | 0.1189 | 0.0441 | 0.268 | 6.1× |
| opus rep1 / rep2 / rep3 | 0.00617 / 0.00705 / 0.0302 | | | 18.9× / 1.2× / 1.3× |
| sonnet rep1 / rep2 / rep3 | 0.0650 / 0.0418 / 0.00682 | | | 22.7× / 1.0× / 1.2× |

**W10 is a resolved loss**: opus med3 **0.1178×, 1/16 seeds, p=0.001**; opus best3 0.0528×;
sonnet med3 0.3893×, 2/16, p=0.004. The pipeline's whole pool sits an order of magnitude
behind the baseline's median draw, so it is not a ranking failure either. The one entry that
looked like a live margin is the clearest loss in the batch.

### There is no W15 selection failure to fix

The 13.8× regret does not exist. Shipped `2-heun-tau-leap-cv` has a 16-seed median of
**0.05115** against `1-exact-event-time-cv`'s **0.04837** -- **1.478×, 9/16, p=0.804**. The
13.78× was the contract seed landing near plan 1's p10 (0.0102 against a 0.0484 median) and
near plan 2's p90. W08's 1.867× is likewise 1.231× and unresolved.

And `pipeline/1-exact-event-time-cv` is the same program as **opus/rep3**: median 0.0483711,
p10 0.0172495, p90 0.110186, spread 6.39×, contract 0.0102049 -- identical to six digits on
every statistic. On W08, five of the six baseline draws agree with each other to six digits
(0.0866616, spread 70.90×). The agreement test does not just cover the pipeline; it covers
the pipeline's *best* plan, which is a program a one-shot already wrote.

## Programme tally, with all 16 entries run

| | entries | resolved wins vs a median one-shot | resolved wins vs best-of-3 |
|---|---|---|---|
| all win candidates | 16 | **2** (C2, D04) | **1** (C2) |
| this batch (9) | 9 | 0 | 0 |

Of the 38 designs considered, 16 became entries, 96 of 96 one-shot draws passed, and the
programme ends with two resolved wins -- neither of them from this batch, and the better of
the two found by correcting a floor measurement rather than by authoring. C1 is the entry
that had the headroom and could not reach it.
