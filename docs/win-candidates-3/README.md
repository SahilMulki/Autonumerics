# `win-candidates-3` — batch 2's Group A, authored and screened (2026-12-05)

Three stiff-drift SDE entries (`docs/sde-win-candidates-2.md` Group A, gitignored; §22–§23
hold the full record). Own suite so batch 2's recorded 2-entry screen denominator cannot move.

| id | slug | equation | truth |
|---|---|---|---|
| G01 | `sde_arrhenius_stiff` | `dX = -L(e^X - K)dt + s dW`, L=50 K=2 s=1 | Kolmogorov, spread 4.7e-10 |
| G02 | `sde_monostable_cubic_stiff` | `dX = -L(X^3 + X - K)dt + s dW`, L=12.5 K=2 s=1 | Kolmogorov, spread 6.3e-10 |
| G03 | `sde_localised_stiff_rational` | `dX = (c - L X/(eps+abs X))dt + s dW`, L=10 c=5 eps=0.2 s=0.3 | Kolmogorov, spread 2.3e-08 |

Scalar with additive noise, so `_kolmogorov_general` solves the backward equation to machine
precision: **the ground truth carries no Monte-Carlo error at all.**

## Branch table (verified through the real sandboxed verifier)

`reference-solvers/` holds the six solvers behind the three correct/wrong pairs.

| scheme | G01 | G02 | G03 | verdict |
|---|---|---|---|---|
| Euler–Maruyama | 620%, 571743% | DIVERGES | 1.55%, 32.6% | **FAIL** |
| tamed Euler | 2.54%, 1507% | 1.37%, 341% | — | **FAIL** |
| split-step, exact drift flow + full noise | 0.31%, **696%** | — | — | **FAIL** |
| drift-implicit, theta = 1 | 0.24%, **66.7%** | 0.38%, **50.0%** | 0.91%, **19.4%** | **FAIL** |
| semi-implicit, theta = 1/2 (trapezoidal) | 0.006%, 0.084% | 0.001%, 0.31% | 0.043%, 0.003% | PASS |
| exponential / OU-matched step | 0.67%, 0.30% | 1.04%, 0.85% | 2.10%, 0.046% | PASS |

(mean %, variance %). The **variance carries every verdict**; every failing scheme is accurate
on the mean, and on G03 Euler's mean beats the correct branch's — so `mean_tol` is deliberately
loose (2–4%) and `var_tol = 3%` decides.

## Screen result: 18 of 18 PASS, and why that is not a win for the baseline

Naked (no manual), Opus + Sonnet, 3 reps each. $2.02, 10.6 min.
`oneshot_wc3_screen_{opus,sonnet}.json`; all 18 submitted solvers in `solvers/`.

Not one of the seven measured failing schemes appeared. But **14 of 18 solvers refined the
forced step internally** (`h = dt/M`, with `M` picked expressly to make `a*h` small), which
removes the effect the entries are built on. 9 of 9 Opus units substepped; 4 Sonnet units are
honest passes at the forced step.

**The structural finding:** the graded `dt` bounds only the *outer* iteration, never the
integrator's internal resolution, and nothing on the moments route measures the effective step
— the two-path-count check varies `num_paths`, and the work-precision sweep records solve time
without gating on it. So **any entry whose discriminator is "scheme X is inaccurate at step h"
is unenforceable on the moments route.** Step-size traps belong on the **pathwise** route,
which hands over increments on a harness-owned grid and already runs a `dt`, `dt/2`, `dt/4`
ladder. This closes Group A as a design, independently of its mechanism being falsified in
`docs/rebaseline-manual-arm/`.

## Headroom on everything the baseline has been run on, seed-resolved (2026-12-06)

`win-candidates-4` closed with one resolved pipeline win (D04, 2.409x vs Opus
median-of-3, 13/16 paired seeds, p=0.021). The question this section answers is which
of the *remaining* entries -- the ones that have a baseline column but no pipeline
column -- are worth a pipeline run: **G01-G03** here, **C1-C2** in `win-candidates-2`,
and D03, which `win-candidates-4/README.md` already excluded.

The selection criterion is **measured headroom**, not expected difficulty. At a fixed
path count and seed the error of a *perfect* scheme is not zero -- it is Monte-Carlo
noise -- so an entry whose baseline already sits at that floor cannot be won by any
solver, however good. Headroom is the ratio between the two, and it is an upper bound
on any win.

### Both sides, same metric, same seeds

Everything below is the harness's own `verify.sde_seed_study` at
`SEED_STUDY_BASE..+16` (seeds 1000-1015), scored as the worst graded moment as a
fraction of its own declared tolerance.

| side | what it is | script |
|---|---|---|
| floor | known-correct scheme refined to 25 substeps (G01-G03); exact fBm-path sampler by Cholesky, which also produces the `avg` functional (C2); a draw from the exact Gaussian terminal law (C1) | `floors.py`, `floors2.py` |
| baseline | the 30 archived one-shot solvers re-graded, reduced per seed to the median of their 3 reps and to their best | `candidate_seed_study.py` |
| headroom | geomean over the 16 seeds of `baseline_median3 / floor`, paired seed by seed | `headroom.py` |

**Validation gate: 30 of 30 solvers reproduced their recorded contract-seed error
bit-identically** before any study was run (`candidate_seeds.log` equivalent is the
`contract-seed ... vs recorded ...` line on each row of `candidate_seed_study.json`).
Pairing is what makes the ratios testable: both sides are graded at the *same* seeds,
so the shared Monte-Carlo noise cancels and a sign test applies.

### Result

| entry | model | floor | baseline med3 | baseline best3 | headroom | seeds | p | best3/floor |
|---|---|---|---|---|---|---|---|---|
| G01 | opus | 0.0798 | 0.0620 | 0.0258 | 0.84x | 6/16 | 0.454 | 0.39x |
| G01 | sonnet | 0.0798 | 0.1189 | 0.0378 | **1.61x** | 13/16 | **0.021** | 0.47x |
| G02 | opus | 0.0864 | 0.0691 | 0.0691 | 0.91x | 7/16 | 0.804 | 0.91x |
| G02 | sonnet | 0.0864 | 0.2615 | 0.0588 | **4.66x** | 16/16 | **0.000** | 1.06x |
| G03 | opus | 0.0738 | 0.0364 | 0.0311 | 0.77x | 5/16 | 0.210 | 0.44x |
| G03 | sonnet | 0.0738 | 0.0940 | 0.0510 | 1.71x | 11/16 | 0.210 | 0.80x |
| C1 | opus | 0.2621 | 0.2621 | 0.1898 | 1.00x | 7/16 | 0.804 | 0.54x |
| C1 | sonnet | 0.2621 | 0.2621 | 0.0000 | 1.00x | 7/16 | 0.804 | **0.00x** |
| C2 | opus | 0.1511 | 0.2067 | 0.0993 | 1.02x | 8/16 | 1.000 | 0.51x |
| C2 | sonnet | 0.1511 | 0.1273 | 0.0931 | 0.68x | 9/16 | 0.804 | 0.47x |

### Four findings

1. **Against Opus there is no headroom left anywhere in the pool.** 0.77x-1.02x on all
   five entries: Opus's median of three cold draws already sits at the Monte-Carlo
   floor. The programme's original target -- an entry where the pipeline out-accurates
   one-shot Opus -- is not merely unmet on these entries, it is *measurably
   unreachable* on them. D04 was the last entry that had room, and it was spent.
2. **The one real case is G02 against Sonnet: 4.66x, 16 of 16 paired seeds, p<0.001.**
   And it is bias, not luck: Sonnet's reps 1 and 2 sit at median 0.267 and 0.337 with
   p90/p10 spreads of only 1.53x and 1.35x. A tight spread at a high median is a
   reproducible scheme error, which is the one thing a pipeline could actually repair.
   Sonnet is also the pipeline's own solver model, so this is the matched comparison:
   the same model, with and without the scaffolding.
3. **C1 is unwinnable and proves it twice.** Its gate (0.5% on both moments at 1M
   paths) sits *below* the sampling floor -- the exact-law sampler scores 0.262 of
   gate -- and Sonnet rep3 independently found the closed form and scored 8.5e-14.
   A baseline draw at zero error cannot be beaten.
4. **Best-of-3 remains out of reach on 9 of 10 cells** (0.00x-0.91x, G02/Sonnet's 1.06x
   the lone exception). Same conclusion as `docs/selection-ceiling/`: the baseline's
   draw-to-draw variance, not its median, is the real competitor -- and best-of-3 is
   still an oracle no one-shot user can run.

### What this licenses

A pipeline run on **G02 first**, then G03 and G01 for the rest of the suite's column.
C1, C2 and D03 are excluded on measured headroom, and C1/C2 additionally sit on the
`c0-manual` arm while wc3 and wc4's baselines are naked `c0` -- a different column.
The honest statement of what a win on G02 would and would not show is in finding 2:
it is a Sonnet-vs-Sonnet result, not an answer to the Opus question.

## Pipeline column complete: G01, G02, G03 (2026-12-06)

All three ran, 3 plans each, every plan graded and seed-resolved at k=16.
$9.81 total (G01 $3.82, G02 $4.66, G03 $1.33) against $2.02 for all 18 naked draws
-- 4.9x the entire screen. Results copied here as `pipeline_wc3.json` /
`pipeline_wc3.REPORT.md`, since `benchmark/results/*` is gitignored; the paired
analysis is `paired_analysis.py` / `.txt`, and the two state ledgers plus G03's
discarded plan are under `pipeline-artifacts/`.

### Every plan, 16-seed median fraction of gate

| entry | verdict | plan | contract seed | 16-seed median | shipped | certified |
|---|---|---|---|---|---|---|
| G01 | VERIFIED_PASS | `1-strang-bridge-substep` | 0.1038 | **0.0864** | ✔ | ✔ |
| | | `2-exact-flow-variance-matched` | 0.1970 | 0.1774 | | |
| | | `3-local-linearisation` | 0.3543 | 0.3350 | | |
| G02 | **UNDERCLAIM** | `1-exponential-euler-linearised` | 0.2142 | 0.1573 | | |
| | | `2-implicit-midpoint` | 0.1827 | **0.1346** | ✔ | |
| | | `3-strang-split-exact-ou` | 0.7998 | 0.8843 | | ✔ |
| G03 | VERIFIED_PASS | `1-stochastic-trapezoidal` | 0.0138 | **0.0867** | ✔ | ✔ |
| | | `2-stationary-law-inverse-cdf` | 0.00024 | **0.00033** | | |
| | | `3-local-linearization` | 0.5004 | 0.5148 | | |

All nine plans PASS at 10/10, 16/16 seeds. Every entry's shipped solver passes too.

### Head-to-head, paired seed by seed

Baseline is the archived naked screen re-graded at the same seeds (validation gate
30/30 bit-identical, previous section), reduced *per seed* to the median of its 3
reps and to its best. Ratios are baseline / pipeline, so >1 means the pipeline is
more accurate; the sign test counts how many of the 16 seeds it holds at.

| entry | vs Opus med3 | vs Opus best3 | vs Sonnet med3 | vs Sonnet best3 |
|---|---|---|---|---|
| G01 | 0.752x, 7/16 | 0.347x, 2/16, p=0.004 | 1.442x, 12/16, p=0.077 | 0.418x, 3/16, p=0.021 |
| G02 | **0.318x, 1/16, p=0.001** | 0.318x, 1/16, p=0.001 | **1.624x, 15/16, p=0.001** | 0.370x, 2/16, p=0.004 |
| G03 | 0.681x, 6/16 | 0.387x, 3/16, p=0.021 | 1.518x, 10/16 | 0.708x, 5/16 |
| geomean | **0.546x** | **0.350x** | **1.526x** | **0.478x**  |
| pooled | 14/48, p=0.006 ✗ | 6/48, p<0.001 ✗ | 37/48, p<0.001 ✔ | 10/48, p<0.001 ✗ |

(Pooling is approximate: the three entries share seeds.)

**Two resolved verdicts, pointing opposite ways.** The pipeline beats *Sonnet's*
median of three cold draws by 1.526x (37 of 48 paired seeds, p<0.001) and **loses to
Opus's** by 0.546x (14 of 48, p=0.006). Sonnet is the pipeline's own solver model, so
the first is the matched with/without-scaffolding comparison and the second is the
cross-model one. Against either model's best of three the pipeline loses, resolved.

### The ranker: G03 is the largest ranking defect this project has measured

| entry | paired regret (shipped / best plan in its own pool) | seeds | p |
|---|---|---|---|
| G01 | 1.00x | 0/16 | — |
| G02 | 1.31x | 4/16 | 0.077 |
| G03 | **185.25x** | **16/16** | **<0.001** |

G03's pool contained `2-stationary-law-inverse-cdf`: it draws X(1) from the
stationary density by inverse CDF on **stratified** uniforms, declares that it
consumes no `dW` and returns no path integrals, and scores a 16-seed median of
**0.00033** of gate. The pipeline shipped `1-stochastic-trapezoidal` at 0.08673
instead. Its own surrogate agreed about the ordering before any grading -- plan 2's
`est_err` 6.82e-06 against plan 1's 5.54e-04 -- and the agreement gate recorded
`1 vs 2 AGREE 5.49e-04`. **Plan 1 was shipped because it was the only one of the two
that could be certified**: plan 2 produces no paths, so the convergence ladder has
nothing to measure, and it stayed `state: unfinished, certified: false, score: 9`
against plan 1's certified 10. A perfect ranker on this one entry would have scored
**126x** against Opus's median and **281x** against Sonnet's, both 16/16, p<0.001.
This is `docs/where-the-pipeline-wins.md`'s "order component outvoted accuracy" class
with a new and much larger instance, and the outvoting component this time is
*certification itself*.

### G02's UNDERCLAIM: the certified pick was 6.6x worse than the ranked pick

`cli.py rank` chose `2-implicit-midpoint` (SQI, uncertified); the only certified plan
was `3-strang-split-exact-ou`; the agreement gate between them came back INCONCLUSIVE
(2.487e-02 independent seeds against a 0.03 tolerance). The harness graded the ranked
pick, which is why the row above reads 0.1346. Had a user followed certification
instead:

| entry | certified plan | median | vs Opus med3 | vs Sonnet med3 |
|---|---|---|---|---|
| G01 | `1-strang-bridge-substep` | 0.0864 | 0.752x, 7/16 | 1.442x, 12/16 |
| G02 | `3-strang-split-exact-ou` | 0.8843 | **0.057x, 0/16, p<0.001** | **0.290x, 0/16, p<0.001** |
| G03 | `1-stochastic-trapezoidal` | 0.0867 | 0.681x, 6/16 | 1.518x, 10/16 |

So on G02 the accuracy ranker beat certification by 6.6x, and on G03 certification
beat the accuracy ranker by 185x. **The two selection signals disagreed on two of
three entries and each was right once.** That is the sharpest available statement of
where the pipeline's selection stands, and it cuts against reading either signal as
the asset on its own.

### Correction to the previous section's floors

The previous section concluded that Opus's median already sat at the Monte-Carlo
floor on these entries, so no win was available. That floor was measured with
**i.i.d.** samplers, and it is not the achievable floor: G03's plan 2 scored 0.00033
against a measured floor of 0.0738 -- **220x below it** -- because stratified
inverse-CDF sampling reduces variance below what i.i.d. draws can reach. The headroom
table is therefore a lower bound on available headroom wherever the terminal law is
tractable and variance reduction applies (`grading.json` records
`exact_terminal_law_admissible: true` for all three of these entries). The reading
that survives is narrower than the one that was stated: *against i.i.d. samplers*
Opus's median sits at the floor, and the pipeline's measured 0.546x against it is
consistent with that.

## Why the column lost to Opus, and what fixes it (2026-12-06)

The shipped column lost to Opus's median of three cold draws by 0.546x (14 of 48
paired seeds, p=0.006). A loss, not a tie, is not what the architecture predicts, so
this section localises it. Everything here is $0 and lives in `fix-probe/`.

**The loss splits in two, and both halves have the same shape:** a scheme that
decouples its own resolution from the graded step is more accurate and becomes
unmeasurable to the verifier, so the pipeline does not ship it. The one-shot baseline
is under no such constraint.

### Half 1: the pipeline obeys a step bound the harness does not impose

`runner.run_solver`'s docstring is explicit that the increment payload "is passed only
for the route that grades a path". G01-G03 are moments-route entries, so **no
increments are supplied on the graded call** -- every solver draws its own noise and
chooses its own internal resolution. The archived Opus draws all substep (`M = 20`,
`h*lambda ~ 0.1`, trapezoidal drift). The pipeline's G02 and G03 plans all take
**one step per graded increment at `h*lambda = 2`**.

The instruction they are following is one the pipeline wrote itself. G02's
`problem_spec.json` `implementation_notes`, from the formulator, says *"use the
supplied dt (no hardcoded step), Nt = max(1, round(T/dt)) and dt = T/Nt"*. Nothing in
`problem.md` -- which both sides read -- says that. The guard is well-motivated (see
half 1b) but it is being read as a prohibition on internal refinement.

Resolving the internal step in the pipeline's **own shipped solvers**, changing nothing
else (`fix-probe/g0{1,2,3}_*.py`, same `verify.sde_seed_study`, same 16 seeds):

| entry | change | shipped | resolved | floor | vs Opus med3: shipped -> resolved |
|---|---|---|---|---|---|
| G01 | `h*lam` 0.1 -> 0.01 | 0.0864 | 0.0517 | 0.0498 | 0.752x (7/16) -> **1.194x** (9/16, p=0.804) |
| G02 | 1 step -> `h*lam` 0.1 | 0.1345 | 0.0430 | 0.0380 | 0.318x (1/16) -> **1.332x** (9/16, p=0.804) |
| G03 | 1 step -> `h*lam` 0.1 | 0.0867 | 0.0372 | 0.0370 | 0.681x (6/16) -> **1.088x** (9/16, p=0.804) |

| pooled | vs Opus med3 | vs Sonnet med3 |
|---|---|---|
| as shipped | **0.546x, 14/48, p=0.006** ✗ | 1.526x, 37/48, p<0.001 |
| step resolved | **1.200x, 27/48, p=0.471** (tie) | 3.355x, 44/48, p<0.001 |

All three land at 9 of 16 seeds -- individually dead ties -- and all three sit at
1.01x-1.13x of the refined floor. **Step resolution alone removes the entire resolved
loss**, and it is not a new scheme or a better plan: it is the plans the pipeline
already wrote, run at a resolution the harness never forbade.

Note `h*lambda <= 0.1` is *not* the rule to write down: G01 already met it and still
needed 0.01. The rule is **refine until the graded moments stop moving**.

### Half 1b: the step bound exists because substepping breaks the order ladder

The guard is not groundless, and this is the trade-off any fix has to carry. Two
idioms, same scheme, common seed (`fix-probe/order_idiom.txt`):

| graded dt | `h <= H_MAX` (M grows) | `M = 20` fixed |
|---|---|---|
| 0.040 | 3.368e-03 | 3.368e-03 |
| 0.020 | 3.368e-03 | 9.512e-05 |
| 0.010 | 3.368e-03 | 3.953e-04 |

With `h <= H_MAX` the error is **flat to four digits** across the ladder: `h` is
pinned, so the error stops depending on the graded `dt` and the order component cannot
resolve. That is measured in the run itself -- G01's plan 1 is the one plan that
bridge-substeps, and it is the one plan whose `order` came back `-` (`fix-probe/rank_output.txt`).

With **M fixed** the mean error falls at ~order 1 while the graded-step accuracy is
*identical* (both idioms agree exactly at dt = 0.04, since M = 20 either way). So the
idiom to prescribe is a **fixed substep count per graded step, declared in the plan**:
it buys the whole accuracy gain and keeps the ladder measurable. Unmeasured caveat:
below `h ~ 0.001` the variance ladder is sampling-limited at 400k paths and the
kernel's order study runs at `conv_num_paths: 20000`, so whether it *resolves* the
restored order there has not been tested.

### Half 2: `score` outranks the quality index, and `score` is not accuracy

`verifylib/cli.py rank` on all three pools:

| entry | decided_by | SQI's order | measured order | outcome |
|---|---|---|---|---|
| G01 | `score` | 1 > 2 > 3 | 1 > 2 > 3 | right |
| G02 | `sqi` (scores tied 9/9/9) | 2 > 1 > 3 | 2 > 1 > 3 | right -- beat certification 6.6x |
| G03 | `score` | **2 > 1 > 3** | **2 > 1 > 3** | **wrong by 185x** |

**The quality index put all nine plans in the measured accuracy order, 3 for 3.** On
G03 it preferred the 185x-better plan (sqi 0.738 vs 0.718, accuracy component 1.000 vs
0.963) and `score` overrode it, because `ranking.rank_key` reads `score` before
quality. The 9 is not a judgement about accuracy: its recorded cap reason is *"the
generator check could not run ... uncertified, **not suspect**"* -- plan 2 produces no
paths, so the Dynkin ladder has nothing to measure. The distinction between
"uncertified because unmeasurable" and "uncertified because suspect" is already in the
data and the ranker does not read it.

One honest limit: the ranker warns that at 400k paths **neither** G03 plan's accuracy
is resolved -- Monte-Carlo standard error 0.00231 against estimates of 5.54e-04 and
6.82e-06. So SQI's preference, though it matched the measurement, rests on a comparison
the kernel itself flags as unmeasured.

### The four changes this licenses

1. **`agents/formulator.md`**: stop writing "use the supplied `dt` (no hardcoded
   step)" as an unqualified instruction. Say what it is for -- the supplied `dt` is the
   **outer** grid and must never be hardcoded, *and* the internal step is the plan's own
   choice. Measured effect: the whole 0.546x -> 1.200x move.
2. **`agents/plan-creator-sde.md` Step 2** (line 86, `dt`: start with 0.01 ... 0.001 for
   stiff problems): that guidance is dead on these entries, because the evaluator grades
   at the spec's `dt` and the plan cannot choose it. Replace it with the internal-step
   rule: substep by a **fixed count per graded step**, chosen by refining until the
   graded moments stop moving, and declare the count.
3. **`verifylib/ranking.rank_key`**: do not let a cap whose own reason is *not suspect*
   outrank a **resolved** accuracy gap. Leave the precedence of `score` intact where the
   cap reflects something suspect, which is what the docstring's argument actually
   defends.
4. **Make that gap resolvable before ranking.** Both G03 plans solve in under a second;
   re-estimating accuracy at a higher path count when the pool's estimates sit under its
   own Monte-Carlo standard error is nearly free, and without it change 3 has nothing
   solid to stand on.

Changes 1 and 2 are documentation and are measured end to end. Changes 3 and 4 are code
and are **not** measured here -- what is measured is that the ranker's own index would
have ordered every pool correctly if it had been allowed to decide.

---

## The four changes, implemented and measured (2026-12-07)

All four are in the tree, uncommitted. The last paragraph above said changes 3 and 4
were unmeasured; they are measured now, and the measurement changed the design twice.

### 1. `agents/formulator.md` — the step contract, in two halves

New subsection in the SDE branch, before "**Write** `problem_spec.json`". It states that
the supplied `dt` fixes the **outer** grid only, gives the two-half clause to write into
`implementation_notes` verbatim, gives the Brownian-bridge identity, and says **never
ship the first half alone** with the 0.546x → 1.200x measurement attached. It closes with
the authoring corollary: a step-size trap is unenforceable on a moments-route entry, so
put it on the pathwise route.

### 2. `agents/plan-creator-sde.md` Step 2 — the internal step

The `dt` bullet now says *do not propose one* and why (the evaluator grades at the spec's
`dt`; a step proposed here is discarded). The replacement subsection requires a **fixed
substep count `M`**, carries the measured table for why — pinned `h` gives identical
graded-step accuracy and a **dead** order ladder (flat to four digits, 3.368e-03, across
dt = 0.04/0.02/0.01), fixed `M` keeps it alive at ≈ order 1 — and sets the selection rule
as *refine until the graded moments stop moving*, with G01 as the counter-example to
`λh ≤ 0.1` (it already satisfied it and needed `λh = 0.01`).

### 3. `verifylib/ranking.ranked_score` — an unrunnable cap is not a finding

`rank_key` now ranks on `ranked_score(entry, tol, pool)` rather than the recorded score.
A cap is softened to the next cap up only when **both** hold:

- every cap binding the score is one whose recorded reason ends `uncertified, not
  suspect` — the marker `kernel/score.py` already wrote for a check that *could not run*,
  which was in the data and which nothing read; and
- `accuracy_is_resolved(summary, tol, pool)`.

The recorded `score` and `certified` never move: this changes the order plans are offered
in, nothing about what was certified. `cli.py rank` prints a line naming every softened
plan, because a rule that moves a winner and leaves no trace is the defect `decided_by`
exists to prevent.

**The guard went through two revisions, both forced by measurement.**

- First attempt: the F13 condition alone (`mc_se_rel ≤ 2 × estimated_rel_error`). Run
  against the three real pools it softened G03's *worst* plan and not its best, because a
  plan with essentially no bias can never clear its own single-run bar.
- Second: refuse to soften whenever `accuracy_on_bounds` fires pool-wide. Two upper
  bounds do not establish which error is smaller however far apart they are, and that
  function exists precisely because such a pool cannot be ranked on point estimates.
- Third, and what ships: test the condition against **the statistic actually being
  ranked**. Where a seed study ran, `seed_resolved` is the resolution — `accuracy`'s own
  docstring already argues that over k seeds the sampling term is divided by √k and the
  bias is not, so "inside its own bar" becomes the measurement *this plan is at its
  floor*. 16 seeds are the evidence one run lacks.

### 4. `kernel/sde/driver._accuracy_refine` — resolve the gap before ranking

Fires on the same condition as the seed study (the graded error inside its own bar) and
answers the other question: the seed study resolves *is this plan at its floor*, a larger
sample resolves *is this plan more accurate than that one*, which is the one the ranker
asks. The factor is `(bar / e_fine)²` rounded up to a power of two, capped at 256 and
capped again by the measured memory headroom (`mem_mb_limit / peak_mem_mb`, halved,
because the projection scales the whole peak and so under-states the factor). Reporting
only: no gate, no rubric row and never `certified` reads it, and the graded run stays what
was graded. On by default (`AUTONUMERICS_ACCURACY_REFINE=0` to disable) — unlike the seed
study, which stays opt-in, because this is the statistic the kernel already reports at a
sample size where it means something.

### 4b. The gap the measurement actually found: `rank` was reading the wrong artifact

Running the kernel's own seed study on the G03 pool resolves it outright:

| plan | seed median (k=16) | its own s.e. | σ | graded single run |
|---|---|---|---|---|
| 1-stochastic-trapezoidal | 2.601e-03 | 4.54e-04 | 5.7 | 5.54e-04 ± 2.31e-03 |
| 2-stationary-law-inverse-cdf | **9.63e-06** | 2.82e-06 | 3.4 | 6.82e-06 ± 2.31e-03 |
| 3-local-linearization | 2.00e-02 (already resolved) | — | — | 2.00e-02 |

A **270× resolved accuracy gap** — and re-ranking changed nothing, because `cli.py rank`
reads the `<metrics>` block in `SOLUTION.md`, which the *agent* transcribes, while the
seed study and the refinement run in the kernel and are written to `evaluation.json`.
This is the `unbroken_disagreement` defect again: a quantity computed in one artifact and
read by a consumer from a different artifact that does not carry it is not a signal,
however carefully it was computed. `_rank` now overlays the six accuracy-resolution fields
from the kernel's own summary where it has them, and only those.

With that closed, end to end on the real pool:

```
best: 2-stationary-law-inverse-cdf   decided_by: sqi
note: 2-stationary-law-inverse-cdf is ranked at 10, not the 9 it scored: the only cap
      binding it is one the kernel recorded as 'uncertified, not suspect' ...
```

**The 185× regret is gone** — the pool ships the plan carrying 1/270 of the error. The
three wc3 pools after the change: G01 winner unchanged (`decided_by: score`, and its two
capped plans are capped by *findings*, correctly untouched); G02 winner unchanged, two
plans softened 9 → 10 and the index already decided it; G03 flipped, and only once the
kernel measured the gap.

**The honest limit.** On the pool *as the pipeline shipped it* — no seed study, since
`AUTONUMERICS_ACCURACY_SEEDS` was 0 — G03 still picks plan 1 on `score`, and that is
correct behaviour: nothing in that run located either error, so there is no measured gap
for the index to overrule a cap with. The ranker change is only as good as the
measurement it reads, which is why change 4 is not optional.

### Also changed

- `verifylib/kernel/metrics.py` `BLOCK_KEYS`, `benchmark/run.py` `RECORDED_METRICS` and
  the `<metrics>` block in `references/project_manual.md`: the three
  `accuracy_refined_*` fields, which are ranking inputs rather than reporting fields.
- `cli.py rank`'s F13 warning now falls silent once `accuracy_is_resolved` — a warning
  that keeps firing after the measurement it asks for has been made teaches the reader
  to ignore it.
- Tests: `verifylib/tests/test_ranking.py` gains nine cases pinning both halves of the
  rule (an unrunnable cap yields to a resolved gap; a cap that is a *finding* still
  outranks the index; an unresolved gap, a bounds-only pool, and an entry with no caps
  recorded all leave the score where it was; the next cap up binds, not 10);
  `verifylib/tests/test_accuracy_refine.py` is new, eight cases.
- `benchmark/rank_study.py` builds its own key (`key_of`) from entries that carry no
  caps, so the regret study is unaffected by construction.


## The i.i.d. floors were not floors: C1 and C2 reopen (2026-12-07)

The headroom section above excluded C1, C2 and D03 on measured headroom, and the four
findings under it concluded that **no headroom against Opus exists anywhere in the pool**
(0.77x-1.02x on all five entries). That conclusion was drawn against an **i.i.d.** floor:
`floors.py` / `floors2.py` draw the exact law independently per path, so what is left is
1/sqrt(N) sampling noise. That is the floor for an i.i.d. sampler and *not* a floor for
any solver.

G03's own plan 2 is the counterexample -- it beat G03's measured floor by 220x with a
stratified inverse-CDF draw -- and `verify.moment_frac_tol` scores only **mean and
variance**, both of which on C1 and C2 depend on a single Gaussian:

| entry | graded law | the one coordinate |
|---|---|---|
| C2 | `S_T = S0 exp(mu T + sigma B^H_T)` | `B^H_T ~ N(0, T^(2H))` |
| C1 | `X_T` Gaussian, mean/variance in closed form from `sdde_additive_moments` | `X_T` itself |

Stratifying that coordinate turns Monte-Carlo averaging into quadrature.
`floors_vr.py` does it, at the **same 16 seeds and the same metric**:

| entry | i.i.d. floor | stratified floor | drop | seed spread (i.i.d. -> strat.) |
|---|---|---|---|---|
| C1 | 0.2621 | **3.693e-04** | **710x** | 3.39x -> 16.7x |
| C2 | 0.1511 | **2.139e-03** | **71x** | 7.60x -> 6.99x |

C2 keeps the exact fBm **path** law, not just the terminal one, because the entry also
gates the `avg` time average at 0.4% and a terminal-only sampler cannot produce it. The
construction is Gaussian conditioning on the stratified terminal value --
`m = C[:-1,-1] z_T / C[-1,-1]`, `K = C[:-1,:-1] - outer(C[:-1,-1], C[:-1,-1]) / C[-1,-1]`
-- which is the same joint distribution with its last coordinate stratified.
`scipy` is blocked in the benchmark sandbox and an Acklam-style rational inverse-normal
tops out near 1e-9 relative, which is the quantity being measured, so the inverse CDF is
`statistics.NormalDist.inv_cdf` (stdlib, double precision).

**It passes the whole gate, not just the moments** (`c2_gate_check.py`, run through the
real `verify.verify_sde`): mean 4.277e-07 against 0.5%, variance 2.460e-05 against 1.5%,
and `avg` **8.468e-05 against the 0.4% functional tolerance** -- 47x inside it, and 6x
better on `avg` than the i.i.d. Cholesky sampler's 0.05%.

### Headroom, both floors side by side

`headroom_vr.py` / `headroom_vr.txt`, paired seed by seed against the archived baseline:

| entry | model | floor | headroom | seeds | p | best3 / floor |
|---|---|---|---|---|---|---|
| C1 | opus | i.i.d. | 1.00x | 7/16 | 0.804 | 0.544x |
| C1 | opus | **strat.** | **783x** | **16/16** | **0.000** | **426x** |
| C1 | sonnet | i.i.d. | 1.00x | 7/16 | 0.804 | 5.1e-13x |
| C1 | sonnet | **strat.** | **783x** | **16/16** | **0.000** | 4.0e-10x |
| C2 | opus | i.i.d. | 1.02x | 8/16 | 1.000 | 0.512x |
| C2 | opus | **strat.** | **96.4x** | **16/16** | **0.000** | **48.2x** |
| C2 | sonnet | i.i.d. | 0.678x | 9/16 | 0.804 | 0.466x |
| C2 | sonnet | **strat.** | **63.8x** | **16/16** | **0.000** | **43.9x** |

### Three findings

1. **"No headroom left vs Opus" was an artifact of the sampler, not a property of the
   entries.** C2 goes 1.02x -> **96.4x against Opus's median of three, 16 of 16 paired
   seeds, p<0.001**. The exclusion of C1 and C2 does not survive a floor measured with
   the sampling technique the pipeline has already demonstrated it can invent unprompted.
2. **C2 is the first entry in the programme where best-of-3 is reachable.**
   `best3/floor = 48.2x` against Opus and 43.9x against Sonnet. Every prior section --
   `../selection-ceiling/`, wc3's finding 4 (9 of 10 cells), wc4's D01 (16.3x resolved
   loss) -- concluded that the baseline's draw-to-draw lottery, not its median, is the
   real competitor and that it reaches further than the pipeline's pool. On C2 it does
   not: a stratified sampler clears Opus's best of three by 48x.
3. **C1 reopens on the median and stays shut on best-of-3.** Its headroom is the larger
   of the two (783x) but Sonnet rep3 independently found the closed form and scored
   8.5e-14, so `best3/floor` is 4.0e-10x. A baseline draw at machine precision cannot be
   beaten, which was always the *second* of C1's two exclusion arguments; only the first
   (the gate sitting below the floor) was the one that fell.

**What this licenses, and the three caveats.** C2 is a licensed pipeline run, and the
first one in the programme that can clear a one-shot's best of three. But: (a) headroom is
an **upper bound on any win**, and it is only realised if the pipeline actually generates
a variance-reduced plan -- G03's plan 2 shows it can, unprompted, but the plan pool is a
lottery and G03's own ranker put that plan third; (b) C1/C2 sit on the **`c0-manual`
baseline arm** while wc3 and wc4's baselines are naked `c0`, so a C2 column is its own
column and cannot be pooled with the six entries above; (c) both entries' graded moments
are available in **closed form**, so the true floor is machine precision and the
"stratified floor" measured here is itself only a waypoint -- the same property that makes
G03's win a selection result on a dead entry rather than an accuracy result on a live one.

## C2 pipeline run: the first resolved win over a one-shot's best of three (2026-12-07)

`AUTONUMERICS_ACCURACY_SEEDS=16 python3 benchmark/run.py --suite win-candidates-2 --only C2
--fresh --seed-study 16 --results-json benchmark/results/pipeline_wc2_c2.json`

36.5 min, **$9.79** ($6.68 Sonnet solver + $3.11 Opus formulator/plan-creator), verdict
**UNDERCLAIM** (pipeline self-scored 9; verification puts it at mean 0.0%, var 0.0%,
`avg` 1.1e-07). Durable copies in `c2-pipeline/`: results JSON and REPORT, `STATE.md`,
`problem_spec.json`, all three solvers, the rank output and the paired analysis.

### All three plans are variance-reduced, and nothing told them to be

| plan | construction | 16-seed median |
|---|---|---|
| `1-exact-fbm-stratified` | exact fBm on the `dt` grid, with `B^H(T)` **and** the time-average direction stratified | 2.395e-03 |
| `2-conditional-mc-terminal` | stratify `B^H(T)` only, `S(T)` exact; `avg` from the **closed-form conditional expectation given `B^H(T)`** | **2.139e-03** (shipped) |
| `3-young-milstein` | Young–Milstein on exactly sampled fBm, fixed substeps per graded step, plain sampling (discretised cross-check) | 1.273e-01 |

**The problem statement does not leak the construction.** `workspace/.../problem.md` has
zero occurrences of "Cholesky", "exact law" or "stratif": it states the fBm covariance
(which is the definition of the process), notes `H > 1/2` and the Young integral, and asks
for the moments "by Monte Carlo over the law of `B^H`". The `challenge` field in
`problems.py` that *does* name the exact-law Cholesky sampler is calibration text and is
not rendered into `problem.md`.

**Plan 2 reaches the stratified floor.** Its 16-seed per-seed values match
`floors_vr.py`'s independently written sampler at **ratio 1.000 on all 16 seeds**, medians
agreeing to 9 significant figures (0.002139465565 vs 0.002139465567; the residual is the
inverse-CDF implementation). Two independent derivations of the same construction — and
plan 2's is the better one, because it integrates the path interior out analytically
(conditional law + composite Simpson) instead of sampling it, which is Rao-Blackwellisation
rather than the plain conditioning `floors_vr.py` does. It also reaches for
`statistics.NormalDist` for the same reason: `scipy` is blocked in the sandbox.

### Head-to-head, paired seed by seed

| side | ratio (other / pipeline) | seeds | p |
|---|---|---|---|
| Opus med3 | **96.4x** | 16/16 | **<0.001** |
| Opus **best3** | **48.2x** | 16/16 | **<0.001** |
| Sonnet med3 | **63.8x** | 16/16 | **<0.001** |
| Sonnet best3 | **43.9x** | 16/16 | **<0.001** |
| i.i.d. exact-law floor | 94.1x | 16/16 | <0.001 |
| stratified floor | 1.00x | 5/16 | 0.210 |

**Ranker regret 1.4x, 6/16, p=0.454 — unresolved, i.e. no measurable regret.** The pool
oracle (1.865e-03) is the per-seed minimum across plans, which no ranker can attain by
picking one plan; the pipeline shipped the pool's best plan by median.

### The programme's first best-of-3 win

`../selection-ceiling/`, wc3's finding 4 (9 of 10 cells) and wc4's D01 (a 16.3x resolved
loss to Opus's best draw) all concluded the same thing: the baseline's draw-to-draw lottery
reaches further than the pipeline's plan pool, and best-of-3 is out of reach. **On C2 it is
not** — 48.2x over Opus's best of three, 16 of 16 paired seeds. The mechanism is the one
the floor re-measurement predicted: on C2 the baseline median already sits at the i.i.d.
optimum (headroom 1.02x), so no scheme improvement exists to be found, and the only move
left is variance reduction. The one-shot lottery does not reach it; the pipeline's
three-plan pool put it in two plans out of three.

### Today's ranker and kernel changes, observed live

Both fired, and the run is the first live exercise of either:

- **`accuracy_refine` (change 4) ran on all three plans**, at 5x/19x/9x the graded paths
  (3.5M/13.3M/6.3M). Plans 1 and 2 hit the memory cap, correctly: their `wanted_factor` is
  5.6e+05 and 8.8e+04, because the estimate sits so far below the single-run MC standard
  error that resolving it by path count alone is unreachable. The 16-seed study is what
  resolves them: plan 1 at 3.411e-05 ± 1.630e-05, plan 2 at 2.431e-05 ± 1.527e-05, plan 3
  at 1.879e-03 ± 4.309e-04.
- **Every plan is capped by `uncertified, not suspect`** — the generator check could not
  run on any of them, which is the exact case change 3 covers — and all three were softened
  9 -> 10, with `rank` printing the note for each. `best: 2-conditional-mc-terminal
  decided_by: sqi`.
- **Change 3 was not decisive here.** All three plans scored 9, so `score` tied with or
  without the softening and the index decided either way. The rule is confirmed to fire on
  live artifacts and to leave `score`/`certified` untouched; C2 is not evidence that it
  changes an outcome. G03 remains the only pool where it does.

### Four caveats on the win

1. **It is its own column.** C2's baseline is the `c0-manual` condition (`condition:
   c0-manual` on every record in `candidate_seed_study.json`), while wc3 and wc4's
   baselines are naked `c0`. The 96.4x cannot be pooled with the six G/D entries.
2. **Headroom was an upper bound and the pipeline nearly saturated it** (96.4x measured
   against 96.4x available) — but that is because the floor was defined by a stratified
   sampler. C2's graded moments are available in **closed form** (`fgbm_moments`), so the
   true floor is machine precision: plan 2 sits at 2.4e-05 relative, and a solver that
   wrote the closed-form moments down would be 1e+09 better. Nobody did, on either side.
3. **$9.79 for one entry**, against roughly $0.07 per naked draw — 47x the cost of the
   three Opus draws it beats. The cost conclusion of every prior column is unchanged.
4. **UNDERCLAIM, not VERIFIED_PASS.** The pipeline's own score is 9 on a solve that is
   exact to 7 digits, because the generator check cannot run on a non-semimartingale and
   the kernel will not certify without it. That is conservative in the right direction,
   but it means the pipeline cannot tell you it won.

## C2 replication (rep 2): the win holds, but "all three plans" does not (2026-12-07)

`AUTONUMERICS_ACCURACY_SEEDS=16 python3 benchmark/run.py --suite win-candidates-2 --only C2
--fresh --seed-study 16 --results-json benchmark/results/pipeline/wc2_c2_rep2.json`

33.5 min, **$6.15** ($3.35 Opus + $2.79 Sonnet), verdict **UNDERCLAIM** again (mean
5.851e-07, variance 3.149e-05, `avg` 1.730e-07 against a 0.004 gate). Durable copies in
`c2-pipeline/rep2/`. The report landed at `pipeline/wc2_c2_rep2.REPORT.md` rather than on
top of the shared `benchmark/results/REPORT.md` -- the stem fix in `benchmark/run.py`,
confirmed on a live run.

### The margin replicates, and widens

| | rep 1 | rep 2 |
|---|---|---|
| shipped plan | `2-conditional-mc-terminal` | `1-exact-stratified-rb` |
| 16-seed median `frac_tol` | 2.139e-03 | **1.425e-03** |
| vs Opus med3 | 96.4x, 16/16 | **126x, 16/16**, p<0.001 |
| vs Opus **best3** | 48.2x, 16/16 | **63.2x, 16/16**, p<0.001 |
| vs Sonnet med3 / best3 | 63.8x / 43.9x | 83.6x / 57.5x, 16/16 |
| vs the stratified floor | 1.000x (matched) | **1.31x, 8/16, p=1.000** |
| ranker regret | 1.4x, p=0.454 | **1x, 0/16** (shipped *is* the pool best) |
| cost | $9.79 | $6.15 |

The best-of-3 win is therefore **replicated, not a single draw**: two independent runs, each
resolved 16/16 at p<0.001, with rep 2 the stronger of the two. It is also the second entry
in the programme to beat the independently written floor sampler rather than merely match
it, and the first to do so while ranking its own pool perfectly.

### What does not replicate: the pool breadth

Rep 1's most striking observation was that **all three** plans independently invented
variance reduction. Rep 2 says that was the draw, not the entry:

| plan | construction | 16-seed median |
|---|---|---|
| `1-exact-stratified-rb` | exact terminal sampling with stratification + Rao-Blackwellization | **1.425e-03** (shipped) |
| `2-young-taylor2-antithetic` | exact fBm grid, 4 substeps/dt, 2nd-order Young Taylor, antithetic | 0.1538 |
| `3-young-euler-control` | plain Young-Euler control, 8 substeps/dt | 0.1879 |

One of three, not three of three. Plans 2 and 3 sit at 0.15-0.19 -- i.e. **at baseline
level**, 100x behind the winner and squarely in the range Opus's and Sonnet's draws occupy.
Antithetics alone (plan 2) buys nothing here, which is the same lesson as the i.i.d. floor:
on this entry only stratifying the single Gaussian that determines the graded moments
converts averaging into quadrature.

So the mechanism behind the win is narrower than rep 1 suggested. The pipeline's advantage
on C2 is **not** that its plan-creator reliably proposes variance reduction; it is that it
proposes three plans and can tell which one is better without ground truth. On rep 2 the
pool lottery paid once out of three and the ranker then kept it (regret exactly 1x, the
only pool in the programme to score that). Had the ranker picked plan 2 or 3 instead, the
entry would have read as a 100x *loss*. The selection step is load-bearing, and the margin
of safety is one plan wide.

### An evidence loss, in the same family as the other two

Rep 2's three solver sources are **gone**. `--fresh` calls
`clear_pipeline_outputs` (`benchmark/run.py:593`), which `shutil.rmtree`s
`workspace/<slug>/plans`, and both reps share one workspace path -- so launching rep 3
destroyed rep 2's solvers before they were copied anywhere durable. The numbers survive in
the results JSON (per-plan 16-seed studies, scores, verdict, leakage, cost) and the plan
names and one-sentence summaries are enough to support the table above, but the code is
unrecoverable: the conductor's transcript holds no sidechains, the solver agents having run
as their own sessions.

This is the third instance of one shape: a run deleting the prior run's evidence
(`oneshot_results.json` 2026-09-27, `benchmark/results/REPORT.md` this morning, this). The
first two were fixed in the harness. This one was mine, in the loop I wrote by hand. **Copy
the durable artifacts between reps, never after the last one.**
