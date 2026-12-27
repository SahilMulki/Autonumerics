# win-candidates-7 — the two-latent conditional (M1)

One entry, `M1 sde_variance_damped_call`, built 2026-12-26 to answer the question
batch 6 left open: **all five of the programme's estimator wins condition on a
one-dimensional scalar. Does the lever survive when the conditional is genuinely
two-dimensional?**

Status: **both columns complete.** Total API spend **$9.0084** ($1.4983 baseline +
$7.5101 pipeline). Every measurement below other than the two screens is $0 — the
solvers are on disk and were re-graded locally.

**Headline: a resolved win at 10.102x against Opus's median of three and 10.101x
against its best of three, both 16/16 at p = 0.00003 — but 0.545x (6/16, p = 0.45)
against the manual arm's best of three.** M1 is the sixth resolved win in the
programme and the first whose margin does not survive the strongest baseline
reduction. The two-latent lever is real; the one-shot reaches it often enough that an
oracle over three manual draws matches the pipeline.

## The entry

| | |
|---|---|
| id / slug | `M1` / `sde_variance_damped_call` |
| suite | `win-candidates-7` |
| contract | `num_paths=400000`, `dt=0.01`, `T=1.0`, `seed=42` |
| functional | `hinge = E[ exp(-A/a0) (X(1)-K)^+ ]`, `K=1.45`, `a0=0.05` |
| frozen truth | `8.930359185239e-03` |
| gate | `functional_tol = 0.08` |
| moments | L1's `volmix_moments` **verbatim** — same parameters, same 2% / 6% gates |

`A` is the integrated variance over the first half of the path and `B` over the second,
with `V = A + B` and `A ⟂ B`. M1 is L1 with exactly one thing changed:

```
L1 :            (X(1) − K)⁺   →  conditional on the latents is            BS(A+B)
M1 :  e^(−A/a0) (X(1) − K)⁺   →  conditional on the latents is  e^(−A/a0) BS(A+B)
```

The damping is what makes the conditional two-dimensional: the value depends on `A`
and `B` **separately**, not only through their sum, so reducing the variance of one
leaves the other's untouched.

## The reference ladder, seed-resolved

Seven solvers I wrote, re-graded at the 16 seeds of `verify.seed_study_seeds()`
(`ref_seed_study.py`), as a fraction of the entry's own 8% gate:

| rung | median | p10 | p90 | worst | what it does |
|---|---|---|---|---|---|
| `euler-naive` | 8.708e-02 | 2.38e-02 | 2.14e-01 | **0.287x** | Euler + direct average |
| `r0-naive` | 3.928e-02 | 1.58e-02 | 1.27e-01 | 0.156x | exact sampler + direct average |
| `r1-conditional` | 5.648e-03 | 2.24e-03 | 9.55e-03 | 0.013x | condition on the latents, Black–Scholes |
| `r3-strat-a-1d` | 3.998e-03 | 9.63e-04 | 7.55e-03 | 0.017x | **+ stratify `A`** — the 1-D form |
| `r4-strat-ab-2d` | 1.207e-04 | 1.48e-05 | 2.17e-04 | 0.000x | **+ stratify `A` and `B`** — the 2-D form |
| `r5-cv-2d` | 1.214e-05 | 1.47e-06 | 3.12e-05 | 0.000x | + degree-6 control variate in `(A,B)` |
| `hazard-quadrature` | 3.909e-07 | — | — | — | deterministic 2-D quadrature — **FAILS** |

Two things to read off this table.

**The gate holds under seed resolution.** The worst legal solver at its worst of 16
seeds reaches 0.287x of gate — a 3.5x margin, against the 0.254x measured at the
probe's own 24 seeds in `BUILD.md` §6. There is no verdict cliff.

**`hazard-quadrature` is the only seed-invariant row**, p10 = p90 = median exactly.
It is correct to 3.1e-08 and the two-count anti-hardcoding gate fails it as a
`constant`, which is the deliberate negative control.

### The paired gaps — the entry's whole measurement

Geometric mean of the 16 per-seed ratios, with a two-sided sign test:

| | gain | wins | p |
|---|---|---|---|
| `r1` over `r0` — condition on the latents | 9.09x | 16/16 | 0.00003 |
| **`r3` over `r1` — the lever in ONE dimension** | **1.55x** | **11/16** | **0.21011** |
| `r4` over `r1` — the lever in two | 64.62x | 16/16 | 0.00003 |
| **`r4` over `r3` — the 1-D → 2-D step** | **41.77x** | **16/16** | **0.00003** |
| `r5` over `r3` — 2-D control variate | 405.99x | 16/16 | 0.00003 |

**The one-dimensional form of the lever is worth 1.55x and is not statistically
resolvable at 16 seeds (p = 0.21). The two-dimensional form is 41.77x beyond it at
p = 0.00003.** That is the designed measurement, and it is now paired rather than a
ratio of medians.

This is also why the study exists at all: at the contract seed `r3` grades **worse**
than `r1` (0.00245x of gate against 0.00153x). A 1.55x effect sits below the seed
spread, so a single draw can invert it.

## The Opus one-shot column

```
uv run python benchmark/oneshot.py --suite win-candidates-7 --condition c0 \
    --manuals both --reps 3 --model opus \
    --results-json docs/win-candidates-7/oneshot_wc7.json
```

**6/6 PASS, score 10, one turn each, $1.4983, 4.0 minutes.** All six solvers distinct
by sha256. Seed-resolved on the hinge at the same 16 seeds (`fnl_seed_study.py`):

| unit | graded | median | p90/p10 | graded/median | dim | technique |
|---|---|---|---|---|---|---|
| `naked` rep1 | 1.532e-03 | 5.648e-03 | 4.3x | 0.27 | 1-D | conditional MC, inverse-CDF latents |
| `naked` rep2 | 1.533e-03 | 5.648e-03 | 4.3x | 0.27 | 1-D | conditional MC (Rao–Blackwellisation) |
| `naked` rep3 | 1.532e-03 | 5.648e-03 | 4.3x | 0.27 | 1-D | conditional MC, inverse-CDF latents |
| `manual` rep1 | 1.228e-03 | 1.728e-03 | 15.9x | 0.71 | 1-D | + Latin hypercube on the latents |
| **`manual` rep2** | 2.424e-04 | **4.126e-04** | 8.1x | 0.59 | **2-D** | **+ 12×12 Gauss–Legendre integrating `B` out** |
| `manual` rep3 | 5.417e-03 | 4.339e-03 | 4.7x | 1.25 | 1-D | conditional MC only |

All six pass 16/16 seeds. None is seed-invariant, so the quadrature hazard did not
fire on this side.

### Three findings

**1. The naked arm reproduces my `r1-conditional` reference to 1.9e-16 at every one of
the 16 seeds.** `naked` rep1 and rep3 are different files with different hashes, 80
lines each, and they agree with each other and with the reference I wrote to floating-
point identity — including the two-count gate's `delta`, 1.6068374650516498e-06, to all
16 digits. Three independently written programs converge on the same computation. This
is the second batch running in which Opus has reproduced an authored reference exactly
(L1: 3.2e-16).

**2. One of six draws took the two-dimensional lever** — `manual` rep2 stratifies the
latents by Latin hypercube **and integrates the second-half variance out with a 12×12
Gauss–Legendre tensor**, leaving Monte Carlo only over `A`. That removes the `B`
variance analytically, by a cleaner route than my `r4`, which stratifies both. It lands
13.69x better than `r1` — and still **3.4x short of `r4`**, because it spends a modest
node and path budget on the reduction.

**3. The manual arm is the stronger baseline, which reverses batch 6.** Its median is
3.6x better than `r1` where the naked arm sits exactly on it. But the manual cannot be
the cause: `grep -ic` over `references/sde_manual.md` returns **0** for `stratif`,
`latin`, `hypercube`, `quadrature`, `importance`, `tilt`, `sobol` and `rao-black`,
against 7 for `conditional` and 4 for `control variate`. The levers that separated the
arms are not in the document. With three reps a side this is a draw lottery, not a
measured effect of the manual.

## Headroom left for a pipeline column

`headroom.py`, same paired reduction the cross-batch table uses:

| baseline | median | to `r4` (2-D) | to `r5` (2-D CV) |
|---|---|---|---|
| `naked` med-of-3 = best-of-3 | 5.648e-03 | 64.62x 16/16 p=0.00003 | 628.12x 16/16 p=0.00003 |
| `manual` med-of-3 | 1.641e-03 | 18.02x 16/16 p=0.00003 | 175.16x 16/16 p=0.00003 |
| **`manual` best-of-3** | **3.521e-04** | **3.49x 13/16 p=0.02127** | **33.92x 15/16 p=0.00052** |

Against the hardest reduction — the manual arm's best of three, an oracle no one-shot
can run — **only 3.49x remains to the 2-D stratified reference and 33.92x to the
control-variate one.** For comparison L1 left 79.88x against its median and 19.55x
against its best-of-3.

One number in that table needs reading with care. `naked` best-of-3 against
`r1-conditional` reports **1.00x at p=0.00003**: the sign test is detecting that the
minimum of three near-identical draws is consistently a hair below the reference, at
every seed. The p-value is real and the effect is nil. Effect size and significance
are different questions, and this row is the cleanest example of it in the corpus.

## The pipeline column

```
AUTONUMERICS_ACCURACY_SEEDS=16 uv run python benchmark/run.py --only M1 \
    --fresh --seed-study 16 --timeout 3600 \
    --results-json docs/win-candidates-7/pipeline_wc7.json
```

`mixed:opus+sonnet`, the same agent defaults as the batch 5 and 6 columns.

| | |
|---|---|
| verdict | **VERIFIED_PASS**, verified score 10 |
| shipped plan | `1-exact-two-latent-conditional` |
| graded hinge | 4.0211e-05 — 5.026e-04 of gate |
| two-count gate | `moved: true`, delta 1.788e-06 against a 2.143e-03 band |
| **cost** | **$7.5101** (opus $5.4465 + sonnet $2.0636) |
| wall | 2236.9 s monotonic (37.3 min); 42.5 min for the selection |

**The pool, seed-resolved at the same 16 seeds** (`fnl_seed_study_pipeline.py`, which
grades every plan, not only the winner):

| plan | median | p90 | pass | rung |
|---|---|---|---|---|
| **`1-exact-two-latent-conditional`** (shipped) | **5.829e-04** | 1.546e-03 | 16/16 | `r4` (2-D) |
| `2-milstein` | 7.293e-02 | 1.716e-01 | 16/16 | `euler-naive` |
| `3-euler-maruyama` | 7.572e-02 | 1.711e-01 | 16/16 | `euler-naive` |

Ranker regret **1.000x**: the shipped plan *is* the pool best, so there is no test to
run. The pool shape repeats L1's — one exact plan carrying the lever against two
discretisation plans that land 125x behind it.

**What the winner does.** It integrates the second-half latents `theta_3, theta_4` out
with a 32-node Gauss–Legendre tensor, builds a **Chebyshev interpolant of
`G(a) = E_B[C(a+B)]`** on 48 nodes, and samples only `(theta_1, theta_2)`. Its own
`SOLUTION.md` states the strategy as "integrates out X and the second-half volatilities
in closed form/by quadrature, leaving Monte Carlo over `(theta_1, theta_2)` only" — so
the two-dimensional treatment is explicit, not inferred.

### The paired comparison

| baseline reduction | pipeline wins by | wins | p | |
|---|---|---|---|---|
| `naked` med-of-3 | **10.102x** | 16/16 | 0.00003 | **resolved win** |
| `naked` best-of-3 | **10.101x** | 16/16 | 0.00003 | **resolved win** |
| `manual` med-of-3 | **2.817x** | 14/16 | 0.00418 | **resolved win** |
| **`manual` best-of-3** | **0.545x** | 6/16 | 0.45450 | **unresolved — not a win** |

The cross-batch table reduces over the naked arm for comparability with the other 22
entries, so M1 enters it at 10.102x / 10.101x. That is the number to quote beside the
rest of the corpus, and this table is why it should not be quoted alone.

**The sharpest fact in this batch: Opus's best single one-shot draw beat the pipeline's
shipped plan.** `c0-manual/rep2` sits at a median of 4.126e-04 against the shipped
plan's 5.829e-04. Both took the two-dimensional lever; the one-shot's implementation
was the more efficient of the two, applying the Gauss–Legendre tensor directly per path
where the pipeline interposed a Chebyshev interpolant — an approximation layer the
direct route does not need. That single draw is the whole of the 0.545x.

**And the reference ladder held, for the first time in three batches.** The shipped
plan's median is **4.8x short of `r4`** and 48x short of `r5`. On U2 Opus beat my
reference by 13x and on L1 the pipeline beat it by 10.5x; here both sides stopped
below the authored ceiling. So the ladder is not *always* beatable — but note it took
a two-dimensional construction to make that true.

**Truth, independently confirmed by a fenced agent.** The formulator wrote its own
reference into `problem_spec.json` at `verification.functional_references.hinge.value`
= **0.008930359185239**, identical to the frozen literal in all 13 digits, by "a tensor
4-D Gauss-Legendre rule; 16/24/32/48 nodes agree to 2e-16", cross-checked against a
32M-path exact-in-law MC at z = +0.47. It could not have read it: the conductor runs
under a 14,325-entry deny list that blocks `Read(./benchmark/**)`, `Read(./docs/**)`,
`cat` and `grep` on both, and the value appears in neither side's prompt. This is a
fourth independent route agreeing with §4's three. It also means the pipeline *spent a
step* establishing a reference the one-shot never computed — which is a structural
advantage of having a formulator, not privileged information.

## The pre-registered predictions, scored

| # | prediction | outcome |
|---|---|---|
| 1 | the one-shot stops at `r1` | **split** — the naked arm lands on `r1` exactly (1.00x, 0/16); the manual arm's median is 3.6x past it |
| 2 | fewer than 1 unit in 6 reaches a 2-D treatment; falsified at 2 or more | **the bar was not met, the headline was** — exactly 1 of 6. See below. |
| 3 | the pipeline reaches a 2-D treatment and lands below 0.002%, for 20x–400x against the baseline median | **right in its mechanism, wrong in its number** — the shipped plan is explicitly 2-D, but lands at 0.00466% and 10.102x / 2.817x |
| 4 | both sides pass every gate | **held** — 6/6 one-shot PASS, pipeline VERIFIED_PASS, all three plans pass 16/16 |
| 5 | the likeliest death is the quadrature | **did not fire** — no unit and no plan is seed-invariant |
| 6 | a collapse to ~1x is a publishable negative | **did not collapse** (10.1x vs the naked arm) but did not reproduce L1's scale either; 0.545x against the strongest reduction |

**Prediction 2 was badly drafted and I am scoring it against myself.** Its headline
says "fewer than 1 unit in 6" and its falsification clause says "falsified if two or
more of six draws do". Those are different bars, and the result — exactly 1 of 6 —
falls in the gap between them. The honest reading: the sharp falsification bar was not
met, but the claim the prediction was making was. The right way to have written it was
with a single bar.

**Prediction 3 is the exact mirror image of L1's prediction 2.** There, the forecast
number (25x–90x) was right and the mechanism wrong — it predicted stratification and
got an exact-rational control variate. Here the mechanism is right and the number
wrong. Taken together the two say that pre-registration earns its keep by being
*scored*, not by being correct: neither prediction would have taught anything if it had
not been written down before the money was spent.

## What this settles, and what it does not

**Settled.** The 1-D → 2-D step is a real and large effect on this construction:
41.77x at 16/16 seeds, against a 1-D form that is statistically indistinguishable from
nothing (1.55x, 11/16, p = 0.21). The entry measures what it was built to measure.

**Settled.** The estimator class **does** extend past a one-dimensional conditional.
Prediction 6's negative did not land: the pipeline reached a genuine two-latent
treatment and beat Opus's median by 10.102x and its best of three by 10.101x. So the
five earlier estimator wins are not one trick confined to a scalar latent.

**Settled, and this is the cost of the result.** The margin is an order of magnitude
below L1's and does not survive the strongest baseline reduction. A one-shot took the
two-dimensional lever in 1 of 6 draws, and that one draw is better than the plan the
pipeline shipped. On this construction the pipeline's advantage is reliability, not
ceiling: its pool contained a two-dimensional plan and the ranker shipped it, where 5
of 6 one-shot draws never reached one — but it did not reach *further* than the draw
that did.

**Not settled.** Whether a construction exists that is two-dimensional *and* out of
one-shot reach. M1 answers the dimensionality question and raises a sharper one: the
baseline's reach, not the lever's size, is now what bounds a margin on this axis.

## Files

| path | what |
|---|---|
| `BUILD.md` | the build record: design, ladder, three truth routes, gate calibration, predictions |
| `probes/` | the design probes, all $0; the two discarded designs are recorded in `BUILD.md` |
| `solvers/mk.py`, `solvers/grade.py`, `grade.json` | the seven reference solvers and their contract-seed grades |
| `solvers/opus/.../rep*.py` | the six archived one-shot solvers (`workspace_oneshot/` is gitignored) |
| `oneshot_wc7.json` | the screen's own record |
| `ref_seed_study.py`, `ref_seed_study.json` | the ladder at the 16 shared seeds, with paired gaps |
| `fnl_seed_study.py`, `fnl_seed_study.json` | the six units at the same 16 seeds |
| `headroom.py`, `headroom.json` | the paired baseline reductions against the ladder, and the pipeline against all four |
| `pipeline_wc7.json`, `pipeline_wc7.REPORT.md` | the pipeline column's own record |
| `fnl_seed_study_pipeline.py`, `.json` | all three plans at the same 16 seeds |
| `archive_pipeline.py`, `solvers/pipeline/` | the three plans and the conductor's `STATE.md`, copied out of gitignored `workspace/` |
| `logs/` | the conductor's own log and settings |

## State

Nothing is committed. `benchmark/` carries exactly HEAD's 9 pre-existing ruff findings.
Both columns are complete at **$9.0084** total. Both seed studies fall back to the
tracked archive when the gitignored `workspace/` and `workspace_oneshot/` are cleared,
verified by hiding one and re-running to identical medians.
