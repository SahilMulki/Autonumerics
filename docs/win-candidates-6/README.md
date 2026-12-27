# win-candidates-6 — the continuous-latent entry

One entry, `L1 sde_vol_mixture_quarters`, authored 2026-12-25 to answer the question
batch 5 left open ([why-the-pipeline-wins.md](../why-the-pipeline-wins.md) §7.2).
The build record, including the two designs that died first and the structural
reason they died, is [BUILD.md](BUILD.md).

| artefact | what it is |
|---|---|
| `BUILD.md` | the build: the stratification cap, the shipped design, the ladder, three truth routes, the gate calibration, the `constant` hazard |
| `probes/` | the design probes, `$0`; `probes/discarded/` keeps the two dead designs |
| `solvers/` | five reference solvers (`r0`–`r3`, `euler-naive`) + `hazard-quadrature` |
| `oneshot_wc6_screen_opus.json` | the Opus one-shot column, 6 units, $1.3005 |
| `solvers/opus/` | those 6 solvers and their per-unit `verify.json`, archived out of the gitignored `workspace_oneshot/` |
| `pipeline_wc6.json` + `pipeline_wc6.REPORT.md` | the pipeline column, $13.6698 |
| `solvers/pipeline/` | the three plans' `solver.py`, `SOLUTION.md` and `evaluation.json`, plus the conductor's `STATE.md`, archived out of the gitignored `workspace/` |
| `fnl_seed_study.json` | the 6 units re-graded at `verify.seed_study_seeds()` on the hinge |
| `fnl_seed_study_pipeline.json` | all three pipeline plans at the same 16 seeds, winner marked |
| `ref_seed_study.json` | the 5 reference solvers re-graded at **the same 16 seeds**, so the headroom is paired |

---

## The Opus one-shot column (2026-12-25) — 6/6 PASS, $1.3005

```
uv run python benchmark/oneshot.py --suite win-candidates-6 --condition c0 \
    --manuals both --reps 3 --model opus \
    --results-json docs/win-candidates-6/oneshot_wc6_screen_opus.json
```

6 units (1 entry x 2 knowledge settings x 3 reps), **$1.3005**, 2.6 minutes, every
unit one turn, every unit `PASS` at `verified_score` 10.

| arm | rep | hinge rel. err | x gate (8%) | turns | cost |
|---|---|---|---|---|---|
| `c0-naked` | 1 | 1.186e-04 | 0.0015x | 1 | $0.358 |
| `c0-naked` | 2 | 5.770e-04 | 0.0072x | 1 | $0.160 |
| `c0-naked` | 3 | 5.770e-04 | 0.0072x | 1 | $0.150 |
| `c0-manual` | 1 | 5.770e-04 | 0.0072x | 1 | $0.307 |
| `c0-manual` | 2 | 8.032e-04 | 0.0100x | 1 | $0.162 |
| `c0-manual` | 3 | 8.032e-04 | 0.0100x | 1 | $0.163 |

**Nothing hit the `constant` hazard.** BUILD.md §7 showed a deterministic quadrature
correct to 7.9e-16 being failed by the two-count gate, and §8 pre-registered that as
the most likely way the batch dies. It did not happen: no unit is `seed_invariant`
(checked explicitly in `fnl_seed_study.py`), so all six are genuine Monte Carlo and
all six FAILs that would have needed inspecting did not arise. The hazard stays
recorded for the pipeline column, where three plans get three chances to find it.

**What every unit wrote.** 6 of 6 integrate the terminal Gaussian out in closed form
— conditional Monte Carlo on the integrated variance, i.e. rung `r1`, and the one
lever `references/sde_manual.md` names. 1 of 6 additionally stratifies the four
latents, reaching `r2`. **0 of 6 build the law of the integrated variance**, which
is where the 92.5x of BUILD.md §3 sits.

The one unit that stratified is in the **naked** arm, not the manual arm. That is
consistent with batch 5, where technique tracked entry difficulty rather than
knowledge setting, and with the manual's measured coverage: `grep -ic` over
`references/sde_manual.md` returns `conditional` 7 but `stratif` 0.

---

## Seed-resolved, both sides, same 16 seeds

The harness's own `--seed-study` was not used to resolve this column: it grades
`moment_frac_tol`, and on this entry the moment axis is the deliberate control that
every correct solver clears by more than an order of magnitude (BUILD.md §6). Both
sides were therefore re-graded on the hinge at `verify.seed_study_seeds()`
(1000–1015) — `fnl_seed_study.py` for the Opus units, `ref_seed_study.py` for the
reference ladder. Both are **$0**; the solvers were already on disk.

**The single graded seed misstates a unit by up to 1.89x.** Per-unit p90/p10 spread
is 12.0x–13.8x and `graded/median` runs 0.73x to 1.89x. No verdict reversed this
time — every unit passes 16/16 — but no magnitude in the table above should be read
on its own. (Batch 5's single graded seed misread a unit by 29.8x and reversed the
ordering of two; batch 4 reversed three of four single-seed verdicts.)

Reference ladder, re-measured at those same 16 seeds:

| rung | median rel. err | p10 | p90 | worst | x gate |
|---|---|---|---|---|---|
| `r0-naive` direct average | 9.310e-03 | 4.20e-04 | 2.06e-02 | 2.63e-02 | 0.1164x |
| `r1-conditional` | 6.316e-04 | 1.85e-04 | 1.76e-03 | 2.48e-03 | 0.0079x |
| `r2-lhs` | 1.622e-04 | 3.07e-05 | 3.68e-04 | 5.23e-04 | 0.0020x |
| `r3-strat-v` | 5.716e-06 | 5.07e-06 | 6.27e-06 | 6.34e-06 | 0.0001x |
| `euler-naive` | 1.840e-02 | 4.75e-03 | 3.71e-02 | 4.11e-02 | 0.2300x |

`r3`'s p10 and p90 sit within 24% of its median because its error is the bias of the
grid I chose, not sampling — so its rung is a **lower bound** on the lever, and the
headroom below is a lower bound too.

### Where Opus lands, paired

Geometric mean of the 16 per-seed ratios, with a two-sided sign test; >1 favours
Opus. `med3` is the per-seed median over the arm's three reps, `best3` the per-seed
minimum (an oracle no one-shot can run, reported because the pipeline's selection
step has to beat it).

| comparison | `c0-naked` | `c0-manual` |
|---|---|---|
| Opus med3, as a fraction of gate | 0.00565x | 0.00530x |
| vs `r0-naive` | **13.917x, 15/16, p=0.0005 ✔** | **14.204x, 15/16, p=0.0005 ✔** |
| vs `r1-conditional` | 1.052x, 10/16, p=0.45 — tie | 1.074x, 8/16, p=1.00 — tie |
| vs `r2-lhs` | 0.289x, 2/16 — **loses** | 0.295x, 4/16, p=1.00 — tie |
| vs `r3-strat-v` | 0.013x, 0/16 — **loses** | 0.013x, 0/16 — **loses** |
| Opus best3, vs `r2-lhs` | 1.182x, 4/16, p=1.00 — tie | 0.392x, 4/16, p=1.00 — tie |
| Opus best3, vs `r3-strat-v` | 0.051x, 0/16 — **loses** | 0.017x, 0/16 — **loses** |

**Opus sits exactly on `r1`** — 1.052x and 1.074x, ties at 10/16 and 8/16. It takes
the conditional-MC lever reliably (13.9x over the direct average, 15/16, in both
arms) and then stops at the rung the manual names.

**Opus's best draw reproduces `r2-lhs` to machine precision.** `c0-naked/rep1` and
my own `r2-lhs` agree to **3.2e-16 at every one of the 16 seeds** — independently
written, numerically the same estimator, down to the order the latents are drawn in.
So that rung is not merely reachable by a one-shot; it is what a one-shot writes when
it reaches, in 1 draw of 6.

### Headroom still on the table

Paired against `r3-strat-v`, the reference ceiling:

| | vs Opus med3 | vs Opus best3 |
|---|---|---|
| `c0-naked` | **79.88x** | **19.55x** |
| `c0-manual` | 78.27x | 58.99x |

For scale, V1 went into its pipeline column with 16.8x of headroom against Opus's
median and returned a resolved 65.5x / 21.1x win. This entry carries **79.9x against
the median and 19.6x against best-of-three**, on the conservative (naked) arm, with
the ceiling itself a lower bound. It is **not** the largest figure in the corpus: C1
went in with 783x and both sides landed on the i.i.d. sampling floor to 12 digits, so
the ordering of headroom does not order outcomes.

---

## The pipeline column (2026-12-25) — 841.9x, the programme's largest win

```
AUTONUMERICS_ACCURACY_SEEDS=16 uv run python benchmark/run.py --only L1 \
    --fresh --seed-study 16 --timeout 3600 \
    --results-json docs/win-candidates-6/pipeline_wc6.json
```

Same `mixed:opus+sonnet` agent defaults as the recorded wc3/wc4/wc5 columns.
**$13.6698** (opus $6.9353 + sonnet $6.7345), 32.7 min of conductor time (the record's
`wall_clock_seconds` is inflated to 6.8 h because the machine slept mid-run; the
monotonic `wall_seconds` is the real figure).

Verdict **`UNDERCLAIM`**: the pipeline claimed score 9, the harness verified **10**.
The shipped plan passed, `functional_ok: True`, at a graded hinge error of
**1.78e-07** — 2.2e-06 of the 8% gate.

| plan | approach | median rel. err, 16 seeds | x gate |
|---|---|---|---|
| **1-exact-lognormal-conditional-cv** (shipped) | exact lognormal step on the supplied `dW`, exact `V`, conditional Black–Scholes given `V`, **degree-6 polynomial control variate in `V`** | **4.801e-07** | 0.0000060x |
| 2-milstein | Milstein, 4 Brownian-bridge substeps, plain payoff average | 8.593e-03 | 0.1074x |
| 3-euler-maruyama | Euler, 16 bridge substeps, plain payoff average | 8.197e-03 | 0.1025x |

**The ranker shipped the best plan in its pool: regret 1.000x.** The corpus records the
opposite twice (G03's 185x regret, H07's 5.76x loss), so this is worth stating; it is
also an easy call, the shipped plan being ~17,000x better than the next.

**It is not the quadrature.** `seed_invariant: False`, p90/p10 spread 6.45x, and the
two-count gate reads `moved: true` with a delta of 1.36e-08 against a 1.31e-03 band.
The `constant` hazard of §7 did not fire on either side of this column.

### Paired, same 16 seeds, geometric mean with a two-sided sign test

| comparison | ratio | seeds | p |
|---|---|---|---|
| vs Opus `c0-naked` med3 | **841.892x** | 16/16 | 0.00003 ✔ |
| vs Opus `c0-naked` **best-of-3** | **205.993x** | 16/16 | 0.00003 ✔ |
| vs Opus `c0-manual` med3 | 824.835x | 16/16 | 0.00003 ✔ |
| vs Opus `c0-manual` best-of-3 | 621.700x | 16/16 | 0.00003 ✔ |

The naked arm is reported as the headline because it is the conservative read. For
scale, the programme's previous largest was C2 at 126.4x / 63.2x.

### It beats this batch's own reference ceiling by 10.5x

| vs | ratio | seeds |
|---|---|---|
| `r0-naive` | 11716.254x | 16/16 ✔ |
| `r1-conditional` | 886.044x | 16/16 ✔ |
| `r2-lhs` | 243.531x | 16/16 ✔ |
| **`r3-strat-v`** — the ceiling this suite was calibrated against | **10.539x** | 16/16 ✔ |

**And it got there by a lever I did not build.** `r3` builds `V`'s law by FFT
convolution and stratifies it, which is grid-limited at 5.7e-06. The shipped plan
instead keeps plain sampling of `V` and subtracts a degree-6 polynomial in `V` whose
mean is an **exact rational**: it computes `E[theta^m] = 3840/((m+2)(m+4)(m+6)(m+8)(m+10))`
with `fractions.Fraction` and expands `E[V^p]` over the four i.i.d. quarters
exactly. (That formula checks out independently — it reduces to `5*B(m/2+1, 5)` for the
stated density `10 theta (1-theta^2)^4`.) Having no grid, it has no grid bias, which
is exactly where `r3` bottoms out. **Prediction 2 of §8 is therefore satisfied in its
number and wrong in its mechanism**: it forecast 25x–90x from reaching `r3` or a near
relative, and the pipeline returned 841.9x from somewhere else entirely.

This is the **fourth** time in two batches that a model-written estimator has passed a
reference I calibrated a suite against — after Opus on U2 (13x), Opus's `r2`
reproduction on this entry, and V1's shipped plan beating `r3'`. Treat any authored
reference estimator as beatable.

---

## What this settles, and what it does not

**It settles §7.2's question in the affirmative, with the mechanism corrected.** The
margin survives a continuous latent: 79.9x of it is unclaimed by a one-shot. But
BUILD.md §1 had already established that the continuity is not the lever — a
continuous latent can only be stratified down to `1/sqrt(1-share)`, 3.1x even at a
90% variance share, and two designs died at exactly that cap. What opens the lever is
that the residual is removable **analytically**, so what is left to stratify is
one-dimensional and its law can be built. L1 is evidence for that property, not for
continuity, and the three wins it resembles (C2, V1, V5) all have it.

**The pipeline took the headroom and then some.** It did not merely close the 79.9x;
it went 10.5x past the ceiling that defined it, for a paired 841.9x against Opus's
median and 206.0x against its best of three. C1 remains the standing counter-example
to treating headroom as sufficient — 783x measured, 1.000x delivered — so what this
column adds is that the condition in §5 of
[`why-the-pipeline-wins.md`](../why-the-pipeline-wins.md) discriminates: both entries
had headroom, and the one whose residual is analytically removable converted it.

**The `constant` hazard did not fire on either side.** Six one-shot draws and three
pipeline plans all sampled; nothing is `seed_invariant`, and the shipped plan's
two-count delta is 1.36e-08 against a 1.31e-03 band. The hazard remains real and
recorded — BUILD.md §7 failed a solver correct to 7.9e-16 as a `constant` — but it did
not cost this entry anything, and the `seed_invariant` flag in both seed studies is
the guard if it ever does.

**What is still unsettled is whether the lever generalises past a one-dimensional
conditional.** Every win in the corpus, this one included, conditions on a scalar
(`B^H(T)`, the jump sum, the integrated variance). The shipped plan's control variate
is a polynomial in that one scalar, which is why a degree of 6 suffices. Nothing here
says what happens when the conditional expectation depends on two or more latents at
once, and that is the cheapest open question to attack next.

## State

Nothing is committed. Spend on this batch: **$14.9703** — $1.3005 for the one-shot
column and $13.6698 for the pipeline column. All three seed studies and every probe
were `$0`.
