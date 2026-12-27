# win-candidates-8 — the composition-depth entry (N1)

One entry, `N1 sde_jump_damped_call`, built 2026-12-26 to answer the question batch 7
left open (`docs/why-the-pipeline-wins.md` §7.7): **M1 showed the binding constraint
is no longer how large a lever is but how often the baseline finds it. Does needing
several reductions *in a forced order* put the margin out of one-shot reach?**

Status: **both columns complete.** Total API spend **$11.9305** ($1.4606 baseline +
$10.4699 pipeline). Every other measurement here is **$0** — the solvers are on disk
and were re-graded locally.

**Headline: a resolved win against all four baseline reductions, every one 16/16 at
p = 0.00003 — 870.861x vs Opus's naked median-of-three, 280.848x vs its naked
best-of-three, 425.057x vs the manual median and 90.672x vs the manual best-of-three.**
On the cross-batch table's convention (naked arm) that is the **largest margin in the
programme on both axes**, past L1's 841.892x / 205.993x. The baseline stopped exactly
where the entry was built to stop it — statistically *at* the full-jump-layer rung,
1.09x against `r2-jumpexact` (9/16, p = 0.804) — while the pipeline composed all three
reductions and the 2-D grid on top.

The result that matters beyond the size: **M1's win died at 0.545x against the manual
best-of-three and N1's does not die there.** Composition depth bought reach where
dimensionality alone did not, so §8.8's pre-registered publishable negative is *not*
the outcome of this batch.

## The entry

| | |
|---|---|
| id / slug | `N1` / `sde_jump_damped_call` |
| suite | `win-candidates-8` |
| contract | `num_paths=400000`, `dt=0.01`, `T=1.0`, `seed=42` |
| functional | `hinge = E[ exp(-A/a0) (X(1)-K)^+ ]`, `K=2.1`, `a0=0.05` |
| frozen truth | `4.30737613537217e-02` |
| gate | `functional_tol = 0.08` |
| moments | M1's engine with two closed-form jump factors — a pure control |

N1 composes V1's lever (batch 5) with M1's (batch 7) on M1's own process, at V1's own
jump parameters. Three reductions are available and the order is forced:

- **R1** — condition on the terminal Gaussian. Black-Scholes in closed form. The one
  variance lever `references/sde_manual.md` names.
- **R2** — the jump sum has no closed-form law (Merton's series needs Gaussian
  log-jumps; an n-fold convolution of shifted Betas is not elementary), so the
  Poisson count must be **enumerated with its weight** and the sum's law built by
  **convolution**.
- **R3** — the damping `exp(-A/a0)` depends on the first-half variance alone, so the
  conditional expectation is a function of two scalars that do not collapse.

## The reference ladder, 16 shared seeds, harness-graded

`ref_seed_study.py` grades the rungs through `runner.run_solver` and
`verify._functional_errs` at `verify.seed_study_seeds()` — the same code path and the
same seeds as the units, so the ladder and the column are one metric. It reproduces
the probe ladder in `BUILD.md` §3 to every printed digit on **five of the seven**
shared rungs (`r0`, `euler`, `r1`, `r2`, `r3`) and differs by 3–4% on `r4` and `r5`,
where the probe's dense-grid interpolation is not the solver's.

| rung | reductions | median | of gate |
|---|---|---|---|
| `euler-naive` | — | 5.8268e-03 | 0.0728x |
| `r0-naive` | — | 4.0617e-03 | 0.0508x |
| `r3-half2d-nojump` | R1+R3 | 3.4256e-03 | 0.0428x |
| `r1-conditional` | R1 | 2.6104e-03 | 0.0326x |
| `r2a-countonly` | R1+R2(count) | 7.1912e-04 | 0.0090x |
| `r2-jumpexact` | R1+R2 | 3.1293e-04 | 0.0039x |
| `r4-full-depth3` | R1+R2+R3 | 3.4810e-05 | 0.00044x |
| `r5-grid2d-depth3` | + a jittered 2-D grid | 1.7053e-06 | 0.000021x |
| `hazard-quadrature` | deterministic | 2.7734e-12 | **FAILED as a `constant`** |

Paired geometric means with exact two-sided sign tests:

| gap | ratio | wins | p |
|---|---|---|---|
| R1 over the direct average | 2.07x | 13/16 | 0.021 |
| **R3 alone, on top of R1** | **0.55x** | **6/16** | **0.455** |
| R2 whole, on top of R1 | 5.70x | 13/16 | 0.021 |
| **R3 given R2** | **9.78x** | **16/16** | **0.00003** |
| R2 given R3 | 101.47x | 16/16 | 0.00003 |
| R1 → R1+R2+R3 | 55.75x | 15/16 | 0.00052 |
| the 2-D grid on top | 30.27x | 16/16 | 0.00003 |
| R1 → the full stack | 1687.73x | 16/16 | 0.00003 |

The second and fourth rows are the entry. **The same reduction is a coin flip before
the jump layer is removed and 9.78x after it**, so finding one reduction collects
almost none of the margin.

### A composition finding one level down, not designed

`r2a-countonly` was added **after** the screen, because no authored rung matched what
`c0-manual/rep3` actually did. It splits R2 into its two halves:

| gap | ratio | wins | p |
|---|---|---|---|
| the Poisson **count** summed out, alone | 2.91x | 12/16 | **0.077** |
| the Beta **convolution** on top | 1.96x | 12/16 | **0.077** |
| both, i.e. R2 whole | **5.70x** | **13/16** | **0.021** |

Each half is **unresolved at 16 seeds** and only their composition clears. The entry
was built to show composition at the level of R1/R2/R3; R2 turns out to have the same
structure inside it, and that was not designed.

## The baseline column

`uv run python benchmark/oneshot.py --suite win-candidates-8 --condition c0 --manuals both --reps 3 --model opus --results-json docs/win-candidates-8/oneshot_wc8.json`

**6/6 PASS at score 10, $1.4606, 3.6 minutes, one turn each.** Solvers and their
`verify.json` are archived under `solvers/opus/` because `workspace_oneshot/` is
gitignored and that hole has already destroyed one baseline in this programme.

Seed-resolved on the hinge by `fnl_seed_study.py`. The harness's own `--seed-study`
grades `moment_frac_tol`, which on N1 is the deliberate control axis every correct
solver clears by an order of magnitude, so it would have resolved nothing.

| unit | reductions | graded | **median** | p90 | pass | nearest rung | $ |
|---|---|---|---|---|---|---|---|
| `naked` rep1 | R1 | 0.0255x | 0.0329x | 0.0857x | 16/16 | `r1-conditional` | 0.3909 |
| `naked` rep2 | R1 | 0.0484x | 0.0773x | 0.1516x | 16/16 | `euler-naive` | 0.1689 |
| `naked` rep3 | R1 | 0.0233x | 0.0326x | 0.0694x | 16/16 | `r1-conditional` | 0.1557 |
| `manual` rep1 | R1 | 0.0387x | 0.0513x | 0.0880x | 16/16 | `r0-naive` | 0.3410 |
| `manual` rep2 | R1 | 0.0255x | 0.0329x | 0.0857x | 16/16 | `r1-conditional` | 0.1884 |
| **`manual` rep3** | **R1+R2(count)** | 0.0212x | **0.0065x** | 0.0227x | 16/16 | `r2a-countonly` | 0.2157 |

Five of six stop at R1 — conditional MC given the vols and jumps, the one lever the
manual names. The sixth sums the Poisson count out analytically with its weights but
still **samples** the shifted-Beta jump sizes, taking the half of R2 that has a
closed form and skipping the half that does not.

It does not matter that it skipped it. `manual rep3` is **indistinguishable from the
full R2 reference**: 1.24x, 10/16, p = 0.455. A well-implemented count-only estimator
reaches the full-jump-layer rung, so the convolution — the part V1 established cannot
be recalled — is worth nothing here once the count is summed out. It is also not
resolvably better than `r2a-countonly` (0.63x, 5/16, p = 0.210); the three estimators
sit in one band.

### What the pipeline has to beat

| reduction | median of gate | to `r4` | to `r5` |
|---|---|---|---|
| `naked` med-of-3 | 0.0457x | 102.02x (16/16) | 3088.19x (16/16) |
| `naked` best-of-3 | 0.0151x | 32.90x (15/16) | 995.92x (16/16) |
| `manual` med-of-3 | 0.0217x | 49.79x (16/16) | 1507.31x (16/16) |
| **`manual` best-of-3** | **0.00557x** | **10.62x (14/16, p=0.004)** | **321.54x (16/16)** |

The manual arm is the stronger baseline, as it was on M1 and for the same reason:
one draw in six reaches past R1 and an oracle over three keeps it. Against that
strongest reduction the baseline is statistically **at** `r2-jumpexact`
(1.09x, 9/16, p = 0.804) and no further.

## The pipeline column

`AUTONUMERICS_ACCURACY_SEEDS=16 uv run python benchmark/run.py --only N1 --fresh --seed-study 16 --timeout 3600 --results-json docs/win-candidates-8/pipeline_wc8.json`
on the `mixed:opus+sonnet` agent defaults, the same configuration as the recorded
wc3–wc7 columns.

| | |
|---|---|
| verdict | **UNDERCLAIM** — the pipeline's kernel scored 9 (`analytic`, `certified: false`), the harness verified **10** |
| shipped plan | `1-exact-transition-conditional-strat`, chosen from 3 |
| hinge, contract seed | 8.110e-06 relative, **0.000101x** of the 8% gate |
| cost | **$10.4699** — opus $6.0752 + sonnet $4.3947, at `run.cost.usd` |
| wall | 34.1 min solve, 39.1 min total |

The UNDERCLAIM is the cap-at-9 pattern already in the record: an `analytic`-provenance
plan that the kernel cannot certify stops at 9 however accurate it is. The harness's
independent check passed it at 10.

### What the shipped plan did

It composed **every reduction on the ladder, and then the grid**:

> *"the hinge is a deep conditional estimator, with W integrated out by the Black
> formula, the Poisson count summed, the jump marks convolved, the (θ₃, θ₄) pair
> integrated by quadrature, and (θ₁, θ₂) sampled by 2-D jittered stratification in 16
> independent replicates."*

That is R1, then both halves of R2, then R3 — split as a deterministic quadrature over
the second-half latents and a jittered 2-D stratification over the first-half pair. It
is `r5-grid2d-depth3`'s construction, reached independently, and the **jittered
replicates are what keep it a sampler**: its two-count delta is 8.4e-07 against a
1.03e-02 band, so the `constant` hazard the entry records did not fire.

### All three plans, seed-resolved and placed on the paired ladder

| plan | median of gate | p90 | pass | nearest rung | reductions |
|---|---|---|---|---|---|
| **1 `exact-transition-conditional-strat`** | **5.902e-05** | 1.373e-04 | 16/16 | `r5-grid2d-depth3` | R1+R2+R3+grid |
| 2 `milstein-conditional-cv` | 4.028e-04 | 1.291e-03 | 16/16 | `r4-full-depth3` | R1+R2(count)+regression CV |
| 3 `euler-maruyama-pathwise-cv` | 2.400e-02 | 4.565e-02 | 16/16 | `r1-conditional` | pathwise payoff + 2-feature CV |

Paired against the rungs, the shipped plan is **8.5x past `r4-full-depth3`**
(0.117x, 2/16, p = 0.004) and **3.55x short of `r5-grid2d-depth3`** (13/16, p = 0.021).

**Plan 2 reached depth 3 by a different route and is worth recording.** It takes R1 and
R2's count half and then attacks R3's residual with a *regression control variate* in
the θ-polynomial damping terms rather than by splitting `A` from `B` — and it lands
statistically **at** `r4-full-depth3` (0.803x, 7/16, p = 0.804). So there are two
independent routes to depth 3 on this entry, and the second is L1's winning lever
(a control variate with exactly known means) transplanted here.

**Plan 3 is the discretised cross-check and behaves as one**: its hinge is the pathwise
payoff off Euler paths, it sits at the `r1-conditional` rung (0.931x, 8/16, p = 1.00),
and it passes 16/16 — which is the step axis confirming it is closed, since a plan that
reads the payoff off discretised paths is still nowhere near the gate.

### The comparison

| baseline reduction | pipeline wins by | wins | p | |
|---|---|---|---|---|
| `naked` med-of-3 | **870.861x** | 16/16 | 0.00003 | **resolved win** |
| `naked` best-of-3 | **280.848x** | 16/16 | 0.00003 | **resolved win** |
| `manual` med-of-3 | **425.057x** | 16/16 | 0.00003 | **resolved win** |
| **`manual` best-of-3** | **90.672x** | 16/16 | 0.00003 | **resolved win** |

**Ranker regret: none.** The shipped plan *is* the pool best, so there is no test to
run — reported as such rather than as a p-value, since comparing a plan with itself
gives 0/16 ratios above 1 and would print p = 0.00003 on a null result. The corpus
records the opposite twice (G03's 185x regret, W10's 24x), so this is worth stating.

## Predictions, scored

`BUILD.md` §8 pre-registered eight. All eight are now settled.

1. **Hit rate — CORRECT, exactly.** Predicted at most one of six draws reaching R2 and
   none reaching R2 and R3 together: **1 of 6 and 0 of 6**. The nuance is that the one
   draw took R2's count half, not R2 whole — but it landed in R2's band, so the
   prediction is right on the property it named.
2. **Where the baseline lands — CORRECT.** Predicted the best unit's median between
   `r2-jumpexact` (0.0039x) and `r1-conditional` (0.0326x) inclusive: **0.0065x**.
3. **No verdict cliff — CORRECT on this side.** 6/6 PASS at score 10.
4. **The hazard does not fire — CORRECT on this side.** All six sample: two-count
   deltas 1.2e-04 to 8.7e-04 against a 1.03e-02 band, none seed-invariant.
6. **The authored ladder holds on this side.** No unit approaches
   `r5-grid2d-depth3`'s 0.000021x.
5. **The pipeline takes R1 and R2 — CORRECT, and it took R3 too.** Predicted the
   shipped plan's median at or below `r2-jumpexact`'s 0.0039x; measured **0.000059x**,
   66x below it. The open question §8.5 declined to predict is answered: it took R3,
   by quadrature on one latent pair and jittered stratification on the other.
6. **The authored ladder holds — CORRECT, on both sides.** `r5-grid2d-depth3` is still
   3.55x better than the shipped plan (13/16, p = 0.021). This is the second time in
   the programme the ladder has held, after M1; on L1 the pipeline beat the reference
   ceiling by 10.5x and on U2 Opus beat it by 13x.
7. **Untested, and it stays untested.** The falsification condition — an R3-without-R2
   solver landing within 3x of `r4` — was never triggered: no draw and no plan took R3
   without first removing the jump layer. The central claim was not put at risk by
   either column, which is a limit of the test, not support for the claim.
8. **The honest negative does NOT apply.** The margin against the strongest baseline
   reduction is 90.672x (16/16, p = 0.00003), not the ~1x collapse M1 produced. The
   estimator axis is not exhausted.

## Files

| | |
|---|---|
| `BUILD.md` | the build record: construction, truth by four routes, calibration, harness grades, the eight predictions |
| `README.md` | this file |
| `oneshot_wc8.json` | the screen's own record |
| `solvers/opus/` | all six solvers with their `verify.json`, archived out of the gitignored workspace |
| `solvers/r*/`, `solvers/hazard-quadrature/` | the nine reference rungs |
| `ref_seed_study.py` / `.json` | the harness-graded ladder at the 16 shared seeds, with paired gaps |
| `fnl_seed_study.py` / `.json` | the units seed-resolved on the hinge, with paired unit-vs-rung statistics |
| `baseline_reductions.json` | the four per-seed baseline reductions the pipeline had to beat |
| `pipeline_wc8.json` / `.REPORT.md` | the conductor's own record |
| `solvers/pipeline/` | all three plans with `SOLUTION.md` and `evaluation.json`, plus the conductor's `STATE.md`, archived out of gitignored `workspace/` |
| `archive_pipeline.py` | does that archiving, every plan and not only the winner |
| `fnl_seed_study_pipeline.py` / `.json` | the plans seed-resolved on the hinge |
| `headroom.py` / `headroom.json` | the four reductions against every rung, the pipeline against all four, and ranker regret |
| `probes/` | the design probes, including the discarded designs |

## Caveats

- Single-seed readings must not be used. The screen's graded seed puts `manual rep3`
  at 0.0212x and its median is 0.0065x — a 3.3x misreading, and the only unit whose
  graded seed is *worse* than its median. On L1 the graded seed misstated units by up
  to 1.89x and on M1 by up to 29.8x.
- `c0-naked/rep1` and `c0-manual/rep2` are different files implementing the same
  algorithm down to the RNG call order: bit-identical hinge values and bit-identical
  two-count deltas. Both are kept, since the screen drew them independently and
  best-of-3 must see both.
- The naked/manual split measured something here, unlike on V1/V5: the only unit past
  R1 is in the manual arm. But `references/sde_manual.md` names conditional MC and
  nothing about enumerating a discrete latent, so the manual cannot have supplied
  that step; with one draw of six the split is not resolvable either way.
- The pipeline's win is **not** a selection win. The ranker shipped the pool best, but
  the *next* plan is also past `r4` — so unlike C2, where 1 of 3 plans carried the
  margin and the other two sat at baseline, here 2 of 3 plans reach depth 3 by
  different routes. What wins is instantiating several programs, not choosing between
  them.
- `r4-full-depth3` and `r5-grid2d-depth3` differ by 3-4% in median from the probe
  reimplementation in `BUILD.md` §3, which is why the paired gaps read 9.78x and
  30.27x here against the probe's 9.65x and 21.15x. The harness-graded figures in
  this file are the authoritative ones.
