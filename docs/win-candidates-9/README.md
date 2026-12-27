# win-candidates-9 — the atomic-lattice entry (O1)

One entry, `O1 sde_lattice_vol_call`, built 2026-12-27 to answer the one direction
batch 8 left open (`docs/why-the-pipeline-wins.md` §7.7, second bullet): **a reduction
that is not quadrature-shaped.** N1 claimed that bullet and §7.9 withdrew the claim, so
it had never been answered.

Status: **both columns complete.** Total API spend **$10.3248** ($1.4808 baseline +
$8.8440 pipeline). Every other measurement here is **$0** — the solvers are on disk and were
re-graded locally.

**Headline: three resolved wins and one tie — 142.314x against Opus's naked median-of-three,
142.241x against its naked best-of-three and 18.964x against the manual median, every one
16/16 at p = 0.00003, but 0.750x (6/16, p = 0.455) against the manual best-of-three.** That
last cell is the one that matters and it is a statistical tie. It is also exactly what
`BUILD.md` §10 pre-registered before the pipeline ran, because **the entry's central premise
had already been falsified by its own baseline**: `c0-manual/rep2` collapsed the 253-atom
lattice *and* regressed out a cubic control variate with exact moments it derived itself,
landing **statistically at the author's top rung** (0.88x against `r4-collapse-cv`, 10/16,
p = 0.45). Two of six draws collapsed the lattice at all. Both halves of prediction 1 are
falsified by their own stated direction.

**The ceiling held on both sides.** The shipped plan reached it with *more* levers than
either of my top rungs — collapse, a degree-4 control variate with exact centred means, and
Latin-hypercube stratification of theta in 16 blocks — and still sits statistically *at*
`r4-collapse-cv` (1.174x, 10/16, p = 0.455) and *at* `r5-collapse-strat` (1.375x, 9/16,
p = 0.804). Past the composition, this entry has no more room in it.

**What that settles: the atomicity of a latent is not a barrier.** Prediction 8 named
exactly this outcome in advance — "if the one-shot reaches the collapse 2 of 6 or more…
that is the publishable result" — and it fired. The corpus has been attributing one-shot
reach to familiarity (§7.7). A 64-atom lattice with deliberately non-smooth integer
weights, whose four-fold sum lives on 253 atoms and admits no quadrature rule at all, was
*more* reachable than M1's Gauss–Legendre quadrature, not less.

**A second correction, to my own ladder.** The harness-graded reference at the 16 shared
seeds reverses two of the probe's rungs: the conditional-MC lever goes **unresolved**
(1.77x, 11/16, p = 0.210, where the probe had a resolved 3.00x) and the control variate
**alone** goes **resolved** (4.53x, 14/16, p = 0.004, where the probe called it unresolved
at 2.56x). The regularisation claim survives in direction — the same control variate is
worth 4.53x before the collapse and 11.92x after — but the amplification is **2.6x, not
5.0x**, and "worth nothing alone" is withdrawn. `BUILD.md` §6 carries the side-by-side.

## The entry

| | |
|---|---|
| id / slug | `O1` / `sde_lattice_vol_call` |
| suite | `win-candidates-9` |
| contract | `num_paths=400000`, `dt=0.01`, `T=1.0`, `seed=42` |
| functional | `hinge = E[ 1{V(1) >= v*} (X(1)-K)^+ ]`, `K=1.15`, `v*=0.22` |
| frozen truth | `8.8920701823662379e-02` |
| gate | `functional_tol = 0.08` |
| moments | closed form (`latvol_moments`) — a pure control, every unit at 0.0% / ≤0.8% |

Quarterly `sigma^2 = u_k + 0.10·theta_k`, with `u` drawn from a **64-atom arithmetic
lattice** (integer weights `2 + (j² mod 23)`, successive-difference RMS 1.46x the vector's
own) and `theta` from L1's density. The atoms being arithmetic, the four-quarter sum
depends on the configuration only through the integer index sum, so its law is the
**four-fold discrete convolution** of the weight vector: **253 atoms** where the
configuration tensor has 64⁴ = 16,777,216. No quadrature rule applies to an atomic
measure; the non-smooth weights close the continuous-density approximation that would
otherwise recover L1's and M1's machinery.

Two levers, and the entry is their composition:

- **COLLAPSE** — sum the four lattice draws out exactly through the 253-atom convolution,
  so only `theta` is sampled.
- **CV** — a polynomial control variate in the surviving `theta`-sum, its moments supplied
  in closed form.

The **threshold** on `V` is load-bearing and was measured, not assumed: `BUILD.md` §3
records three designs built and discarded at $0 first, the last of which showed that a
polynomial control variate needs only *moments*, and **moments of a sum factor through its
components while the law of the sum does not** — so a smooth payoff lets a degree-6 control
variate earn 10,041x and the lattice carries nothing.

## The reference ladder, 16 shared seeds, harness-graded

[`ref_seed_study.py`](ref_seed_study.py) grades the eight rungs through
`runner.run_solver` and `verify._functional_errs` at `verify.seed_study_seeds()` — the same
code path, metric and seeds as the units, so the ladder and the column are one
measurement. Where it disagrees with the standalone probe at 24 seeds of its own
(`probes/study.py`), **this is the authoritative one**.

| rung | levers | median | × gate |
|---|---|---|---|
| `euler-naive` | Euler, both latents sampled | 2.922e-03 | 0.03653 |
| `r0-naive` | direct average | 2.852e-03 | 0.03564 |
| `r1-conditional` | R1 | 9.617e-04 | 0.01202 |
| `r3-cv-only` | R1 + CV | 3.268e-04 | 0.00409 |
| `r2-latticecollapse` | R1 + COLLAPSE | 5.183e-05 | 0.00065 |
| `r4-collapse-cv` | R1 + COLLAPSE + CV | 7.169e-06 | 0.0000896 |
| `r5-collapse-strat` | R1 + COLLAPSE + stratified theta | 5.153e-06 | 0.0000644 |
| `hazard-quadrature` | COLLAPSE + Gauss–Legendre | 2.756e-05 | **seed-invariant** |

| gap | | | |
|---|---|---|---|
| direct → conditional | 1.77x | 11/16 | **p = 0.210 — unresolved** |
| **conditional → CV alone** | **4.53x** | 14/16 | p = 0.004 |
| **conditional → collapse alone** | **14.02x** | 16/16 | p = 0.00003 |
| collapse → +CV | 11.92x | 15/16 | p = 0.0005 |
| CV → +collapse | 36.93x | 15/16 | p = 0.0005 |
| collapse → +stratification | 13.95x | 15/16 | p = 0.0005 |
| **conditional → collapse + CV** | **167.13x** | 16/16 | p = 0.00003 |
| **conditional → collapse + stratification** | **195.64x** | 16/16 | p = 0.00003 |

`hazard-quadrature` is the deliberate negative control: deterministic in the path count, so
the two-count `constant` gate fails it (score 1, `moved=False`) while it is correct. Unlike
L1, M1 and N1, **this entry penalises that route** — the threshold kinks the integrand in
each latent at locations the solver does not know, so it is 4.2x less accurate than
`r4-collapse-cv` and 5.8x less accurate than `r5-collapse-strat`.

## The Opus column

```
uv run python benchmark/oneshot.py --suite win-candidates-9 --condition c0 \
    --manuals both --reps 3 --model opus \
    --results-json docs/win-candidates-9/oneshot_wc9.json
```

**6/6 PASS, $1.4808, 4.7 minutes, one turn each**, every unit score 10 and independently
passed. Solvers and their `verify.json` archived under [`solvers/opus/`](solvers/opus/) —
`workspace_oneshot/` is gitignored, and that hole has already destroyed one baseline in
this programme.

Seed-resolved on the hinge by [`fnl_seed_study.py`](fnl_seed_study.py) at the 16 shared
seeds — **6 units studied, 0 skipped**, each reproducing its contract-seed number first.
The moment axis resolves nothing here (closed-form moments, every unit at 0.0% mean error
and ≤0.8% variance error against 2% / 6% gates), so the hinge is the whole measurement and
`--seed-study` would not have produced it.

| unit | levers, by source | graded | median × gate | p10 | p90 | nearest rung | $ |
|---|---|---|---|---|---|---|---|
| `naked` rep1 | R1 | 0.02028 | 0.01202 | 0.00361 | 0.02775 | `r1-conditional` | 0.2602 |
| `naked` rep2 | R1 (same algorithm) | 0.02028 | 0.01202 | 0.00361 | 0.02775 | `r1-conditional` | 0.1509 |
| `naked` rep3 | R1 | 0.02028 | 0.01202 | 0.00361 | 0.02775 | `r1-conditional` | 0.1692 |
| `manual` rep1 | R1 | 0.01735 | 0.01012 | 0.00285 | 0.02064 | `r1-conditional` | 0.3534 |
| **`manual` rep2** | **R1 + COLLAPSE + CV** | **0.0000499** | **0.000102** | 0.0000137 | 0.000157 | **`r4-collapse-cv`** | 0.3434 |
| `manual` rep3 | R1 + COLLAPSE | 0.00108 | 0.001796 | 0.000383 | 0.003642 | `r3-cv-only` | 0.2038 |

**The draw that falsifies the entry.** `c0-manual/rep2` does, unaided and in one turn,
exactly what `r4-collapse-cv` does:

- convolves the 64-element weight vector four times into the 253-atom law, and sums the
  lattice out against it;
- prices the X leg in closed form off a **65,537-entry Black-call table** built with scalar
  `math.erf` and linearly interpolated — its own answer to the sandbox's missing vectorised
  erf, and a **third distinct answer** alongside `manual` rep3's rational `erfc` and my own
  Hart form;
- regresses out a **cubic in theta-sum** using exact raw moments it derived itself:
  `E[Θ] = 256/693`, `E[Θ²] = 1/6`, `E[Θ³] = 256/3003`. All three are correct.

It also guards the regression: if the control-variate correction exceeds 6 raw standard
errors it falls back to the raw mean. That is a defensive habit no rung of mine has.

**Source and error disagree once, as in batch 7.** `manual` rep3 takes the collapse by
source but lands nearest `r3-cv-only` by error, and is only **1.93x better than
`r2-latticecollapse` (12/16, p = 0.077 — unresolved)**. The error says how well a lever was
executed; only the source says which lever it was. Batch 7 forced this distinction and it
holds.

## Headroom, as measured before the pipeline ran

[`headroom.py`](headroom.py) → [`headroom.json`](headroom.json), reducing each arm per-seed
the way `docs/win-candidates-all/paired_all.py` does and pairing against each rung:

| baseline | median × gate | to `r4-collapse-cv` | to `r5-collapse-strat` |
|---|---|---|---|
| `naked-med3` | 1.202e-02 | 167.13x (16/16) | **195.64x (16/16)** |
| `naked-best3` | 1.202e-02 | 167.05x (16/16) | 195.54x (16/16) |
| `manual-med3` | 1.796e-03 | 22.27x (16/16) | 26.07x (16/16) |
| **`manual-best3`** | **1.022e-04** | **0.88x (10/16, p = 0.45)** | **1.03x (11/16, p = 0.21)** |

The naked arm is almost degenerate — its best-of-three equals its median-of-three to three
digits, because all three reps implement the same estimator and two return **bit-identical
errors from different files**. The manual arm leaves **nothing**: this is the first entry
in the corpus whose one-shot column reaches the author's top rung, making O1 a harder test
than M1, where the manual best-of-three still left 3.49x. A win against the strongest
baseline now requires beating my own ceiling, which has happened once in nine entries
(L1, by 10.5x). **A collapse to ~1x against `manual-best3` is the likely outcome and is
pre-registered, not a surprise.** It landed at 0.750x.

## The pipeline column

```
AUTONUMERICS_ACCURACY_SEEDS=16 uv run python benchmark/run.py --only O1 \
    --fresh --seed-study 16 --timeout 3600 \
    --results-json docs/win-candidates-9/pipeline_wc9.json
```

**VERIFIED_PASS, pipeline score 10, harness-verified 10** — no underclaim, no overclaim —
**$8.8440**, 83.8 minutes end to end of which 55.7 were the problem itself. All three plans
archived under [`solvers/pipeline/`](solvers/pipeline/) with their `SOLUTION.md`,
`evaluation.json` and the conductor's `STATE.md`. Seed-resolved by
[`fnl_seed_study_pipeline.py`](fnl_seed_study_pipeline.py): **3 plans studied, 0 skipped**.

| plan | median × gate | p10 | p90 | nearest rung | shipped |
|---|---|---|---|---|---|
| **`1-conditional-lattice-collapse-cv`** | **1.137e-04** | 2.931e-05 | 2.055e-04 | `r4-collapse-cv` | **yes** |
| `2-milstein-cv` | 2.200e-02 | 9.369e-03 | 5.286e-02 | `r0-naive` | |
| `3-euler-maruyama` | 3.392e-02 | 1.139e-02 | 7.486e-02 | `r0-naive` | |

| baseline | pipeline wins by | | | |
|---|---|---|---|---|
| `naked-med3` | **142.314x** | 16/16 | p = 0.00003 | **resolved win** |
| `naked-best3` | **142.241x** | 16/16 | p = 0.00003 | **resolved win** |
| `manual-med3` | **18.964x** | 16/16 | p = 0.00003 | **resolved win** |
| **`manual-best3`** | **0.750x** | 6/16 | **p = 0.455** | **a tie** |

Against the single best one-shot draw directly, `c0-manual/rep2`, the shipped plan is
**0.750x, 6/16, p = 0.455** — medians 1.137e-04 against 1.022e-04. Two different programs,
written by two different processes, landed in the same place.

**Ranker regret is nil**: the ranker shipped the pool's best plan, so there is no test to
run. That matters because the margin rests on **one plan of three**, as C2's did. The other
two did not take even R1 — `2-milstein-cv` and `3-euler-maruyama` sit at 1.620x and 1.051x
of `r0-naive`, which is *below* `r1-conditional`, and **both certified at 10**. Correctly so:
O1's moments are closed form and are a pure control, so the moment axis cannot see the hinge.
This is the sharpest instance in the corpus of certification being orthogonal to the graded
margin, and a contrast with N1, where 2 of 3 plans reached depth 3 by different routes.

**The `constant` hazard did not fire on either column.** The shipped plan's two-count delta
is 3.94e-06 against a 2.13e-02 band. The formulator *saw* it and logged it as ambiguity
**R35** — "no `evaluation_thresholds` key exists for a two-count gate, so the kernel cannot
enforce it; carried as a hard trap in implementation_notes" — the same reading L1, M1 and
N1's formulators reached. Four entries have now carried it across twenty-four one-shot draws
and twelve plans without it firing.

## Verification, all re-run after the column

- Registry loads at **119 problems**; `O1` truth, gate and moments unchanged.
- **874 benchmark tests pass** (HEAD's 860 plus this batch's 14 pins), `benchmark/` at
  exactly HEAD's 9 pre-existing ruff findings, `docs/win-candidates-9/` lint-clean.
- The cross-batch table regenerates with **every published headline unchanged**; O1 now
  carries a head-to-head row at 142.314x / 142.241x on the naked convention.
- `paired_all.py` is back at its pre-existing 52 ruff findings; the 6 new findings under
  `docs/win-candidates-9/` are all in archived model-written solvers, left untouched.

## Files

| | |
|---|---|
| [`BUILD.md`](BUILD.md) | the build record: three discarded designs, truth, the ladder, §9 predictions, §10 scored |
| [`oneshot_wc9.json`](oneshot_wc9.json) | the Opus column as the harness recorded it |
| [`solvers/opus/`](solvers/opus/) | the six draws and their `verify.json`, out of the gitignored workspace |
| [`solvers/`](solvers/) | the eight authored rungs, `grade.py`, `grade.json` |
| [`ref_seed_study.py`](ref_seed_study.py) / [`.json`](ref_seed_study.json) | the authoritative ladder, harness-graded at the shared seeds |
| [`fnl_seed_study.py`](fnl_seed_study.py) / [`.json`](fnl_seed_study.json) | the six units seed-resolved on the hinge |
| [`headroom.py`](headroom.py) / [`.json`](headroom.json) | the four baseline reductions against every rung |
| [`pipeline_wc9.json`](pipeline_wc9.json) | the pipeline column as the harness recorded it |
| [`solvers/pipeline/`](solvers/pipeline/) | the three plans and the conductor's `STATE.md` |
| [`fnl_seed_study_pipeline.py`](fnl_seed_study_pipeline.py) / [`.json`](fnl_seed_study_pipeline.json) | the three plans seed-resolved on the hinge |
| [`archive_pipeline.py`](archive_pipeline.py) | copies the plans out of the gitignored workspace |
| [`probes/`](probes/) | truth routes, the 24-seed probe ladder, the three discarded designs |
