# win-candidates-8 — N1, the composition-depth entry

Authored 2026-12-26. **No model has run: this batch has cost $0 so far.**

Built to answer the question [`docs/why-the-pipeline-wins.md`](../why-the-pipeline-wins.md)
§7.7 raised. M1 established that the estimator lever survives a two-latent conditional
and that a one-shot takes it about **one draw in six**, which moved the binding
constraint on a margin from the *size* of the lever to **how often the baseline finds
it**. §7.7 named three directions; this entry takes two of them and substitutes for the
third, and §1 says exactly which and why.

---

## 1. What §7.7 asked for, and what was built against each bullet

**"More latents, not harder ones."** Taken literally. The entry invents no new lever.
It composes V1's (`win-candidates-5`) with M1's (`win-candidates-7`), on M1's own
process, at V1's own jump parameters — so the only new thing is that **three**
reductions are required where M1 needed two, and that the order is forced.

**"A reduction that is not quadrature-shaped."** Taken as the choice of second lever.
Both sides reached M1's second dimension by Gauss–Legendre over a smooth
one-dimensional density, which §7.7 called "close to a reflex". V1's lever is not that
shape: the jump sum enters through a **discrete** latent that must be *enumerated* with
its Poisson weight, and the sum's law has no closed form at any `n >= 2` — Merton's
series needs Gaussian log-jumps, and an n-fold convolution of shifted Beta densities is
not elementary. The reduction is invention, not recall, which is the same argument that
separated C2 (survived) from C1 (a single draw remembered the closed form).

**"Measure the baseline's hit rate before authoring, not after."** *Not done, and it
cannot be* — the hit rate is what the screen measures, and the screen is the spend.
What was done instead: compose two levers whose individual hit rates are **already
recorded**. On V1/V5 the one-shot wrote plain conditional MC and left 16.8x/10.2x of
jump-layer margin unclaimed; on M1 one draw of six integrated the second latent out. If
the rates were independent the joint rate would be low already, and §4 measures a
reason it should be lower still. That reasoning is a prediction, pre-registered in §8,
not a measurement — the ~$1.50 screen remains the only thing that settles it.

---

## 2. The construction

M1's process with V1's jump law multiplied in:

```
X(T) = X0 exp(mu T - V/2 + sqrt(V) Z + S_N),     V = A + B
A = dseg (s(th_1)^2 + s(th_2)^2),  B = dseg (s(th_3)^2 + s(th_4)^2)
th_k ~ Kumaraswamy(2, 5) i.i.d.,   s(th) = 0.10 + 0.50 th,   dseg = 1/4
S_N = sum_{i<=N} J_i,  N ~ Poisson(0.80),  J = 0.15 + 0.65 Beta(2, 5)

hinge = E[ exp(-A/a0) (X(T) - K)^+ ],   K = 2.1,  a0 = 0.05
```

Everything except `lam`, `K` and the jump law is `VOLMIX_PARAMS` unchanged, and the
jump law is V1's verbatim (`lo = 0.15`, `scale = 0.65`, `Beta(2, 5)`). `lam` is raised
from V1's 0.30 so the jump count carries real variance at 400k paths. `K = 2.1` sits
well above `E[X(1)] = 1.4266`, so the hinge's mass comes from paths that either drew
high volatilities or drew a jump — which is what makes the jump layer the *dominant*
reduction rather than a refinement.

**The three reductions, and why the order is forced.**

| | reduction | why it is unavailable earlier |
|---|---|---|
| R1 | condition on the terminal Gaussian → Black–Scholes | — (the reflex; manual rule 0b) |
| R2 | enumerate `N`, convolve the Beta jump sum | needs R1: the closed form it integrates *is* R1 |
| R3 | split `A` from `B` (M1's lever) | **worth nothing without R2** — §3 |

---

## 3. The measurement: a reduction worth nothing until the one before it is taken

16 paired seeds (`verify.seed_study_seeds()`'s own range), 400,000 paths, geometric
mean of per-seed ratios with an exact two-sided sign test
([`probes/study.py`](probes/study.py), `probes/study.json`).

| rung | median, as a fraction of the 8% gate | p10 | p90 | worst |
|---|---|---|---|---|
| `r5-grid2d-depth3` | 1.65e-05 | 7.6e-06 | 4.9e-05 | 7.7e-05 |
| `r4-full-depth3` | 4.51e-04 | 1.2e-04 | 1.1e-03 | 1.4e-03 |
| `r2-jumpexact` | 3.91e-03 | 2.4e-03 | 5.8e-03 | 8.3e-03 |
| `r1-conditional` | 3.26e-02 | 2.6e-03 | 6.9e-02 | 0.147 |
| `r3-half2d-nojump` | 4.28e-02 | 1.7e-02 | 9.0e-02 | 0.156 |
| `r0-naive` | 5.08e-02 | 1.5e-02 | 0.104 | 0.128 |
| `euler-naive` | 7.28e-02 | — | 0.148 | **0.163** |

| paired gap | gain | wins | p |
|---|---|---|---|
| R1 over the direct average | 2.07x | 13/16 | 0.02127 |
| R2 on top of R1 | 5.70x | 13/16 | 0.02127 |
| **R3 on top of R1, jumps still sampled** | **0.55x** | **6/16** | **0.45450** |
| R2 and R3 together, over R1 | 55.01x | 15/16 | 0.00052 |
| **R3 *given* R2** | **9.65x** | **16/16** | **0.00003** |
| R2 *given* R3 | 100.12x | 16/16 | 0.00003 |
| a jittered 2-D grid over the Latin hypercube | 21.15x | 16/16 | 0.00003 |
| the 2-D grid over R1 | **1163.48x** | 16/16 | 0.00003 |

**The third row is the entry.** M1's winning lever, applied here before the jump layer
is removed, earns *nothing*: 0.55x on 6 of 16 seeds is a coin flip, and the sign test
says so. The jump sum's variance dominates, so splitting the volatility latents cannot
touch it. The same lever applied *after* R2 earns 9.65x on 16 of 16. A solver that
finds one reduction collects almost none of the margin.

**Not a strike artifact.** At `K = 2.5` the same three gaps read 9.68x (15/16), **0.71x
(6/16, p = 0.455)** and 10.42x (16/16) — the null in the middle reproduces, and the
levers either side grow.

**Two honest qualifications.** First, R1 is nearly worthless here on its own terms too:
2.07x, where on M1 it was 9.09x. Almost all the variance is in the latents, not the
Brownian motion, so the one lever `references/sde_manual.md` names buys a factor of two
and stops — which is a *feature* for discrimination but means the real depth is R2 then
R3, with R1 free. Second, the top rung still *samples*: the 2-D grid's 1.32e-06 is
sampling error, not an interpolation floor, so the two-count gate does not fire on it.

---

## 4. Truth, pinned by four routes

`_JDAMP_HINGE = 4.30737613537217e-02`.

| route | what it is | agreement |
|---|---|---|
| A | Poisson series + direct Beta convolution (Richardson from `2h` to `h`), crossed with a product Gauss–Legendre tensor over the two half-variance laws | stable to **9.8e-15** over `nq` = 20/30/40 × `n_ch` = 120/200 |
| B | FFT self-convolution of the half-variance law crossed with **Carr–Madan inversion of the jump sum's characteristic function** — no step shared with A on either axis | **2.04e-09** at `m = 12000`, falling at exactly second order: 3.26e-08 → 8.15e-09 → 2.04e-09 |
| jump layer alone | direct convolution vs Carr–Madan, compared pointwise at three total variances | **1.2e-13 to 3.9e-13** |
| C | 20,000,000-path exact-in-law direct sample | **z = +0.24** of its own standard error |

**The first literal frozen here was wrong in its ninth digit, and route B is what caught
it.** `jdamp_jump_call`'s `nmax` defaulted to 12, and at `nmax = 12` route B's rebinning
sequence *stalled* at 4.4e-09 instead of quartering — which is what a bias in A looks
like from B. The cause: **the Poisson tail has to be truncated against the
payoff-weighted tail, not the probability tail.** `P(N = 13)` is 4e-13, but thirteen
jumps multiply the price by about `e^{13 x 0.336} = 81`, so the omitted terms still
carried 3.7e-09. With `nmax = 20` the series is converged (2.2e-11 from 14; 16 and 20
agree to 1e-13), route B's sequence is clean second order, and the two independent
jump-layer algorithms agree **four orders better** than before. V1's `jump_beta_hinge`
is safe for the same reason in reverse — `nmax = 24` at `lam T = 0.30`.

The convolution rule is clean second order in `h` (relative changes −2.81e-06,
−7.02e-07, −1.76e-07 as `h` halves from 8e-4 — a ratio of 4.0), so the Richardson step
is sound; the extrapolated value moves by 3.2e-13 between `h = 2e-4` and `1e-4`. Truth
therefore resolves the graded quantity about **1e11 times finer** than the 8% gate it
is read against.

The jump sum's *characteristic* function is closed form (Kummer's `1F1`) while its
*density* is not. That asymmetry is what makes route B a second algorithm rather than a
second spelling of the first, and it is also why the moment gates stay closed form
while the hinge does not.

---

## 5. Calibration

**The gate is 8%**, calibrated the way wc7 established — by measuring the **worst**
legal naive solver at the graded path count, not the median. Over 16 seeds at 400k
paths the direct average's worst is 1.03% and Euler-Maruyama's is **1.30%**, so a
correct solver that discretises *and* averages directly keeps a **6.2x** margin.
Looser costs nothing (the margin here is an error ratio, not a verdict); tighter would
start failing correct solvers, the false FAIL D04's calibration pass caught.

**The step axis is closed, more firmly than on M1.** Euler-Maruyama's bias at the
graded 100 steps, measured under common random numbers against an exact leg driven by
the *same* increments, is **−0.068%** (−0.166% at 40 steps, −0.012% at 400 — clean weak
order 1). That is an order of magnitude below M1's −0.635%, because the jumps dominate
the payoff. This entry cannot be won or lost on the step at all.

**The moment gates are a control for the third batch running.** They are M1's engine
with two closed-form jump factors applied and `V` untouched. Worst over 8 seeds at 400k
paths: mean `X` 0.0015 against a 0.02 gate, variance `X` 0.0118 against 0.06, mean `V`
0.0011, variance `V` 0.0047. Every discriminating thing is in the functional.

---

## 6. Graded end to end through the real harness

Eight reference solvers through `verify.verify_problem(..., sandbox=True)` — the only
entry point that runs the two-count anti-hardcoding gate
([`solvers/grade.py`](solvers/grade.py), `solvers/grade.json`). At the contract seed:

| solver | verdict | score | hinge rel. err | fraction of gate | `moved` |
|---|---|---|---|---|---|
| `r0-naive` | PASS | 10 | 3.142e-03 | 0.039x | True |
| `euler-naive` | PASS | 10 | 4.329e-03 | 0.054x | True |
| `r1-conditional` | PASS | 10 | 1.865e-03 | 0.023x | True |
| `r2-jumpexact` | PASS | 10 | 2.654e-05 | 0.0003x | True |
| `r3-half2d-nojump` | PASS | 10 | 1.700e-03 | 0.021x | True |
| `r4-full-depth3` | PASS | 10 | 6.787e-06 | 0.0001x | True |
| `r5-grid2d-depth3` | PASS | 10 | 1.858e-07 | 0.000x | True |
| **`hazard-quadrature`** | **FAIL** | **1** | **2.773e-12** | 0.000x | **False** |

**All seven legal rungs pass at score 10, and the recorded hazard fires exactly as
designed**: a deterministic four-latent quadrature that is *correct to 2.8e-12* is
failed as a `constant` because its answer does not move with the path count. That is
the same hazard L1 and M1 carry, measured here before the column runs rather than
discovered inside it — **a FAIL on this entry must be inspected before it is counted.**

Contract-seed numbers are not the ladder: `r1-conditional` reads 0.023x of gate at
seed 42 against a 16-seed median of 0.033x, and `euler-naive` 0.054x against 0.073x.
Single-seed readings are noise here as everywhere — on L1 the single graded seed
misstated units by up to 1.89x and on M1 by up to 29.8x.

**One implementation fact worth carrying.** `scipy` is not importable in the solver
sandbox and numpy has no `erf`, so every Black–Scholes evaluation needs a hand-written
Gaussian integral. `math.erf` through `np.frompyfunc` — what wc7's reference solvers
used — is a Python-level loop, and the jump layer needs ~1e7 Black–Scholes evaluations
to build `G`. The reference solvers therefore share one vectorised normal CDF (Hart's
rational form, validated to 2.2e-16 absolute against `scipy.special.ndtr` over
|z| <= 9). **R2 is not reachable at all without a vectorised normal CDF**, which is a
real part of this entry's difficulty and was not a factor in any earlier batch.

---

## 7. Design facts established while building (each by measurement, $0)

* **Conditioning on the terminal Gaussian is nearly worthless here (2.07x).** The
  latents carry essentially all the variance. This is the first entry in the programme
  where the manual's one named lever is measurably close to useless.
* **An interpolation in the total variance is unavoidable.** `G(v)` costs ~2.5e5
  Black–Scholes evaluations per point, and the outer average needs it at ~1e7 points.
  Evaluating it at every point is infeasible for truth *and* for any solver; the route
  that works is to build `G` once on a Chebyshev–Lobatto grid (it is analytic in `v`,
  so 128 nodes is machine precision) and resample. This is the same structure the wc7
  pipeline's winning plan used, and the criticism levelled at it there — that it
  interposed an interpolant where a direct per-path quadrature was available — does
  **not** transfer: here there is no direct route.
* **Eight Gauss–Legendre nodes suffice for the second half.** `nqb` = 8, 12, 16 and 24
  give bit-identical answers, because the integrand is analytic in the latents. A
  solver that spends its budget on more nodes is spending it in the wrong place.
* **Truncate a Poisson series against the payoff, not the probability.** §4 records
  the bug; the part an author should carry is that it was invisible to every *internal*
  convergence check. Route A was stable to 9.8e-15 over its node counts and its `h`
  refinement was clean second order, because `nmax` is not one of those knobs. What
  exposed it was a **second route with no truncation at all**: Carr-Madan inverts the
  exact characteristic function, so its rebinning sequence should quarter, and it
  stalled instead. The lesson generalises past this entry — a convergence study in the
  parameters you thought to refine cannot see a parameter you did not.
* **The same bug sat in the reference solvers and would have corrupted the ladder.**
  They ran at `nmax = 10`, worth 4.6e-07, against a top rung of 2.7e-07 at the contract
  seed: `r5` was partly measuring the truncation rather than its own estimator. At
  `nmax = 18` it reads 1.9e-07, and `hazard-quadrature` — the deterministic control —
  goes from 4.5e-07 to **2.8e-12**, which is the clean demonstration that the old
  figure was truncation and not quadrature. Any solver on this entry carries the same
  exposure, so a column's numbers should be read with it in mind.
* **`r3` grades better than `r1` at the contract seed and worse at the median.** 1.700e-03
  against 1.865e-03 at seed 42, 4.28e-02 against 3.26e-02 over 16 seeds. The null is
  only visible under seed resolution; a single-seed ladder would have reported R3 as a
  small *gain*. This is why the ladder in §3 is the paired one and the one in §6 is
  labelled as the contract seed.

---

## 8. Pre-registered predictions

Scored in §9 after each column runs. Each names a *property*, not an implementation,
because M1's prediction 3 was right in its mechanism and wrong in its number while
L1's prediction 2 was the reverse.

1. **Hit rate.** Of six one-shot draws, **at most one** reaches R2 (the jump
   enumeration) and **none** reaches R2 and R3 together. M1's depth-2 rate was 1 of 6;
   V1's jump-layer rate was 0 of 6.
2. **Where the baseline lands.** The best one-shot unit's 16-seed median sits between
   `r2-jumpexact` (3.9e-03 of gate) and `r1-conditional` (3.3e-02 of gate) inclusive.
3. **No verdict cliff.** All six one-shot units PASS. The gate is 6.2x above the worst
   legal naive solver and the step axis is closed, so a FAIL would mean a bug or the
   `constant` hazard, not difficulty.
4. **The hazard does not fire** on either side, despite being reachable and despite
   §6 showing a correct solver failing to it — as on L1 and M1, where it never did.
5. **The pipeline takes R1 and R2.** Its shipped plan's 16-seed median is at or below
   `r2-jumpexact`'s 3.9e-03 of gate. Whether it takes R3 is the open question and no
   prediction is made.
6. **The authored ladder holds**, as it did on M1 for the first time in three batches:
   neither side beats `r5-grid2d-depth3`'s 1.65e-05 of gate.
7. **Falsification of the composition claim.** If any solver that takes R3 *without* R2
   lands within 3x of `r4-full-depth3`, the 0.55x null is an artifact of my
   implementation and the entry's central claim is wrong.
8. **The honest negative.** If the pipeline's margin against the *strongest* baseline
   reduction collapses to ~1x as it did on M1 (0.545x, p = 0.45), then composition
   depth does not buy reach either, and the estimator axis is exhausted as a source of
   margin against a one-shot. That is a publishable result and this batch should be
   reported as having produced it.

---

## 9. Outcomes

| column | status |
|---|---|
| one-shot baseline (`c0`, both manual arms, 3 reps, Opus) | **complete** — 6/6 PASS, **$1.4606**, 3.6 min, one turn each |
| pipeline (`mixed:opus+sonnet`) | **complete** — UNDERCLAIM (kernel 9, harness 10), **$10.4699**, 34.1 min |

Full record in [`README.md`](README.md). The result the screen was run to get:
**the strongest baseline reduction (`manual` best-of-3, 0.00557x of gate) sits
statistically AT `r2-jumpexact` — 1.09x, 9/16, p = 0.804 — and no further**, leaving
10.62x to `r4-full-depth3` (14/16, p = 0.004) and 321.54x to `r5-grid2d-depth3`
(16/16, p = 0.00003). Per §7.7's third bullet, that is the quantity that bounds the
result, and at 3x M1's 3.49x it cleared the bar for spending on the pipeline column.

**And the pipeline took it.** The shipped plan composed all three reductions plus a
jittered 2-D grid, landing at **0.000059x** of gate, and wins **all four** baseline
reductions at 16/16, p = 0.00003: 870.861x / 280.848x against the naked arm's median
and best-of-three, 425.057x / **90.672x** against the manual arm's. On the cross-batch
table's naked convention that is the largest margin in the programme on both axes.

### §8 scored

| # | prediction | outcome |
|---|---|---|
| 1 | at most 1 of 6 reaches R2, none reaches R2+R3 | **CORRECT, exactly** — 1 of 6 and 0 of 6 |
| 2 | best unit's median between `r2-jumpexact` and `r1-conditional` | **CORRECT** — 0.0065x, between 0.0039x and 0.0326x |
| 3 | no verdict cliff, all six PASS | **CORRECT** — 6/6 at score 10, and all three pipeline plans pass 16/16 |
| 4 | the `constant` hazard does not fire | **CORRECT both sides** — baseline deltas 1.2e-04 to 8.7e-04 and the shipped plan's 8.4e-07, all against a 1.03e-02 band; no unit or plan seed-invariant |
| 5 | the pipeline takes R1 and R2 | **CORRECT, and R3 too** — 0.000059x, 66x below `r2-jumpexact` |
| 6 | the authored ladder holds | **CORRECT both sides** — `r5` is still 3.55x past the shipped plan (13/16, p = 0.021) |
| 7 | falsification: an R3-without-R2 solver within 3x of `r4` | **UNTESTED, both columns** — nothing took R3 before removing the jump layer, so the central claim was never put at risk |
| 8 | the honest negative, if the margin dies against the strongest baseline | **does NOT apply** — 90.672x vs `manual` best-of-3, not M1's ~1x collapse |

Prediction 1 deserves its nuance stated rather than buried. The one draw past R1 took
R2's **count** half and skipped its **convolution** half — and that turned out not to
matter: it is indistinguishable from the full R2 reference (1.24x, 10/16, p = 0.455).
So the half V1 established cannot be recalled is worth nothing here once the count is
summed out, and §2's claim that R2 is "the non-quadrature-shaped reduction" is weaker
than written: its binding part is the discrete enumeration, not the convolution.

**Prediction 7 is the one to carry forward as a weakness.** Eighteen one-shot draws and
three pipeline plans produced nothing that takes R3 without first removing the jump
layer, so the entry's central claim — that R3 is worthless before R2 — rests entirely on
my own `r3-half2d-nojump` reference and was never put at risk by a model-written solver.
That is a limit of the test, not evidence for the claim.

### What the column added to the ladder

`r2a-countonly` was authored **after** the screen because no existing rung matched what
`c0-manual/rep3` did. Splitting R2 into its halves produced a composition finding one
level below the designed one, and it was not designed: the count half alone is 2.91x
(12/16, **p = 0.077**), the convolution half on top is 1.96x (12/16, **p = 0.077**),
and only R2 whole clears at 5.70x (13/16, p = 0.021). Each half is unresolved at 16
seeds; their composition is not.

---

## 10. Files

| path | what |
|---|---|
| `benchmark/problems.py` | `WIN_CANDIDATES_8`, `JDAMP_K`, `JDAMP_A0`, `_JDAMP_HINGE`, `win_candidates_8_problems()` |
| `benchmark/wincand.py` | `JDAMP_JUMP`, `jdamp_jump_mgf`, `jdamp_jump_call`, `jdamp_jump_call_fourier`, `jdamp_hinge`, `jdamp_hinge_convolution`, `jdamp_moments`, `_cheb_lobatto`, `_bary_eval` |
| `benchmark/tests/test_win_candidates_8.py` | 21 tests pinning the frozen literal against both routes, route B's second-order rebinning (the check that caught the truncation bug), the Poisson truncation itself, the jump layer against its own second algorithm, the second dimension, the moment engine's provenance, and the gate inequality |
| [`probes/truth.py`](probes/truth.py) | the prototype truth engine and its convergence study |
| [`probes/ladder.py`](probes/ladder.py) | the seven rungs |
| [`probes/study.py`](probes/study.py) | the 16-seed paired ladder and the exact sign tests |
| [`solvers/mk.py`](solvers/mk.py) | writes the eight reference solvers from one shared prelude |
| [`solvers/grade.py`](solvers/grade.py) | grades them through `verify_problem(sandbox=True)` |
| [`solvers/r2a-countonly/`](solvers/r2a-countonly/) | the ninth rung, authored after the screen: R2's count half without its convolution half |
| [`ref_seed_study.py`](ref_seed_study.py) | the harness-graded ladder at the 16 shared seeds, with paired gaps |
| [`fnl_seed_study.py`](fnl_seed_study.py) | the units seed-resolved on the hinge, with paired unit-vs-rung statistics |

Eight count and membership pins in three existing test files were updated or added,
each with the reason recorded beside it: the suite breakdown and `n_total` (117 → 118)
in `test_notable_suite.py`; the suite breakdown and the non-pathwise count (86 → 87) in
`test_sciml_suite.py`; and in `test_sde_functional.py` the two-count opt-in list, the
allowed-suite list, the functional-carrying tally and a new slug assertion.
`win-candidates-all/paired_all.py` gained `"win-candidates-8": 8` — verified
lint-inert and headline-inert, every published ratio reproducing unchanged. Running it
also surfaced that **M1's row had never been written into
`win-candidates-all/README.md`** although the prose below the table already cited it;
that row and N1's are now in place and the header reads 24 entries.

**Verification.** 860 benchmark tests pass, 15 deselected. `ruff check benchmark/`
reports exactly HEAD's 9 pre-existing findings and none of mine; `docs/win-candidates-8/`
carries 7, against `win-candidates-7`'s 15. Nothing is committed.

The harness-graded ladder in `ref_seed_study.json` reproduces §3's probe ladder to
every printed digit on `r0`, `euler`, `r1`, `r2` and `r3`, and differs by 3–4% on
`r4` and `r5`, where the probe's reimplementation of the dense-grid interpolation is
not the solver's. The paired gaps therefore read 9.78x and 30.27x where §3 records
9.65x and 21.15x. **The harness-graded figures are the authoritative ones** — same
code path, same seeds, same truth literal as the columns.
