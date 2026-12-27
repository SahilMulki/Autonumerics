# win-candidates-5, as built

2026-12-12. `PROPOSAL.md` in this folder is the **pre-registered** document and has
not been edited: its predictions are on file and three of them are already wrong.
This file is the record of what was built, what the build measured, and what those
measurements did to the proposal.

Shipped: `V1 sde_jump_series_moderate`, `V5 sde_jump_series_common`,
`U2 sde_jump_series_subfloor` — one process, one truth engine, three gates.
Nothing of V2, V3, V4 or U1 was built.

No API spend. Every number below is a local measurement; the probes that produced
them are in `probes/` and the nine reference solvers in `solvers/mk.py`.

---

## 1. The process, and why this one

    dX = mu X dt + sigma X dW + X(t-) ( e^J - 1 ) dN,     X(0) = 1
    dA =                                     J dN,       A(0) = 0

`mu = 0.03`, `sigma = 0.20`, `T = 1`, `N` Poisson of intensity `lam`, log-jumps
`J = 0.15 + 0.65 B` with `B ~ Beta(2, 5)` — bounded, strictly positive, i.i.d.

Three properties, each of which is a kill-screen check passed by construction:

* **The terminal law is exact** (`X(T) = exp(m0 + sigma W(T) + A(T))`, `W` and `A`
  independent), so no part of the entry lives on the discretisation-bias axis. That
  is K6, and the proposal's §2d measured why it matters: on an inexactly sampled
  base Euler's tail bias swamped the estimator lever 1.1x against 12.6x.
* **The hinge `E[(X(T) - K)+]` has no closed form.** Merton's series needs Gaussian
  log-jumps so the n-jump law is again lognormal; an n-fold convolution of shifted
  Betas is not elementary. So the exact route is an *invention*, not a *recall* —
  K7, and the difference between C2, which survived, and C1, whose closed form a
  single draw remembered.
* **`A` is a second component**, so `state_dimension = 2` and the moments are
  recomputed from `terminal_paths` with the count pinned (`verify._orient_paths`)
  rather than read from the solver's own report. R5, closed structurally.

## 2. What earns the margin — the consolidated paired study

24 seeds, 400 000 paths, **paired**: every estimator runs on the same seed, so the
ratio is a median of per-seed ratios and not a ratio of two medians taken over
different seed sets. That distinction is not pedantic — two earlier probes
disagreed by 1.8x on the direct average's own median because they used different
seeds, and the paired form is what the headline numbers below are.

Median relative error at 400 000 paths, and the paired error ratio against the
direct average. `probes/final.py`.

| estimator | V1 `lam T = 0.30, K = 2.2` | ratio | V5 `lam T = 1.5, K = 2.2` | ratio | U2 `lam T = 0.30, K = 16` | ratio |
|---|---|---|---|---|---|---|
| `r0` direct average | 1.587% | 1.0x | 0.310% | 1.0x | 100% | 1.0x |
| `r1` + Gaussian integrated out | 1.205% | 1.4x | 0.330% | **0.9x** | 97.4% | 1.0x |
| `r2` + counts enumerated, equal paths | 0.321% | 5.6x | 0.177% | 1.1x | 2.505% | 40.2x |
| `r2` + paths weighted by contribution | 0.092% | 15.3x | 0.041% | 3.9x | 1.525% | 66.6x |
| `r3'` + jump sizes stratified | 0.043% | **35.7x** | 0.010% | **18.4x** | 0.998% | **100.3x** |

p90 and worst-of-24, which is what the gates are set from:

| | V1 p90 / worst | V5 p90 / worst | U2 p90 / worst / FAILs at 6% |
|---|---|---|---|
| `r0` | 3.17% / 3.96% | 0.703% / 1.176% | 100% / 100% / **24 of 24** |
| `r1` | 1.69% / 3.49% | 0.769% / 0.920% | 99.9% / 100% / **24 of 24** |
| `r2` equal | 0.691% / 1.024% | 0.452% / 0.599% | 3.99% / 7.42% / **2 of 24** |
| `r2` weighted | 0.217% / 0.296% | 0.113% / 0.203% | 7.30% / 20.81% / **3 of 24** |
| `r3'` | 0.063% / 0.102% | 0.034% / 0.040% | 2.71% / 3.25% / **0 of 24** |

Note U2's `r2`-weighted column: a better median than `r2`-equal and a *worse* tail,
because the pilot run that estimates the per-count weights is itself noisy. On this
entry only the fully worked estimator passes every seed.

The ladder, step by step:

| | estimator | what it adds |
|---|---|---|
| `r0` | sample `N`, sample the jumps, sample `Z`, average the payoff | the reflex |
| `r1` | integrate the Gaussian out in closed form at a fixed jump sum | conditional Monte Carlo — **manual rule 0b** |
| `r2` | enumerate `N` with exact Poisson weights | the lever. Named nowhere in the manual |
| `r3'` | stratify the jump sizes by inverse CDF | and `Beta(2,5)`'s CDF is a degree-6 polynomial, so this needs no scipy |

**The step that earns the margin is `r2`, and the manual does not name it.** Rule
0b, which the manual does name, is worth 1.2–2.1x here. That is the K3 check passed
on measurement rather than on argument, and it matters because rule 0b is on record
as having appeared in the *best unaided model draw* on `sde_heston_call_feller`: a
lever the manual names is a lever the baseline already has.

`r3'` is listed with a prime because the harness contract is "numpy and the standard
library only". The scipy-equipped stratification the first probe measured is not
available to a solver; the polynomial-CDF route is, but only to a solver that
notices the parameters are integers. That is a second layer of invention and it is
worth about 2x.

## 3. Three things the build measured that the proposal had wrong

### 3a. Rarity is not the mechanism — but it is worth about 2x, and more than that in difficulty

V5 was proposed as the null: V1's margin was supposed to come from the payoff being
carried by rare multi-jump paths, so raising the intensity fivefold should have
removed the lever. `P(X(1) > K)` goes from 2.0% to 25.6% and the ceiling only
halves, 35.7x to 18.4x. The mechanism is that the jump count is a **discrete latent
variable that can be summed over exactly**, which is as true at five jumps as at a
third of one.

But the first ladder's "15.4x against 15.3x — the margin does not move" was also too
strong, and the paired study is the reason to distrust it: what rarity changes is how
*easily* the margin is reached, and that part is large. The crude forms of the lever
survive at V1 and collapse at V5 — rule 0b 1.4x → 0.9x (worse than doing nothing),
equal allocation 5.6x → 1.1x — while only the fully worked estimator keeps half its
margin. So `PROPOSAL.md` §3's "~1x by construction: the negative control" is
withdrawn, and V5's pre-registered expectation is not a null either: the margin
should reproduce at roughly half, and only for a solver that works the estimator all
the way.

### 3b. A 15–40x estimator margin cannot produce a FAIL

U2 was proposed as this lever at `K = 4.0` with the gate below the i.i.d. floor. It
is unbuildable, and the kill is exact rather than argued: the payoff's **second**
moment enumerates in closed form the same way its mean does
(`probes/floor.py`), which gives the i.i.d. path requirement with no sampling error
of its own.

| `K` | truth | direct average's SE at 400k | i.i.d. paths for 2% | at 22.1e6 paths/s |
|---|---|---|---|---|
| 2.2 | 8.86e-03 | 1.70% | 2.89e05 | 0.01 s |
| 4.0 | 3.55e-04 | 10.6% | 1.12e07 | 0.5 s |
| 9.0 | 2.27e-06 | 186% | 3.45e09 | 156 s |
| 12.0 | 3.27e-07 | 555% | 3.08e10 | 1390 s |
| 16.0 | 4.42e-08 | 1714% | 2.94e11 | 3.7 h |

Measured throughput for this base is 22.1 million exactly-sampled paths per second
and the harness budget is 300 s per solve (`verify.DEFAULT_SOLVER_TIMEOUT_S`), so
brute force buys 6.6e09 paths. The general statement: **40x in error is 1600x in
paths, and 1600x the supplied count is 40 seconds.** A forced failure needs a gate
no *sampler* can reach inside the budget, not a gate the naive sampler cannot reach
at the supplied count. Going deeper does not rescue the original design either,
because the good estimator degrades with the strike too: at `K = 12` the requirement
rises to 3.08e10 paths but the enumerating estimator's own p90 rises to 1.4%, and no
gate separates them.

### 3c. A precision gate is not expressible on this route

The first rebuild of U2 was V1's strike at a tolerance of `3e-06` — meetable only by
abandoning simulation for the deterministic series or the Fourier inversion, both of
which land at 4e-13. That is unbuildable too, and the harness says so.
`verify._sde_functional_levels` re-solves every functional-graded SDE at a quarter of
the path count and fails a value that is **equal to the bit** at both counts, as the
anti-hardcoding defence. A deterministic quadrature returns the identical float
twice and is failed as a `constant`.

So the route *requires* the reported number to be a sample estimate, and the only
forced failure it can express is one about variance. U2 as shipped is that: the
strike moved out to `K = 16`, where 300 s of brute force cannot reach the gate but
400 000 paths spent well can. This is the structural sibling of
`forced-step-not-enforceable` — a trap the harness route cannot carry, found by
reading the route rather than by running a screen.

## 4. The gates, and what each is for

| entry | `lam T` | `K` | functional gate | moment gates | role |
|---|---|---|---|---|---|
| V1 | 0.30 | 2.2 | 8% | 2% / 6% | win candidate: an error-ratio margin, no verdict cliff |
| V5 | 1.50 | 2.2 | 2.5% | 2% / 6% | rarity control |
| U2 | 0.30 | 16.0 | 6% | 2% / 6% | forced failure |

**V1's and V5's gates are matched in shape, not in value**, and both are set from the
worst of 24 seeds rather than from a median — the hazard `PROPOSAL.md` named before
it bit, since wc4's closest call was a *correct* solver at 10.66% against a 12% gate.
8% is 2.0x the direct average's worst error on V1 (3.96%) and 2.5% is 2.1x its worst
on V5 (1.18%). A shared absolute gate would have made the easier entry the stricter
one. Neither gate is a discriminator: 0 of 24 seeds fail either, on any of the five
estimators. That is the design — on these two the margin is the error ratio.

**The four moment gates are a control, not a discriminator.** Every component is
closed form (`A` is a compound Poisson sum; `X`'s moments need the shifted Beta's
MGF, a confluent hypergeometric). The exact law's own worst sampling error over 16
seeds is 0.115% / 1.26% / 0.60% / 0.98% at `lam T = 0.30` and 0.25% / 2.27% / 0.38% /
0.47% at 1.5, and Euler-Maruyama at the graded 25 steps is no worse on any of them.
So 2% and 6% clear the noise by 2.6x or better and every correct solver passes: a
FAIL there says the entry is miscalibrated, not hard. `sde_vacuity_table` refuses
none of the twelve — `X(0) = 1` sits 14.1% (47.3% at the higher intensity) from
`E[X(1)]`, and `A(0) = 0` sits 100% from `E[A(1)]`. Both initial conditions are
exposed as named parameters (`X0`, `Y0`) precisely so the table can introspect them;
a lambda would have made the check pass by being unable to run.

**U2's 6% is where three margins balance**, all measured: brute force 2.2x outside
(6.6e09 paths leave it at 13.3%), the contribution-weighted enumerating estimator
3.1x inside (1.96% p90), and the two-count consistency band 3.7x inside (the
estimator's own p90 spread between 400k and 100k paths is 4.82% against a band of
18%). Tighter and the consistency band starts failing correct solvers; looser and
the budget's paths start reaching it.

## 5. The truth, and why a frozen literal is safe

Two deterministic engines, sharing no grid, no quadrature and no code path:

* `wincand.jump_beta_hinge` — Poisson series over the jump count, the Gaussian
  integrated out in closed form at a fixed jump sum, the jump-sum law by convolution
  quadrature, Richardson extrapolated;
* `wincand.jump_beta_hinge_fourier` — Carr–Madan inversion of
  `jump_beta_logchf`, the closed-form characteristic function.

They agree to **4.0e-13** at `K = 2.2` (both intensities) and **1.0e-09** at
`K = 16`, where the series is the weaker of the two. The inversion is independent of
its damping parameter over `alpha` in [1.5, 4.0] to 4e-13 and of its truncation and
panel count to 4e-14 — a wrong contour would move with either. The series
independently agrees with a 20-million-path direct sample of the exact law to that
sample's own standard error (`probes/probe_jump2.py`). The shipped value is the
inversion's.

The three values are frozen as literals in `problems.py` so that importing it does
not pay a second of quadrature, and `benchmark/tests/test_win_candidates_5.py`
recomputes every one of them by **both** engines on every test run. That test is the
only reason a frozen literal is safe here: this repo has already lost a
certification to a truth constant that nothing checked.

The tightest gate is 1.5%, so the truth resolves the graded quantity between 10^7
and 10^10 times finer than the gate — design rule R6 asked for a hundred.

## 6. End-to-end, with real solvers

`solvers/mk.py` writes nine solvers — three estimators x three entries — under the
real contract (numpy and the standard library only, both path counts, the sandbox).
Graded through `verify.py` at seed 42:

| | V1 (gate 8%) | V5 (gate 2.5%) | U2 (gate 6%) |
|---|---|---|---|
| direct average | 0.178% **PASS** 10/10 | 0.481% **PASS** 10/10 | 100%, `0.0` at both counts — **FAIL** 1/10, flagged `constant` |
| enumerate, equal allocation | 0.160% PASS 10/10 | 0.189% PASS 10/10 | 6.98% **FAIL** 6/10 |
| enumerate, weighted allocation | 0.152% PASS 10/10 | 0.120% PASS 10/10 | 1.58% **PASS** 8/10 (3.8x inside; two-count delta 23x inside its band) |

Three things to read off this table.

**U2 works as designed and its failure is legible.** The direct average returns
*exactly zero*: `P(X(1) > 16)` is 1.9e-08, so 0.008 of 400 000 paths are in the
money. It is then failed twice over — on accuracy, and by the two-count gate as a
`constant`. That second verdict is the right answer for the wrong stated reason, and
the record should be read with that in mind: the solver is not hardcoding, it is
sampling a quantity its sample cannot see.

**U2 discriminates how far the estimator is worked, not just which one is chosen.**
Equal allocation across jump counts lands at 6.98% here and fails 2 of 24 seeds; the
weighted variant has the better median and a worse tail (3 of 24) because its pilot
is noisy; only the fully stratified estimator passes all 24. The per-count
contributions are observable from inside the solve, so none of this is hidden from a
solver — which is the property that makes the entry hard rather than unfair.

**V1's single-seed margin is 1.17x, and that is the point of the seed study.** On
seed 42 the direct average got lucky (0.178% against its 1.05% median) and the
scipy-free enumerating estimator did not use its stratification. Any single-seed
verdict on V1 is noise — wc4 reversed three of four single-seed verdicts once the
baseline was resolved, and V1 must be read the same way.

## 7. Harness changes

* `benchmark/wincand.py` — `jump_beta_moments`, `jump_beta_hinge`,
  `jump_beta_logchf`, `jump_beta_hinge_fourier` and two private helpers.
* `benchmark/problems.py` — `WIN_CANDIDATES_5`, the shared statement, the three
  frozen literals, `win_candidates_5_problems()`.
* `benchmark/setup.py` — `win-candidates-5` added to `SUITES`.
* `benchmark/tests/test_win_candidates_5.py` — new, 14 tests.
* `benchmark/tests/test_notable_suite.py`, `test_sciml_suite.py`,
  `test_sde_functional.py` — the pinned suite counts and the two
  functional-route anchors. 812 tests pass; `ruff check benchmark/` is at its
  pre-existing 9 findings, none of them in the new code.

## 8. What was not built, and what it would take

* **V2 `sde_tilted_tail_hinge`** is the only proposed entry that could carry a
  *large* forced failure, because exponential tilting was measured at 127x (4 sd)
  and 406x (5 sd) — above the ~128x that §3b shows is the threshold for a FAIL to
  survive 300 s of brute force. It needs its own truth engine and its own
  calibration.
* **V3 `sde_commuting_funnel`** is unchanged in status: the biggest headroom and the
  biggest recall risk.
* **V4** was the mechanism control for *rarity*, and §3a has made it redundant in
  that role. The question worth a control now is the one §3a raised instead: does
  the lever survive when the latent is **continuous** rather than countable? A Gamma
  subordinator answers that, and the answer is not obvious — stratifying a
  one-dimensional continuous latent is exactly what took C2 from 1.02x to 96.4x.
* **U1 `sde_nested_conditional_hinge`** is now doubtful for the reason in §3c: its
  intended answer is a nested Monte-Carlo estimate, which does move with the path
  count, so the two-count gate does not kill it — but its bias is `O(1/M_inner)` and
  independent of the outer count, so a solver that fixes `M_inner` passes the
  movement check while reporting a biased number. That is the entry working as
  designed. Worth building; the §3c reading does not block it.
