# win-candidates-6: the continuous-latent entry, built

**Status: authored 2026-12-25. $0 spent — no model has run.** One entry, `L1`
`sde_vol_mixture_quarters`. Every number below is measured by a script in this
directory or by the harness itself, and the script is named at the point of use.

This batch answers the question [`../why-the-pipeline-wins.md`](../why-the-pipeline-wins.md)
§7.2 left open. Batch 5's margin came from a **discrete** latent: the Poisson count
is exactly summable, so enumerating it with exact weights removes that share of the
variance outright. Whether a **continuous** latent — nothing to enumerate, the law
that matters has to be built — carries the same margin was not in the record.

---

## 1. The finding that shaped the entry: stratification alone is capped

Two designs were measured and discarded before the shipped one, and the reason is
structural rather than a tuning failure. It is the most reusable thing in this
document.

**Stratifying a latent can only remove that latent's own share of the variance.**
Writing `share = Var(E[payoff | latent]) / Var(payoff)`, a perfect stratification of
the latent leaves `E[Var(payoff | latent)]`, so the error ratio is capped at
`1 / sqrt(1 - share)`. Measured exactly (`probes/discarded/cap_decomposition.py`, deterministic — no sampling):

| design | latent share | cap | ladder top actually measured |
|---|---|---|---|
| latent in the volatility, 3-date arithmetic average, `K` ATM | 13.5% | 1.08x | 1.08x |
| same, `K` deep | 89.7% | 3.12x | 3.04x |
| latent in the drift, residual diffusion shrunk | 47.9% | 1.39x | 1.33x |

So the ceiling is not 10x, it is **3x**, and pushing the share higher means shrinking
the residual until the problem degenerates into a one-dimensional integral. Both
designs reached their own cap: the mechanism worked, the mechanism is just small.

**What lifts the cap is removing the residual *analytically*, not stratifying it.**
That is the step batch 5 took and that the first two designs could not: V1 integrates
the Gaussian out in closed form given the jump sum, so the residual is *gone* rather
than reduced, and the remaining variance is all latent. It is also, read back, what
C2 did — its winning plan stratified `B^H(T)` and took the time average from the
**closed-form conditional expectation given `B^H(T)`**. The shipped design is built on
that property, deliberately.

This corrects a looseness in §7.2's phrasing, which treated "stratify a continuous
latent" as the lever. The lever is *stratify a latent whose residual is analytically
removable*; continuity is incidental to the size of the margin and matters only for
how the latent's law has to be obtained.

---

## 2. The shipped entry

`dX = mu X dt + sigma(t) X dW`, `X(0) = 1`, `mu = 0.03`, over `[0, 1]`. The
volatility is piecewise constant on the four quarters, taking `sigma = 0.10 + 0.50
theta_k` on the k-th, with `theta_1..theta_4` i.i.d. from the Kumaraswamy(2, 5) law
— density `10 th (1 - th^2)^4`, distribution function `1 - (1 - th^2)^5`. The second
state component is the integrated variance `V = integral sigma^2 dt`. The graded
functional is `hinge = E[(X(1) - 1.8)^+]`.

Four properties, each doing a job on the checklist in
[`../why-the-pipeline-wins.md`](../why-the-pipeline-wins.md) §5:

1. **Exactly samplable** (condition 1). One Gaussian per quarter, or a single
   Gaussian with total variance `V`. There is no bias axis to escape through and
   substepping buys a solver nothing.
2. **`X(T)` depends on the path only through `V`**, so conditioning on the latents
   gives Black-Scholes exactly — the residual is analytically removable, which is
   what §1 says the lever requires.
3. **The law of `V` is a four-fold convolution with no closed form** (condition 3) —
   the continuous counterpart of V1's Beta convolution. The quantity a solver has to
   stratify is one it must first *build*.
4. **Kumaraswamy and not Beta** only because its quantile is elementary, so
   stratifying the latent needs no special function the solver sandbox lacks
   (`scipy` is blocked there). The entry is meant to be hard in noticing the latent
   is worth stratifying, not in being able to.

---

## 3. The estimator ladder — 24 paired seeds, 400 000 paths

`probes/final.py ladder`. Paired: every estimator runs on the same seed, so each
ratio is a median of per-seed ratios and not a ratio of two medians.

| estimator | median | p90 | worst of 24 | vs `r0` | vs `r1` |
|---|---|---|---|---|---|
| `r0` direct payoff average | 0.8149% | 2.0082% | 2.6291% | 1.00x | — |
| `r1` + terminal Gaussian integrated out | 0.0541% | 0.1805% | 0.2483% | 13.54x | 1.00x |
| `r2` + latents Latin-hypercube stratified | 0.0162% | 0.0377% | 0.0523% | 55.72x | 2.22x |
| `r3` + `V`'s law built by convolution, stratified | 0.0006% | 0.0006% | 0.0006% | 1520.80x | **92.50x** |

Two readings matter.

**The first step is the one the manual names and it is worth 13.5x.**
`references/sde_manual.md` rule 0b is conditional Monte Carlo; re-verified 2026-12-25,
the manual has `conditional` 7 times and `control variate` 4, and **zero** occurrences
of `stratif`, `importance`, `tilt`, `sobol`, `quadrature`, `girsanov`, `likelihood
ratio` or `quasi-monte`. On V1 and V5 Opus wrote exactly that step and stopped, taking
2.20x of 35.7x and 3.04x of 18.4x. If it does the same here it lands at 0.054%.

**The margin above that step is 92.5x, and it is a lower bound.** `r3`'s error is
identical at median, p90 and worst — it is the bias of the 2^20 grid the convolution
was built on, not sampling noise, so a better builder goes lower. §8.3 of the analysis
document says to assume any reference ceiling is beatable by about an order of
magnitude; here that is visibly true of my own.

---

## 4. Truth, by routes that share no step

`probes/final.py truth`, and `wincand.volmix_hinge` / `volmix_hinge_convolution`.

| route | value | agreement |
|---|---|---|
| **A** product-rule Gauss-Legendre tensor over the four latents, Black-Scholes inner | `5.4655075565672e-03` | spread **3.6e-14** relative over node counts 40, 50, 60, 70, 80 |
| **C** FFT convolution of the one-segment law, then a 1-d Riemann sum | `5.4655075566060e-03` at `ng = 2^23` | **7.1e-12** relative to A, converging as O(h) |
| **D** 20 000 000-path conditional-MC sample | `5.4660023884e-03`, SE `9.5e-07` | A is **0.52 SE** away |

Route C is independent in *algorithm*, not merely in node placement: FFT convolution
plus a Riemann sum where A is a product quadrature rule. A fourth confirmation arrived
by accident — the `hazard-quadrature` solver in §7 recomputes the tensor inside the
sandbox and the harness grades it at **7.9e-16** relative to the frozen literal.

Moments converge to 1e-13 over node counts 200, 400 and 800, and a 20M sample agrees
to 4.3e-05 (`mean_X`), 6.0e-04 (`var_X`), 1.5e-05 (`mean_V`) and 4.7e-04 (`var_V`) —
each consistent with that sample's own error. `E[X(T)] = X0 e^{mu T}` exactly, because
the volatility is independent of the Brownian motion; `E[e^V]` is a one-dimensional
integral and *not* a closed form, because `s(theta)^2` is affine in `theta` and in
`theta^2` at once and no elementary MGF covers both.

---

## 5. The graded step, and why it is 0.01

Measured under **common random numbers** — the same latents and the same Brownian
increments drive the Euler recursion and the exact segment law, so the difference is
bias with almost no Monte-Carlo noise (`probes/bias_crn.py`; SE 0.04–0.12%):

| total steps | 40 | 80 | **100 (graded)** | 200 | 400 |
|---|---|---|---|---|---|
| hinge bias | −4.041% | −1.985% | **−1.536%** | −0.830% | −0.410% |

Clean weak order 1. The first measurement of this was made on 6 seeds *without* CRN
and read −1.228% at 80 steps against −2.284% at a later 16-seed run; both were noise
around the true −1.985%. **A discretisation bias measured without common random
numbers at these path counts is not measured.**

`dt = 0.01` rather than 0.04 for two reasons: the quarters have to be resolvable on
the graded grid (`0.25 / 0.01 = 25` steps each, and the verifier re-runs at
`min(dt, 0.04/T) = 0.01`, which is the step that actually has to divide 0.25), and
the bias falls as `1/steps`, so the finer step is what keeps a correct naive solver
clear of the gate.

---

## 6. Gate calibration

**`functional_tol = 0.08`**, matching V1. A solver that both discretises and averages
directly carries 1.54% of bias on top of a worst-of-24 sampling error of 2.63%, so it
lands near 4.2% and keeps a 1.9x margin. At 5% that margin is 1.2x and the entry would
begin failing correct solvers — the false FAIL that D04's calibration pass caught, and
the reason `test_win_candidates_6.py` pins the inequality rather than the prose.
**0 of 24 seeds fail at 4%, 5%, 6% or 8% on any of the four estimators**, which is the
point: the margin here is an error ratio, as C2's, V1's and V5's were, not a verdict
cliff. A 15–40x estimator margin cannot produce a FAIL anyway — 40x in error is 1600x
in paths, and 1600x the supplied count is 40 s of the 300 s budget.

**`mean_tol = 0.02`, `var_tol = 0.06`**, also V1's. These four gates are the *"the
bias axis is closed"* control: measured worst of 12 seeds for a direct exact sampler
is 0.065% (`mean_X`), 0.458% (`var_X`), 0.085% (`mean_V`) and 0.403% (`var_V`) — all
an order of magnitude inside, so a FAIL there reports a miscalibrated entry rather
than a hard one.

---

## 7. Graded end to end, through the real harness

`solvers/mk.py` writes five legal solvers and `solvers/grade.py` runs them through
`verify.verify_problem(..., sandbox=True)`, which is the only way to exercise
`_sde_functional_levels`' two-count gate — it re-solves at `num_paths // 4` inside the
verifier and no probe can reach it.

| solver | verdict | hinge / gate | moments / gate | two-count |
|---|---|---|---|---|
| `r0-naive` | pass, score 10 | 0.0723 | 0.0119 | moved, 0.0204 of band |
| `r1-conditional` | pass, score 10 | 0.0039 | 0.0119 | moved |
| `r2-lhs` | pass, score 10 | 0.0015 | 0.0429 | moved |
| `r3-strat-v` | pass, score 10 | **0.0001** | 0.0375 | moved, **2.3e-05 of band** |
| `euler-naive` | pass, **score 8** | 0.2018 | 0.0212 | moved |
| `hazard-quadrature` | **FAIL, score 1** | **7.9e-16** | 0.0119 | **did not move → `constant`** |

Three things this settles that no probe could.

**The stratified estimator is not mistaken for a constant.** This was the live risk:
`r3`'s value moves between 400 000 and 100 000 paths by 3.0e-08 against a band of
1.3e-03, so it clears the movement test while sitting 43 000x inside the consistency
test. The random offsets inside each stratum are what save it.

**The hazard is real, measured, and recorded rather than designed away.** The entry
reduces to a deterministic one-dimensional quadrature over `V`, exactly as V1 reduces
to its Fourier integral. A solver that takes that route is **correct to 7.9e-16 and is
failed** as a `constant`. That is a false FAIL of a right answer. It is stated in the
entry's `challenge`, the statement asks for Monte Carlo, and
`test_sde_functional.py`'s suite list now carries the reason. **Consequence for
reading a screen: a FAIL on this entry must be inspected before it is counted.** If
the baseline fails here it is far more likely to have been right than wrong.

**`euler-naive` scores 8, not 10,** while passing every gate. The accuracy comparison
the paired study makes is unaffected — it reduces errors, not scores — but a verdict
column on this entry should not be read as a competence column.

---

## 8. What is predicted, and what would falsify it

Pre-registered, so that the screen can contradict it.

1. **The one-shot stops at `r1`** — conditional MC, the manual's named lever — and
   lands near 0.054%, 0.7% of gate. This is what it did on V1 and V5.
2. **The pipeline reaches `r3` or a near relative** and lands below 0.002%, giving a
   paired ratio of 25x–90x against the baseline median. Falsified if its plan pool
   contains no plan that builds `V`'s law.
3. **Both sides pass every gate.** This entry cannot produce a verdict difference;
   see §6.
4. **The entry dies if the one-shot does the deterministic reduction.** Either it
   returns the quadrature value and is falsely failed (§7), or it stratifies on top of
   it and reaches machine precision, in which case best-of-3 is unreachable and the
   entry is C1-shaped. This is the single most likely way for the batch to die, and it
   is *more* likely here than on V1 because "the terminal value depends only on the
   total variance" is a standard observation about GBM whereas "the terminal law is a
   mixture over the Poisson count" is less so.
5. **The latent's CDF is stated, not withheld**, which tilts the entry *against* a
   pipeline win by making inverse-transform sampling, and so stratification, the
   obvious way to draw it. An unambiguous statement is worth more than a tilted
   experiment, and the tilt is in the conservative direction.

---

## 9. State

Authored into `benchmark/problems.py` (`WIN_CANDIDATES_6`, id `L1`),
`benchmark/wincand.py` (`volmix_hinge`, `volmix_hinge_convolution`, `volmix_v_law`,
`volmix_moments`), `benchmark/setup.py` (the suite), and
`benchmark/tests/test_win_candidates_6.py` (13 tests). Four count and membership pins
in three existing test files were updated with their reasons. **825 benchmark tests
pass**; `benchmark/` carries the same 9 pre-existing ruff findings as HEAD. Nothing
is committed.

Both columns and all three seed studies have since run; the results, and how they bear
on §8's predictions, are in [README.md](README.md). The entry is a **resolved win at
841.892x vs Opus's median and 205.993x vs its best of three**, both 16/16 at
p=0.00003 — the largest in the programme. Spend: **$14.9703** ($1.3005 one-shot +
$13.6698 pipeline); every seed study was $0.

### §8's predictions, scored against the column

| | prediction | outcome |
|---|---|---|
| 1 | the one-shot stops at `r1`, near 0.054% / 0.7% of gate | **confirmed**: paired 1.052x and 1.074x against `r1` (ties, 10/16 and 8/16); med3 0.0452% / 0.0424%, 0.57% / 0.53% of gate |
| 2 | the pipeline reaches `r3` or a near relative, for 25x–90x | **number right, mechanism wrong**: 841.892x vs Opus med3 and 205.993x vs best-of-3, both 16/16, p=0.00003 — but by an exact-rational polynomial control variate in `V`, not by building `V`'s law. It beats `r3` itself by 10.539x |
| 3 | both sides pass every gate | **confirmed on the baseline side**: 6/6 units `PASS` at score 10, and 16/16 study seeds for every unit |
| 4 | the entry dies if the one-shot does the deterministic reduction | **did not occur on either side**: 6 one-shot draws and 3 pipeline plans all sample; nothing is `seed_invariant`, and the shipped plan's two-count delta is 1.36e-08 against a 1.31e-03 band |
| 5 | the stated CDF tilts the entry against a pipeline win | **stands**: 1 of 6 units stratified the latents, reaching `r2` — so the tilt is real but did not carry a unit past the rung the manual names |

One thing §8 did not anticipate: the unit that stratified reproduces this file's own
`r2-lhs` reference to **3.2e-16 at all 16 seeds**. The rung is not just reachable by a
one-shot, it is exactly what a one-shot writes when it reaches.
