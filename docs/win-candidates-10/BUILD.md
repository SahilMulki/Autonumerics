# P1 — the multi-layer entry (batch 10), authored 2026-12-27

`sde_shock_cascade_call`, suite `win-candidates-10`. Built at **$0**: no model calls.
Both columns are **unrun**.

---

## 1. Why this entry, and why now

`docs/why-the-pipeline-wins.md` §7 lists five construction families. Four are built
(7.2 → L1, 7.6 → M1, 7.7 → N1, 7.10 → O1) and four are not (7.1, 7.3, 7.4, 7.5). Of
the unbuilt four, **7.4 is the only one never proposed in any earlier batch** — 7.1 and
7.3 were put forward as P3 and P4 after batch 9, 7.5 is pre-declared as a gate-crossing
result that will not beat best-of-3, and 7.4 has carried the line *"speculative; nothing
measured"* since the file was written.

It is also where §9 points after batch 9. Four shape properties have now been tested and
three proved one-shot reachable:

| property | entry | verdict |
|---|---|---|
| rarity of the latent | wc5 | not the mechanism — 35.7x at λT=0.3, 18.4x at λT=1.5 |
| continuity of the latent | L1 | reachable; the lever was an analytically removable residual |
| dimension of the conditional | M1 | reachable — 1 of 6 draws integrated the second latent out |
| atomicity of the latent | O1 | reachable — 2 of 6 draws collapsed the 253-atom lattice |
| **composition depth** | N1 | **90.7x against the manual best-of-three; still standing** |

§7.4 asks for the direct escalation: *"an entry needing four or five independent
reductions — each worth little alone, multiplicative together — tests composition depth
rather than knowledge of any one technique."*

---

## 2. The construction

Five **independent mean-one multiplicative shocks** multiply the terminal value, and
their accumulated log-sum `C` is also the trigger:

    dX = mu X dt + sigma X dW,  X(0) = 1,  mu = 0.03,  sigma = 0.20 (constant)
    X(t_k +) = X(t_k -) * Y_k,  Y_k = exp(a_k Z_k) / E[exp(a_k Z_k)]
    C = log Y_1 + ... + log Y_5
    hinge = E[ 1{C(1) >= 1.20} (X(1) - 1.15)^+ ]

| shock | law | amplitude | relative variance | exact technique |
|---|---|---|---|---|
| `lat` | 24-atom integer lattice, `w_j = 3 + (j^3 mod 29)` | 0.25 | **2.0048** | finite weighted sum; no quadrature rule applies |
| `poi` | Poisson count, λ = 2.6 | 0.50 | **1.9867** | infinite series, truncated against the payoff |
| `ih` | `U_1 + U_2 + U_3` | 2.40 | **1.9825** | exact piecewise-polynomial density |
| `nrm` | standard normal | 1.05 | **2.0117** | exact normal integral with a cut |
| `res` | `U_4`, a single uniform | 0.49 | **0.0199** | the residual the deepest legal estimator samples |

Each law is different, so **each reduction is a different technique** and any subset may
be taken in any order. Conditional on all five, the terminal law is lognormal and the
trigger is known, so the conditional expectation is Black–Scholes exactly — that is R1,
the one lever `references/sde_manual.md` names.

**The log price is the first state component on purpose.** `X` itself has kurtosis of
order 1e15 here — five shocks each with relative variance 2 — so its sample variance
would not converge at a million paths and the moment gate would **fail correct
solutions**. `log X` and `C` both have kurtosis 2.6 and a sample-variance relative
standard error of 1.3e-03, so the two moment gates stay the closed-form control they are
everywhere else in this programme.

---

## 3. Reference value, and how it is verified

**`6.9483668177723630e-01`**, frozen 2026-12-27.

**Route A** (`wincand.cascade_hinge`). Three of the five shocks carry no quadrature error
at all: the lattice is an exact rational (24 integer weights), the Poisson a series
bounded against the payoff, and the two uniform shocks have an exact piecewise-**cubic**
density — a weighted sum of four uniforms is *written down*, not convolved. The remaining
two integrals are Gauss–Legendre on pieces split at the density's eight knots and at the
threshold's own cut.

The normal shock is what makes route A cheap: convolving it in leaves the outer integrand
analytic *between* knots, so the threshold contributes no kink in the uniform variable
and the outer rule keeps spectral convergence.

| check | result |
|---|---|
| stability over node counts 20 / 28 / 36 / 48 | **7e-15** relative |
| stability over Poisson truncation `n_poi` = 30 / 36 / 44 / 56 | **identical to 1e-16** |
| route B (grid), successive-difference ratios | **4.06, 3.88, 4.26** (second order) |
| route B Richardson vs route A | **+6.3e-09** |
| 8,000,000-path exact-in-law Monte Carlo | **z = +0.070** |
| exact uniform density vs an independent FFT convolution | **1e-11** in the bulk, 1e-9 at the extremes |
| closed-form moments vs the same sample | 4e-04 on both components (sampling noise) |

**The Poisson truncation is bounded against the payoff, not the probability.** With
`E[(X-K)^+] <= E[X] = e^{mu T}` and every other shock of mean one, the tail is below
`e^{mu T} P(Poisson(lam e^{a_poi}) > n_poi)` = **4e-28** at `n_poi = 44`. That is N1's
lesson: a probability-only bound at the same cut says nothing about the tail's *value*,
and N1's first frozen literal was wrong at 3.7e-09 because of it.

**Route B needed two fixes before it would extrapolate**, and both are recorded because
an author will hit them again:

1. *Snapping the atoms to the grid* leaves an erratic O(dx) term. Fixed by requiring `dx`
   to divide 0.25, so `a_lat j + a_poi n` lands on the grid **exactly** and the only error
   left is the continuous rebinning. (`cascade_hinge_grid` now raises on a spacing the
   atoms miss.)
2. *Taking whole bins at the threshold* leaves another O(dx) term whose **sign flips** as
   `dx` halves — successive-difference ratios near **−2**, the signature of a threshold
   landing at a different place inside its bin. Fixed by resolving the straddling bin.

---

## 4. The estimator ladder — harness-graded, 16 shared seeds

Twelve reference rungs under `solvers/`, graded through `runner.run_solver` +
`verify._functional_errs` at `verify.seed_study_seeds()` by `ref_seed_study.py`. Gate
0.12.

| rung | median rel. err | ×gate | p10 | p90 |
|---|---|---|---|---|
| `euler-naive` | 6.7856e-03 | 0.0565 | 2.1194e-03 | 1.5470e-02 |
| `r0-naive` | 7.2383e-03 | 0.0603 | 2.5168e-03 | 1.7001e-02 |
| `r1-conditional` | 7.6708e-03 | 0.0639 | 9.4032e-04 | 1.5988e-02 |
| `r2-lattice` | 4.9766e-03 | 0.0415 | 1.9625e-03 | 7.2896e-03 |
| `r3-poisson` | 4.0008e-03 | 0.0333 | 8.1253e-04 | 1.0323e-02 |
| `r4-uniforms` | 6.4983e-03 | 0.0542 | 1.6004e-03 | 1.1123e-02 |
| `r5-normal` | 3.5383e-03 | 0.0295 | 9.8176e-04 | 9.6359e-03 |
| `cv-poly` | 1.8086e-03 | 0.0151 | 6.7263e-04 | 6.4125e-03 |
| `r6-two` | 2.3665e-03 | 0.0197 | 9.9310e-04 | 4.1710e-03 |
| `r7-three` | 1.8017e-03 | 0.0150 | 4.0711e-04 | 2.7063e-03 |
| **`r8-four`** | **9.3983e-05** | **0.00078** | 1.4578e-05 | 2.8971e-04 |
| `hazard-quadrature` | 1.7329e-06 | 0.000014 | — | **seed-invariant** |

Paired reductions (geometric mean of per-seed ratios, exact two-sided sign test):

| reduction | gain | wins | p | verdict |
|---|---|---|---|---|
| condition on the five shocks (`r1` over `r0`) | 1.386x | 10/16 | 0.455 | unresolved |
| **the lattice ALONE** | **1.225x** | 9/16 | **0.804** | **unresolved** |
| **the Poisson ALONE** | **1.349x** | 10/16 | **0.455** | **unresolved** |
| **the uniform shock ALONE** | **0.901x** | 8/16 | **1.000** | **literally nothing** |
| **the normal ALONE** | **1.384x** | 11/16 | **0.210** | **unresolved** |
| the polynomial control variate alone | 2.529x | 13/16 | **0.021** | resolved |
| two layers | 2.157x | 11/16 | 0.210 | unresolved |
| three layers | 4.831x | 14/16 | **0.004** | resolved |
| **all four layers** | **65.773x** | **16/16** | **0.00003** | **resolved** |
| the final step, three → four | 13.614x | 15/16 | 0.0005 | resolved |
| **the composition over the bypass** | **26.010x** | **16/16** | **0.00003** | **resolved** |

**Not one of the four layers is resolved on its own, and all four together are 65.8x at
16/16.** That is the purest statement of §7.4 in the corpus.

### 4.1 §7.4's premise is wrong, and in the entry's favour

The four layers are **not multiplicative**. The product of their individual gains is
`1.225 × 1.349 × 0.901 × 1.384 = 2.06`; the composition is **65.8**, which is **32x more
than multiplicative**. The gain is not shared out along the ladder — it is concentrated
in *arriving at the residual floor*. The layers are **all-or-nothing** rather than
multiplicative, which is a stronger statement of composition depth than §7.4 asked for,
and it is the reason the final step alone is worth 13.6x.

### 4.2 The probe overstated every single-layer gain by about 2x

`probes/lock.py` is a standalone grid reimplementation at 16 seeds of its own. It agrees
in direction and disagrees on five rungs:

| reduction | probe | harness |
|---|---|---|
| the lattice alone | 2.50x (12/16, p = 0.077) | **1.225x (9/16, p = 0.804)** |
| the Poisson alone | 2.55x (14/16, p = 0.004) **resolved** | **1.349x (10/16, p = 0.455)** |
| the uniforms alone | 2.52x (15/16, p = 0.0005) **resolved** | **0.901x (8/16, p = 1.000)** |
| the normal alone | 1.66x (13/16, p = 0.021) **resolved** | **1.384x (11/16, p = 0.210)** |
| the control variate alone | 1.81x | **2.529x (13/16, p = 0.021)** |
| all four layers | 57.70x | **65.773x** |

The probe resolved **three** verdicts the harness withdraws. This is wc9's lesson
(*"publish only harness-graded ladders"*) firing a second time — applied this time
**before** anything was written down rather than after: the registry text was written
from the probe and corrected to these figures in the same session.

### 4.3 Three rungs written AFTER the screen — and the ceiling was not the ceiling

`c0-manual/rep3` composed something this ladder did not contain. It removes the lattice,
the Poisson **and the normal** — swapping the idiosyncratic uniform for the normal
relative to `r7-three` — and then regresses out an **exponential** control variate in
what is still sampled, supplying `E[e^{theta s}]` in closed form through the uniform mgf
at three tilts. `cv-poly` tests that mechanism only in the **bypass** position. Batch 8
set the precedent (`r2a-countonly`, written after its screen for the same reason): a
ladder must contain the rung the solvers actually hit, or the comparison is to a
reference nobody reached. Three rungs added, $0, compute only:

| rung | median rel. err | × gate | max/min over 16 seeds |
|---|---|---|---|
| `r9-three-nrm` | 1.4254e-03 | 0.01188 | 3.5 |
| `r10-three-nrm-cv` | 1.4152e-05 | 0.000118 | 63.8 |
| **`r11-four-cv`** | **1.0839e-07** | **0.0000009** | **1.02** |

| reduction | gain | wins | p |
|---|---|---|---|
| `r9-three-nrm` over `r1-conditional` | 5.136x | 12/16 | 0.077 |
| **the layer SWAP (`r9-three-nrm` over `r7-three`)** | **1.063x** | 9/16 | **0.804 — free** |
| **the exponential CV after three layers** | **106.650x** | 15/16 | 0.0005 |
| `r10-three-nrm-cv` over `r8-four` | 8.327x | 14/16 | 0.004 |
| **`r11-four-cv` over `r8-four`** | **642.209x** | **16/16** | **0.00003** |
| `r11-four-cv` over `cv-poly` | 16704.150x | 16/16 | 0.00003 |

**Three things follow, and two of them cost the entry a published claim.**

**The swap is free.** Removing the normal instead of the idiosyncratic uniform is worth
1.063x (9/16, p = 0.804). So `rep3`'s advantage was never its choice of layers — it was
the control variate, and the ladder as published could not have told the two apart.

**The same mechanism is worth 2.529x alone and 106.650x after three layers — a 42x
amplification.** That is O1's regularisation finding in a much stronger form, and it
inverts section 5: the threshold does hold the bypass to 2.5x, but holding the *bypass*
is not holding the mechanism. Composed with the removals, the control variate is the
single largest lever in the entry, larger than all four layers together.

**`r11-four-cv` is a quadrature floor, not a Monte Carlo error.** Its spread across the 16
seeds is **max/min = 1.02**, where every genuine Monte Carlo rung on this ladder spans
3.5x to 412x. An exponential control variate whose moments are known exactly has no
variance share to leave behind, so it drives the sampling error below the quadrature
error in `g` and the estimator becomes effectively deterministic. It passes the two-count
`constant` gate only because that negligible residual is nonzero. **So the gate is now
the only thing separating a legal estimator from `hazard-quadrature`** — and the legal
one is 16x the more accurate of the two. That is a warning about this entry, recorded
rather than hidden, and it is the sharpest form of the section 8 hazard.

---

## 5. The threshold is load-bearing — and the defence is partial

§7.10 established the obstruction that kills this family of entries: **a polynomial
control variate needs only `E[e^{m C}]`, which factors over independent shocks, so it
never needs the law of their sum.** On O1's two discarded smooth designs it earned
**10,041x** and **244,299x**.

The defence here is a threshold placed where the conditional value is **large**:

| cstar | P(trigger) | hinge | step / hinge | naive rel. err |
|---|---|---|---|---|
| 0.00 | 0.1330 | 7.5524e-01 | **0.053** | 6.29e-03 |
| 0.60 | 0.0862 | 7.4166e-01 | 0.982 | 6.26e-03 |
| 0.90 | 0.0676 | 7.2254e-01 | 1.916 | 6.37e-03 |
| **1.20** | **0.0520** | **6.9484e-01** | **3.269** | **6.77e-03** |
| 1.50 | 0.0395 | 6.5919e-01 | 5.261 | 7.15e-03 |

Moving the trigger from 0 to 1.20 raises the step from 0.05 hinges to **3.27** and costs
**7%** on the baseline's error and 8% on the hinge. The defence is close to free.

**But it is partial, and the harness says so.** The control variate alone earns
**2.529x** — *more than any of the four designed layers earns alone*, and the only single
move on the ladder the sign test resolves. A bypass that earns 2.5x and stops is a
different thing from one that earns 10,041x, and only the second kind kills an entry.

**And "it cannot go further" is WITHDRAWN — §4.3 falsifies it.** This paragraph originally
read *"What the threshold buys is that it cannot go further: the composition beats it by
26.010x."* The composition does beat the **bypass** by 26.010x (16/16); what the threshold
does not do is stop the **mechanism**. Composed with three removals the same control
variate is worth **106.650x**, and `r11-four-cv` beats `r8-four` by **642.209x**. The
threshold blunts a control variate in the bypass position and nowhere else — a distinction
invisible on the ladder as published, because `cv-poly` was its only control-variate rung.

---

## 6. A quantitative cap on §7.4 — the result most worth reusing, CORRECTED

Multiplicative composition needs each layer to carry O(1) relative variance. So the naive
estimator's relative error is `sqrt(prod(1+v_k)/N) * CV_payoff` while the deepest
*removal* estimator's is `sqrt(w/N) * CV_payoff` for the residual's relative variance `w`,
and

    removal gain = sqrt(prod(1+v_k) / w).

**That half is right and it is now checked against the harness.** With the measured
`v = (2.0048, 1.9867, 1.9825, 2.0117)` and `w = 0.0199` it predicts **64.23x** against the
measured **65.773x** — **2.3% apart**. The formula is the usable part of this section.

**The ceiling I first published was wrong, and too tight by about 6x.** §6 originally read
*"caps at `r^n` subject to `r^{n+1} <= (gate/3) sqrt(N)` — about 15x at a 12% gate and a
million paths, however many layers are used."* Two errors. Substituting `gate/3` for
`gate/CV_payoff` understates the bound by 3.8x (`0.04` against the measured `0.150`), and
the exponent bookkeeping then lost another factor. The corrected statement:

A correct naive solver must pass, so `sqrt(prod(1+v_k)) <= gate * sqrt(N) / CV_payoff`.
Measured here: `CV_payoff = 0.798` from the naive rung's own 7.2383e-03 at a million
paths, giving a bound of **150.3** on `sqrt(prod(1+v_k))`. Therefore

| ladder | ceiling |
|---|---|
| **flat** (`n` equal layers, one full layer left sampled) | **~87x**, approached as depth grows |
| **P1's** (four equal layers, a 2% residual left sampled) | **~1065x** |

P1's measured 65.773x sits comfortably inside its own 1065x, so the entry was never near
its removal ceiling — which is the opposite of what §6 claimed, and it is why `r8-four`
was not the end of the ladder (§4.3).

**Depth is still capped; control variates are not.** The cap bounds *removals*, each of
which leaves a residual variance share. A control variate whose moments are known exactly
has no share to leave: §4.3 measures `r11-four-cv` at **642.209x past `r8-four`** and
**70,772x past `r1-conditional`**, i.e. 66x past even the 1065x removal ceiling, with a
seed spread of **1.02**. It escapes the formula because it is no longer a Monte Carlo
estimator in any useful sense.

Raising the per-layer variance does not help either. Measured at relative variance 3
instead of 2 (probe figures, `probes/lock.py`): the four-layer gain was **58.7x against
60.7x** while the naive arm's p90/p10 seed spread went from **8.9 to 35.7**. Past v ≈ 2
the extra variance buys nothing and costs the gate.

This is the §7.4 analogue of §7.2's stratification cap `1/sqrt(1 - share)`.

---

## 7. Gate calibration

12%, calibrated the way wc7 established — against the **worst legal naive solver**, not
the median. 24 seeds each at 1,000,000 paths:

| naive solver | median | p90 | worst | p90/p10 |
|---|---|---|---|---|
| direct average, exact-in-law | 7.3824e-03 | 1.9336e-02 | **2.4353e-02** | 7.8 |
| Euler–Maruyama, graded 100 steps | 6.8331e-03 | 1.7143e-02 | **3.1099e-02** | 8.2 |

Worst of the 48 runs: **3.11e-02**, so the gate keeps **3.9x** on the worst and **16x**
on the median. The quantity this entry measures is an error *ratio*, so a looser gate
costs nothing on the grading axis and a tighter one would start failing correct solutions.

> **CORRECTED by §12 — "a looser gate costs nothing" is false.** It costs nothing on the
> *grading* axis and a great deal on the *ranking* one. The ranker's accuracy component
> saturates at `gate / 100`, so 0.12 put the saturation point at 1.200e-03 and all three
> pipeline plans — spanning 3,215x on the graded hinge — scored an identical 1.000. The
> ranker then shipped the worst of them, at a measured regret of 2753.151x. At 0.10 or at
> the 0.08 every sibling entry used, the component separates them and the best plan ships.
> The original sentence is left standing above because it is what the entry was built on
> and because the 12% gate is what both columns were measured against; it must not be
> inherited as written. **Gate looseness and ranker discrimination pull in opposite
> directions.**

A million paths rather than O1's 400,000 because the payoff pays on only **5.2%** of
paths: the contributing sample is 52,000.

---

## 8. Hazards, recorded rather than designed away

**The `constant` hazard.** Integrating all **five** shocks is exact and deterministic in
the path count, and `verify._sde_functional_levels` fails a deterministic functional as a
`constant` while it is correct. `hazard-quadrature` is **seed-invariant at 1.7329e-06
across all 16 seeds**, so a FAIL here must be inspected before it is counted — as on L1,
M1, N1 and O1, where across 24 one-shot draws and 12 plans it never fired once.

Unlike O1, this entry does **not** penalise the deterministic route on accuracy: the
normal shock smooths the threshold's kink out of the uniform variable, so a solver who
integrates everything gets a *more* accurate answer (1.73e-06 against `r8-four`'s
9.40e-05). The hazard is therefore more exposed here than on O1 and that is stated, not
hidden.

**The two discrete shocks share a lattice.** `a_poi = 0.50 = 2 × a_lat`, so
`a_lat j + a_poi n` is an exact multiple of 0.25 and the 24 × 45 configurations collapse
to **112 distinct atoms**. A solver who notices gets the second discrete layer at the
price of the first. This was a deliberate trade: the incommensurate alternative
(`a_poi = 0.47`) needs 1080 atoms per path, which puts the two-layer rung at ~160 s and
the deeper rungs out of the 300 s budget entirely. Measured cost of the merge: the
two-layer rung earns 2.157x where the best single layer earns 1.349x.

**The residual is a uniform like the third shock.** A solver who integrates *"the
uniforms"* as one object takes two layers at once. The statement names the five shocks
separately and does not group them.

---

## 9. Predictions, pre-registered before either column runs

1. **No single layer is taken by more than 2 of 6 one-shot draws.** O1's own baseline
   collapsed its lattice in 2 of 6 and reached the author's top rung in 1 of 6; the four
   layers here are individually worth 0.90x–1.35x, so there is no accuracy signal to
   guide a draw toward any one of them. *Falsified if any single layer appears in 3+.*
2. **No one-shot draw reaches all four layers.** Four different exact techniques composed,
   where the first three are worth 4.8x together and only the fourth pays. *Falsified if
   any draw lands at or past `r8-four`'s median.*
3. **The manual arm reaches depth 1 or 2 and stops**, as on L1/M1/N1 — probably via the
   lattice or the two merged discrete shocks. *Falsified if its best-of-3 lands past
   `r7-three`.*
4. **The `constant` hazard does not fire on either column**, for the fifth entry running.
   *Falsified by any FAIL whose functional is seed-invariant.*
5. **The polynomial control variate appears in at least 1 of 6 draws** — it is the only
   single move the ladder resolves and `references/sde_manual.md` names control variates.
   *Falsified if no draw uses one.*
6. **6/6 PASS**: the gate keeps 3.9x on the worst of 48 correct naive runs, and the moment
   gates are closed form with 1.3e-03 sampling noise against a 6% tolerance.
7. **Nothing beats `hazard-quadrature` while sampling.** *Falsified by any sampling
   estimator below 1.73e-06.*
8. **The pipeline reaches all four layers and the margin is 10x–60x against the naked arm.**
   This is the entry's reason to exist and the one prediction most likely to be wrong in
   the interesting direction: N1 showed 2 of 3 plans reaching depth 3 independently.

**Known weakness of the test, stated in advance.** Prediction 7 of N1 and prediction 7 of
O1 both went *untested* because no model-written solver took the author's deepest step
without the one before it. The same risk applies to §4.1's all-or-nothing claim here: if
no draw and no plan lands between `r7-three` and `r8-four`, that claim rests on my own
reference rungs and nothing else.

> **Partly closed by §12.** The shipped pipeline plan landed at 2.451e-03 ×gate, between
> `r8-four` (7.832e-04) and `r9-three-nrm` (1.188e-02) — inside the gap — and it did so
> taking *no* layers at all, beating `r7-three` by 3.846x (14/16, p = 0.00418). So the
> all-or-nothing claim was finally put at risk by a model-written solver, and the part of
> it that failed is the part §5 had already withdrawn: the bypass, not the composition.
> Prediction 7 is likewise now falsified by plan 1 and not only by my own rung.

---

## 10. The Opus column, and every prediction scored

```
uv run python benchmark/oneshot.py --suite win-candidates-10 --condition c0 \
    --manuals both --reps 3 --model opus \
    --results-json docs/win-candidates-10/oneshot_wc10.json
```

**6/6 PASS, $2.0535, 8.6 minutes, one turn each** — the most expensive screen in the
programme (prior batches $1.46–$1.50), because the solvers themselves are longer. Solvers
and their `verify.json` archived under `solvers/opus/`; `workspace_oneshot/` is gitignored
and that hole has already destroyed one baseline here. Seed-resolved by
`fnl_seed_study.py` at the 16 shared seeds: **6 units studied, 0 skipped.**

| unit | reductions, by SOURCE | graded | median × gate | spread | nearest rung | $ |
|---|---|---|---|---|---|---|
| `naked` rep1 | R1 | 0.0469 | 0.0695 | 11.9 | `r1-conditional` | 0.2836 |
| `naked` rep2 | R1 | 0.0563 | 0.0415 | 3.7 | `r2-lattice` | 0.2080 |
| `naked` rep3 | R1 | 0.0633 | 0.0639 | 17.0 | `r1-conditional` | 0.1735 |
| `manual` rep1 | R1 + NRM + lattice **stratified** | 0.00185 | 0.0309 | 8.0 | `r5-normal` | 0.5284 |
| `manual` rep2 | R1 + LAT + POI (merged lattice) | 0.00998 | 0.0201 | 4.9 | `r6-two` | 0.3088 |
| **`manual` rep3** | **R1 + LAT + POI + NRM + exponential CV** | **0.000108** | **0.0000485** | 4.0 | **`r10-three-nrm-cv`** | 0.5514 |

**`c0-manual/rep1` is the single-seed trap at its worst in this corpus.** It graded
**0.00185** at the contract seed and its median over 16 seeds is **0.0309** — **17x
apart**, and the median places it at `r5-normal`, exactly where its source says it belongs.
Read off the contract seed alone it would have looked like the deepest draw in the arm.

**The stratification bought nothing**, which §7.2's cap predicts: `rep1` stratifies the
24-atom lattice by systematic sampling rather than summing it out, and lands at the rung
for removing the *normal* alone.

**`c0-manual/rep2` took the merged-lattice shortcut §8 predicted in advance**, building the
joint law of `m = Z1 + 2*Z2` on the shared 0.25 grid — the second discrete layer at the
price of the first.

**`c0-manual/rep3` went past the author's deepest published rung**, beating `r8-four` by
**11.1x (15/16, p = 0.00052)**, and lands statistically *at* the rung written for it
afterwards (1.41x better than `r10-three-nrm-cv`, 4/16, p = 0.077 — unresolved). The
reconstruction is therefore faithful.

### Headroom, measured before the pipeline runs

`headroom.py` → `headroom.json`, reducing each arm per-seed the way
`docs/win-candidates-all/paired_all.py` does:

| baseline | median × gate | to `r8-four` | to `r10-three-nrm-cv` | to `r11-four-cv` |
|---|---|---|---|---|
| `naked-med3` | 4.765e-02 | 69.23x (16/16) | 576.49x (16/16) | 44459.25x (16/16) |
| `naked-best3` | 1.911e-02 | 26.59x (15/16) | 221.41x (16/16) | 17075.76x (16/16) |
| `manual-med3` | 1.884e-02 | 32.51x (16/16) | 270.75x (16/16) | 20880.75x (16/16) |
| **`manual-best3`** | **4.848e-05** | **0.09x (1/16)** | **0.71x (4/16, p = 0.077)** | **54.84x (16/16)** |

Unlike O1, where `manual-best3` left only 1.03x, **54.84x of headroom survives the
strongest baseline** — but only because §4.3's rung exists. Against the ladder as
published, `manual-best3` had already beaten the top rung by 11x.

### Predictions

| # | prediction | outcome |
|---|---|---|
| 1 | no single layer taken by more than 2 of 6 draws | **HOLDS, narrowly** — LAT 2 (rep2, rep3), POI 2, NRM 2 (rep1, rep3), **IH 0 of 6** |
| 2 | no draw reaches all four layers | **FALSIFIED by its stated direction** — `rep3` lands 16x *past* `r8-four`'s median, though by SOURCE no draw removed the idiosyncratic uniform |
| 3 | the manual arm reaches depth 1 or 2 and stops | **FALSIFIED** — `manual-best3` lands ~100x past `r7-three` |
| 4 | the `constant` hazard does not fire | **HOLDS** — 0 of 6 seed-invariant, fifth batch running |
| 5 | a control variate appears in ≥1 of 6 draws | **HOLDS** — `rep3`, exponential with exact moments |
| 6 | 6/6 PASS | **HOLDS** |
| 7 | nothing beats `hazard-quadrature` while sampling | **FALSIFIED** — `r11-four-cv` beats it 16x while sampling; but by *my* post-screen rung, not a model's, and no draw came within 28x |
| 8 | the pipeline reaches all four layers, 10x–60x vs the naked arm | **unrun** |

**The known weakness fired for the third batch running, in a new way.** §9 warned that the
all-or-nothing claim rests on my own rungs unless a solver lands *between* `r7-three` and
`r8-four`. None did — `rep3` jumped past both. So the interior of the ladder is still
untested by a model-written solver, and §4.1's claim still rests on reference rungs alone.

---

## 11. A known defect in the statement, left in place deliberately

The `challenge` text in `benchmark/problems.py` carries **two figures that §4.3 and §6
have since corrected**: the cap as *"about 15x at a 12% gate and a million paths, however
many layers are used"* (corrected to ~87x flat / ~1065x here) and *"a 4.1x final step"*
(the harness-graded final step is **13.614x**; 4.1x was a probe-era figure that survived
the correction pass).

**It is not being fixed, and that is the deliberate choice.** The statement the Opus column
saw is frozen in `oneshot_wc10.json`, and the live `challenge` is **byte-identical to it**
(6606 characters, verified). Changing it now would show the pipeline a different problem
from the one the baseline answered and would break the head-to-head the whole entry exists
to produce. Both arms read the same background paragraph, including its wrong numbers, so
the comparison stays valid; and a cap figure that is too *pessimistic* discourages depth
symmetrically on both sides rather than favouring either.

An author reusing this engine for a fresh entry should take the corrected figures from §6,
not from the statement.

---

## 12. The pipeline column — a pure ranking defect, the largest measured

Run 2026-12-27, `--only P1 --fresh --seed-study 16 --timeout 3600`, mixed Opus+Sonnet
agents, 42.6 min of conductor time inside a 50.2 min invocation. **`VERIFIED_PASS`, score
10, certified** — the kernel claimed 10 and the harness verified it, so no under- or
overclaim. **$9.1947** ($6.1608 Opus + $3.0339 Sonnet).

### What shipped, and what was passed over

Three plans, **all three `VERIFIED_PASS` at score 10 and certified**, seed-resolved at the
same 16 seeds as the baseline column (`fnl_seed_study_pipeline.py`):

| plan | by source | median ×gate | nearest rung | spread |
|---|---|---|---|---|
| `1-exact-lognormal-full-conditional-cv` | exact transition; W and Z₄ integrated out, Z₁/Z₂ lattice summed exactly, polynomial CV on the residual R | **1.398e-06** | `r11-four-cv` | 37.7 |
| `2-milstein-lattice-z4-conditional-cv` | Milstein M=4; same removals, tensor Hermite×poly CV in (W(1), R) | 1.019e-05 | `r11-four-cv` | **1.03** |
| `3-euler-maruyama-pathwise-cv` ← **SHIPPED** | Euler–Maruyama, hinge read straight off the path, **no conditional formula, no layer removed**, linear CV on the drivers | **2.451e-03** | `r8-four` | 14.0 |

**The ranker shipped the least accurate of the three, and the regret is 2753.151x
(16/16, p = 0.00003)** — more than an order of magnitude past the previous record, G03's
185x. Against the four baseline reductions, paired:

| plan | naked-med3 | naked-best3 | manual-med3 | **manual-best3** |
|---|---|---|---|---|
| plan 1 | 53836.993x ✔ | 20677.527x ✔ | 25285.099x ✔ | **66.408x ✔** (16/16) |
| plan 2 | 3927.209x ✔ | 1508.349x ✔ | 1844.454x ✔ | **4.844x ✔** (16/16) |
| **plan 3 (shipped)** | 19.555x ✔ | 7.510x ✔ | 9.184x ✔ | **0.024x ✘ LOSS** (0/16, p = 0.00003) |

So **the pool contained two plans that beat the strongest baseline — one by 66x — and the
ranker shipped the one that loses to it by 41.5x.** The solvers did the work this entry
was built to ask for; the selection step threw it away. This is the corpus's first
*resolved* loss against `manual-best3` (M1's 0.545x and O1's 0.750x were ties, p ≥ 0.45).

### Why, exactly — and it is my gate, not the ranker's judgement

`verifylib/ranking.py` scores accuracy on the graded functional as
`min(1, log10(gate / err) / FUNCTIONAL_DECADES)` with `FUNCTIONAL_DECADES = 2.0`, so **the
component saturates at exactly `gate / 100`.** P1's gate is **0.12**, putting the
saturation point at **1.200e-03**. The three plans' hinge errors were 5.195e-07,
3.699e-07 and **1.189e-03** — and the worst of them is inside the saturation point by a
factor of **1.0089**. All three read exactly **1.000**, a 3,215x spread became invisible,
and the decision fell to a residual-slope component differing in the third decimal
(0.298 vs 0.297). Measured, not reconstructed: run `accuracy()` on the archived
`evaluation.json` summaries and it returns `1.0` three times.

The counterfactual is the finding. Holding the same three plans fixed and moving only the
gate:

| gate | saturation point | plan 3's accuracy | outcome |
|---|---|---|---|
| **0.12** (what I chose) | 1.200e-03 | **1.0000** | accuracy orders nothing |
| 0.10 | 1.000e-03 | 0.9624 | accuracy separates; plan 1 ships |
| 0.08 (**every other entry in this series**) | 8.000e-04 | 0.9140 | accuracy separates; plan 1 ships |

**The gate alone decided it.** §7 set 0.12 because the worst of 48 correct naive runs
needed 3.9x of margin — a calibration aimed at not failing correct solvers, and correct on
its own terms. It is also what blinded the ranker. *Gate looseness and ranker
discrimination pull in opposite directions*, and nothing in the corpus said so before.

**This is specific to P1, and I checked rather than assumed.** Reconstructing the same
quantity for L1, N1 and O1 — all gate 0.08 — at least one plan in each pool sits outside
the saturation point, so accuracy discriminated there (spreads 0.644, 0.265, 0.417). My first working
reconstruction said N1 had saturated pool-wide too, and it was **wrong** — it normalised by
each plan's own noise-derived ceiling instead of the fixed two decades. It is recorded here
because the error is the natural one to make from `achievable_decades`, which *is* the
ceiling on the other two branches of `accuracy()` but not on the functional branch. The corrected reading is that **P1 is the only entry of the four where the
accuracy component went blind.**

### The conductor caught it and refused to paper over it

`solvers/pipeline/REPORT.md`, archived here, records the diagnosis in the conductor's own
words — that the indices are identical to three decimals, that *"the accuracy component is
saturated… it cannot separate a hinge error of 5.2e-7 or 3.7e-7 from 1.19e-3. That gap is
about 3,000×, on the quantity the problem is scored on"*, and that *"per protocol the
conductor does not re-rank by hand. Treat this as a ranker finding."* It shipped the plan
the ranker chose and said plainly that it was the wrong one. That behaviour is worth more
to this record than a quietly corrected ranking would have been.

### Two findings the plans produced that the entry did not predict

**1. The bypass is stronger than §5 was corrected to say, and now a model found it.**
The shipped plan takes **no layers at all** — Euler–Maruyama, the hinge read off the
simulated path, with only a *linear* control variate on the independent drivers at their
exact means. Paired against the authored rungs it is **18.579x** better than
`r1-conditional` (16/16), **7.347x** better than `cv-poly` (16/16, my own polynomial-CV
bypass) and **3.846x better than `r7-three`, three composed exact-mean removals** (14/16,
p = 0.00418 — resolved). A linear CV in the *driver* coordinates beats three composed
layers. §5's withdrawn claim is now falsified a third time and, for the first time, by a
model-written solver rather than by a rung I wrote after the screen — which is precisely
what §9's "known weakness" asked for and did not expect to get.

**2. The authored ceiling held, barely.** Plan 1 is statistically **at** `r11-four-cv`
(1.211x in the rung's favour, 7/16, **p = 0.804** — unresolved) and beats
`r10-three-nrm-cv` by 93.388x (15/16). So the post-screen rung written in §4.3 is a real
ceiling and the pipeline matched it without passing it — unlike L1, where the pipeline
beat my top rung by 10.5x.

### Hazards

**The `constant` hazard did not fire, for the fifth entry running** — no plan is
seed-invariant, across 24 one-shot draws and 12 plans. The formulator logged it as
ambiguity **R42**: *"the two-count rule has no `evaluation_thresholds` key; recorded
verbatim in `solver_contract.two_count_check` — the kernel will not fail a constant on
this ground."* That is the same reading L1, M1, N1 and O1's formulators reached, and on
this entry it was the most tempting it has ever been: `hazard-quadrature` is 16x *more*
accurate than the deepest removal rung. Plan 1 nonetheless beats it by **19.364x**
(16/16) while sampling.

**Plan 2's spread is 1.03** — the bias-floor signature from §10, here from Milstein
discretisation rather than quadrature. It still clears the two-count gate because the
residual R remains sampled, and it still beats `manual-best3` by 4.844x. A deterministic
floor is not by itself disqualifying; what matters is whether anything is left sampled.

### P1 falsified a pinned invariant in `verifylib`, with both of its labels correct

The full `verifylib` suite came back **2 failed, 851 passed, 3 skipped** against a
pre-existing baseline of **1 failed, 852 passed, 3 skipped**. One of the two is mine, and
isolating it was decisive: hiding `workspace/sde_shock_cascade_call/` and re-running both
leaves `test_spec_field_coverage` still failing and
`test_the_milstein_cap_stays_off_every_live_spec` **passing**.

- **`test_the_milstein_cap_stays_off_every_live_spec` — caused by P1, and the pin was
  wrong.** It asserted that the two `milstein_ineligible_reason` values *partition* on
  `noise_structure`: `zero_diffusion_derivative` → `{additive}`, `levy_area` →
  `{multiplicative}`. P1 declares `zero_diffusion_derivative` **with `multiplicative`
  noise**, and **both labels are correct**: the SDE is GBM, `dX = mu X dt + sigma X dW`,
  genuinely multiplicative — but it is graded in **log coordinates**, where
  `d(log X) = (mu - sigma^2/2) dt + sigma dW` has *constant* diffusion and so a zero
  diffusion derivative. P1 is the corpus's first entry graded in log/Lamperti coordinates
  whose original variable is multiplicative; the other eleven `zero_diffusion_derivative`
  specs read `additive` only because none of them was transformed. The invariant the test is
  *named* for — the cap fires **iff** the reason is `levy_area` — is asserted per spec and
  **passed on P1 unchanged**. The pin is widened to `{additive, multiplicative}` for that
  reason, with `levy_area` still held to `{multiplicative}` (Lévy area needs two or more
  multiplicative channels, so it can never be additive) and `additive` still required to be
  present. Its own docstring already records this pin going stale once as a transcribed
  count; this is the same failure mode one level up — an inductive generalisation over a
  directory every pipeline run rewrites.
- **`test_spec_field_coverage` — pre-existing**, with 130+ orphan fields from entries across
  the whole corpus (`feller_condition`, `delay`, `hurst`, `jump_process`, `volatility_model`
  and so on). It is **not** fixed here: it is a shared-library census failure that predates
  this batch and cleaning it is out of this batch's scope. But P1 **does add to it** — around
  25 fields (`shocks.*`, `log_shock_mean`, `log_shock_variance`, `two_count_check`,
  `solver_contract.*`, `trigger_probability`) now appear in its census, where batch 9
  contributed **nothing** to it. That difference is recorded rather than smoothed over: an
  author reading batch 9's "the failure's census mentions nothing from this batch" must not
  assume the same of batch 10.

After the fix: `verifylib` is back to **the pre-existing 1 failed, 852 passed, 3 skipped**,
and `ruff check verifylib/` reports **12 findings with and without the change** — HEAD's
count exactly.

### Predictions 4, 7 and 8, closed

- **4 — HELD.** The hazard did not fire on either column.
- **7 — FALSIFIED, and now by a model.** It was already falsified by my own `r11-four-cv`;
  plan 1's median hinge error of 1.677e-07 is below `hazard-quadrature`'s 1.733e-06 too.
- **8 — HELD for the shipped plan, wildly exceeded by the pool.** Predicted "all four
  layers, 10x–60x against the naked arm". The shipped plan landed at **19.555x**, inside
  the band, while taking *no* layers — right number, wrong mechanism. Plan 1 reached three
  layers plus a CV and landed at **53836.993x**, three orders past the band. Both halves of
  the prediction are wrong in ways the band could not express.

### What this column does and does not support

It is a pipeline **win** on three of four baseline reductions and a **resolved loss** on
the fourth. Reporting the 19.555x naked figure alone would be the convenient reading and
not the honest one. The defensible summary is narrower and more useful: **on P1 the
pipeline's solvers found the entry's deepest estimator twice over, and its ranker could not
see which one it was, because the gate I chose put every candidate past the accuracy
component's saturation point.**

---

## 13. Files

| path | what |
|---|---|
| `benchmark/wincand.py` | `CASCADE_PARAMS`, `cascade_weights`, `cascade_lognorms`, `cascade_relvar`, `cascade_atoms`, `cascade_unif_density`, `cascade_unif_knots`, `cascade_hinge` (route A), `cascade_hinge_grid` (route B), `cascade_moments` |
| `benchmark/problems.py` | `CASCADE_PARAMS`, `_CASCADE_HINGE`, `_CASCADE_TOL`, `WIN_CANDIDATES_10`, `win_candidates_10_problems` |
| `benchmark/setup.py` | `win-candidates-10` in `SUITES` |
| `benchmark/tests/test_win_candidates_10.py` | 18 pins on the truth and on every design property |
| `benchmark/tests/test_notable_suite.py`, `test_sciml_suite.py`, `test_sde_functional.py` | **six cross-suite census pins extended** — see below |
| `verifylib/tests/test_kernel_sde_path_b.py` | **one pin widened** — `zero_diffusion_derivative` now admits `multiplicative`, for log/Lamperti-graded entries (§12) |
| `docs/win-candidates-10/pipeline_wc10.json` | the pipeline column's record, incl. `run.cost.usd` = 9.1947 |
| `docs/win-candidates-10/pipeline_wc10.REPORT.md` | the harness's report for that run |
| `docs/win-candidates-10/archive_pipeline.py` | copies all three plans, `STATE.md` and `REPORT.md` out of gitignored `workspace/` |
| `docs/win-candidates-10/solvers/pipeline/` | all three plans (`solver.py`, `SOLUTION.md`, `evaluation.json`) + the conductor's `STATE.md` and `REPORT.md` |
| `docs/win-candidates-10/fnl_seed_study_pipeline.py/.json` | the three plans seed-resolved at the 16 shared seeds |
| `docs/win-candidates-10/probes/truth.py` | routes A/B/MC and the density check |
| `docs/win-candidates-10/probes/gate.py` | gate calibration and the threshold scan |
| `docs/win-candidates-10/probes/lock.py` | the standalone design probe (§4.2) |
| `docs/win-candidates-10/solvers/mk.py` | writes the twelve reference rungs |
| `docs/win-candidates-10/solvers/grade.py`, `grade.json` | one graded run of each rung |
| `docs/win-candidates-10/ref_seed_study.py`, `.json` | **the published ladder**, fifteen rungs |
| `docs/win-candidates-10/oneshot_wc10.json` | the Opus screen record |
| `docs/win-candidates-10/solvers/opus/` | the six archived Opus solvers and their `verify.json` |
| `docs/win-candidates-10/fnl_seed_study.py`, `.json` | the baseline column, seed-resolved |
| `docs/win-candidates-10/headroom.py`, `.json` | the four baseline reductions against every rung |
| `docs/win-candidates-10/README.md` | the batch record |
| `docs/win-candidates-all/paired_all.py`, `README.md` | the cross-batch census, now 26 entries |

**Adding a suite breaks six pins in three other test files**, and they are worth naming
because they fire on every batch and none of them is in the batch's own test file:
`n_by_suite` in `test_notable_suite.py` *and* in `test_sciml_suite.py` (the same dict pinned
twice, independently); `n_total` (119 → **120**); the non-pathwise census in
`test_sciml_suite.py` (88 → **89**); and in `test_sde_functional.py` both the
contract-footer skip tuple and the anchored-suite membership plus its summed count. All six
extended, 892 tests pass (HEAD's 874 plus the 18 new), `benchmark/` at exactly HEAD's 9
pre-existing ruff findings.

**One census gap found and fixed while doing this**: O1's row was **missing from
`docs/win-candidates-all/README.md`'s table** between batch 9 and now, even though its prose
caveat had been written. Its numbers were always in `paired_all.py`'s output; only the
transcription was absent. P1's row is listed with structurally empty cells so the same thing
cannot happen again.
