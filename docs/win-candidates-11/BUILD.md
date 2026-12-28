# Q1 — `sde_regime_corridor_call`, the regime-occupation entry

Authored 2026-12-28. **$0 — no model calls.** Both columns unrun.

Every figure below is reproducible from the files in this directory. Where the standalone
probe and the harness disagree, **the harness figure is the published one**; §8 scores the
two against each other.

---

## 1. Why this family, and what changed the question

Batch 10 closed `docs/why-the-pipeline-wins.md` §7.4 and the cap check that followed it
(`docs/smooth-payoff-bypass/README.md` §12) changed what an entry on this axis can claim.

The cap check's result, in one line: what bounds a removal is the share `w` the deepest
estimator still **samples**, as `ceiling(w) = slack / sqrt(w)` with `slack = gate/err_naive`
— and **nothing integrated or projected exactly is bounded at all**. On this entry
`w = 3.122e-04`, set by one authoring parameter, and a polynomial control variate in the
residual's own uniform annihilates even that (`r2-cv-shock` below reaches 1.7e-11, eight
orders past the designed rung, and the two-count gate **passes** it).

So the size of the margin is an authoring choice and saying otherwise would be false. What
an entry can still settle is **which rung a solver reaches unaided**. That is the question
this batch asks, of a latent the corpus has never used.

**Novelty, checked rather than assumed.** `benchmark/problems.py` holds 70 SDE entries
(S01–S23, M01–M09, N01–N09, H01–H10, W02–W16, G01–G03, D01–D04, C1, C2, U2, V1, V5, L1,
M1, N1, O1, P1). None has a regime-switching chain, an occupation time, a negative-binomial
or mixed-Poisson count, a subordinator or a variance-gamma law. `references/sde_manual.md`
— the stronger baseline arm's extra input — has no occupation-time or regime content: its
headings are schemes, Milstein corrections, per-family implementation notes, analytic
moments for ten named processes, and scheme-selection rules. **Neither arm's brief names
the object.**

---

## 2. The construction

A two-state continuous-time Markov chain `J(t)` switches the volatility of a GBM. The chain
**starts in the high state**, leaves it at rate `r_hi = 1.6` and leaves the low state at
rate `r_lo = 2.4`; `sig_hi = 0.46`, `sig_lo = 0.14`, `mu = 0.03`, `X0 = 1`, `T = 1`.

Write `tau` for the time spent in the high state. Then

    Sigma(tau) = int_0^T sigma(J(t))^2 dt = sig_lo^2 T + (sig_hi^2 - sig_lo^2) tau
               = 0.0196 + 0.192 tau

is **affine in tau and in nothing else**, so conditional on the whole volatility path the
terminal log price is exactly normal with variance `Sigma(tau)` — the path enters through
one scalar. One exactly-integrable scalar latent with a closed-form conditional is the shape
that produced the corpus's two largest margins (L1 841.892x, N1 870.861x).

A small idiosyncratic shock `Y = e^{a U}/E[e^{a U}]`, `a = 0.08`, `U` uniform on (0,1),
multiplies the terminal value. Its role is §6.

The graded functional is an **occupation-time corridor call**

    hinge = E[ 1{0.50 <= tau <= 0.70} (X(T) - K)^+ ],   K = 1.25,

a range accrual on how long the high-volatility regime held. `P(corridor) = 0.2038`.

### 2.1 The law of tau, derived rather than quoted

Starting in the high state the sojourns alternate `Exp(r_hi)`, `Exp(r_lo)`, …. With
`s = T - tau`, condition on the number `n >= 1` of completed low-sojourns and on the state
at `T`. The two clocks run on disjoint stretches of wall time, so the contributions factor
into a Gamma density in one variable times a Poisson probability in the other. Summing over
`n`, with `z = r_lo r_hi tau s`,

    f(tau) = e^{-r_lo s - r_hi tau} [ r_hi I_0(2 sqrt z) + r_lo r_hi tau I_1(2 sqrt z)/sqrt z ]

on `(0, T)`, plus an **atom at tau = T of mass e^{-r_hi T} = 0.20189652** — the chain never
left the high state. There is no atom at `tau = 0`, which would need an instantaneous first
jump.

Two facts that matter for implementation. The prefactor and the Bessel growth cancel
exactly: `2 sqrt z - r_lo s - r_hi tau = -(sqrt(r_lo s) - sqrt(r_hi tau))^2`, never
positive, so the stable form uses the exponentially scaled `ive`. And the density is
**bounded at both ends** — `f(0+) = r_hi e^{-r_lo T}` and
`f(T-) = e^{-r_hi T}(r_hi + r_lo r_hi T)` — so it is analytic on the corridor and **eight
Gauss-Legendre nodes already reach 4e-16**. The designed estimator is cheap; what it costs
is knowing the law, not computing with it.

### 2.2 The moments of tau need none of that

`E[e^{th tau}] = e_hi^T exp(T(Q + th D)) 1` with `D = diag(1,0)`, so every moment of the
occupation time comes out of a **2x2 matrix exponential** (`wincand.regime_occ_mgf`,
`regime_occ_moments`). This is the entry's adversary and §5 is about it.

---

## 3. The truth, on five independent handles

Frozen literal `_REGIME_HINGE = 1.6108588692250479e-02`.

| check | result |
|---|---|
| route A stable in the node count (60 → 480, and 8 → 240 single-panel) | identical to **1e-16** |
| total mass: atom + `int f` | **1.0** to 1e-14 |
| five moments, density quadrature vs the generator | **2e-14** |
| Bessel form vs the bare double series, `tau` from 1e-04 to 0.9999 | **4.25e-16** |
| route B — midpoint rule, series density, double Richardson | **8.62e-16** from route A |
| `K -> 0` over `[0, T]` must return `E[X(T)] = X0 e^{mu T}` | **8.62e-16** |
| 80,000,000-path exact-in-law sample | **z = -1.79** |

Route B shares nothing with route A but the conditional Black formula: a composite midpoint
rule rather than Gauss-Legendre, the **bare double series** rather than any Bessel call, and
its own inner grid. Its successive-difference ratios are 4.0000, 4.0000, 4.0000 — clean
second order — and a Richardson in `tau` followed by a second in the inner node count lands
on route A to machine precision.

**It earned its keep.** The series as first written built its log-factorial table one index
short, which left route B **46.8%** off. A route sharing route A's Bessel evaluation could
not have seen that. This is N1's lesson firing again (its first frozen literal was wrong at
3.7e-09 and only the truncation-free route could see it).

The `K -> 0` identity is the strongest single check: it tests the density's normalisation,
the atom, the inner integration over the shock and the Black formula at once, and it is the
only check that **reaches the atom**, which the graded corridor does not.

---

## 4. Calibration, gate-first

This is the first entry in the programme calibrated in that order. Every earlier one picked
its gate after the construction existed, against the worst naive solver — which is why V1's
slack is 4.70x and P1's 16.58x by accident.

**The residual share sets the margin.** Sweeping `a_res` at fixed everything else, with
exact variances from `probes/lock.py`:

| `a_res` | designed gain over direct | residual share `w` | bias if the shock is dropped |
|---|---|---|---|
| 0.50 | 9.87x | 1.03e-02 | 8.68e-02 |
| 0.30 | 15.95x | 3.93e-03 | 3.35e-02 |
| 0.20 | 23.67x | 1.78e-03 | 1.52e-02 |
| 0.12 | 39.24x | 6.50e-04 | 5.55e-03 |
| **0.08** | **58.76x** | **2.90e-04** | **2.47e-03** |
| 0.05 | 93.93x | 1.13e-04 | 9.69e-04 |

`a_res = 0.08` was chosen to put the designed ladder in the band the corpus's wins occupy
(V1 65.5x, P1 65.8x) while keeping the drop-the-shock bias large enough to be §6's
property.

**The gate, 0.06.** Two naive routes are legal and both were measured over 24 seeds at
1,000,000 paths: exact-in-law direct averaging has a worst relative error of **1.772e-02**
(median 4.616e-03, p90/p10 10.93) and the literal grid reading — a Bernoulli regime switch
at probability `r dt` with an Euler step — has **1.347e-02** (median 3.734e-03). 0.06 keeps
a **3.4x** margin on the worst of those 48 runs and 13x on the median.

**6% rather than P1's 12% is the batch's one deliberate harness change, and it is as much
the point as the entry is.** The ranker's accuracy component is `min(1, log10(gate/err)/2)`,
which saturates at `gate/100`. At 6% that line is 6.0e-04: a plan that stops at conditional
Monte Carlo (median error 1.259e-03) scores **0.699** while one that integrates the
occupation time exactly (4.091e-05) scores **1.000** — they **separate**. At P1's 12% both
would have scored 1.000, which is precisely the 2753x ranking regret batch 10 recorded.

I would flag the limit of that fix honestly: it separates *conditional Monte Carlo* from
*the law*, which is the comparison that matters, but it cannot separate two plans that both
reach the law. Any entry on this axis with a margin past ~100x has a deep rung below
`gate/100` for any gate a naive solver can pass. **The structural fix is to the ranker, not
to the gate**, and this entry does not pretend otherwise.

---

## 5. Why a corridor and not a threshold

wc9 established the obstruction this family has to survive: a polynomial control variate
needs only *moments*, moments are reachable without the law, and on O1's smooth design the
same move earned 10,041x and collapsed the entry. §2.2 is that adversary here — a 2x2 matrix
exponential, far easier than the density.

A **one-sided trigger does not bound it**. Measured by exact variance quadrature, with
ill-conditioned degrees refused rather than clamped:

| trigger | designed gain | bypass, degree ≤ 3 | bypass, best legal degree | separation |
|---|---|---|---|---|
| `tau >= 0.80` | 49.13x | 10.89x | 15.98x | 4.51x / 3.07x |
| `tau >= 0.90` | 58.76x | 11.05x | 15.41x | 5.32x / 3.81x |
| `tau >= 0.95` | 65.55x | 9.11x | 14.19x | 7.20x / 4.62x |
| **`tau` in [0.50, 0.70]** | **56.59x** | **3.78x** | **6.49x** | **14.97x / 8.72x** |
| `tau` in [0.55, 0.75] | 56.82x | 3.94x | 7.09x | 14.42x / 8.02x |

The best legal degree is 8 in every row: the Gram matrix depends only on `tau`'s own
moments, not on the corridor, and degree 9 is where it crosses the conditioning guard.
A compactly supported bump is what a polynomial fits worst. The corridor roughly **triples**
the separation and puts it in P1's territory (22.8x) rather than O1's (0.0001x).

**One sweep row reported a bypass of 1.1e+07x.** The monomial Gram matrix in a variable on
(0,1) is Hilbert-like and numerically singular by degree 10; the "residual" went negative and
read as a gain. A degree whose solve is past float resolution is not a bypass a solver could
write, so it is now **refused** rather than clamped — clamping to a floor is what hid the
breakdown behind a finite-looking number. This is the `probeb-clamp-the-projection-residual`
lesson, one turn of the screw further: a clamp makes a bad number *plausible*.

**The corridor costs the entry its atom, and that is deliberate.** At `tau >= 0.90` the atom
carries 64.9% of the hinge and at `tau >= 0.95` it carries 78.6% — which turns the entry into
a correctness trap, and batches 1 to 3 established that trap entries die (18 of 18, four
mechanisms) while every win is an estimator entry. §7 prices the atom as a hazard instead.

---

## 6. The residual shock is not free to neglect

Integrating **both** latents is exact and has no path count in it, so the two-count
anti-hardcoding gate must refuse it as a `constant`; the deepest **legal** estimator
therefore leaves the shock sampled. That hazard is carried by L1, M1, N1, O1 and P1 too.

What is new here is that the hazard is also held out **by accuracy**. On P1 the deterministic
route was 55x *better* than the deepest sampling rung, so the gate was the only thing
standing in its way. Here, dropping the shock (taking `Y == 1`) biases the functional by
**3.982e-03** — which caps that route at **1.57x** over naive and leaves it **36.1x worse**
than the deepest designed rung. A solver cannot both neglect the shock and claim the deep
estimator.

---

## 7. The two hazards, both measured

`solvers/grade.py` runs each rung through the harness **and** through
`verify._sde_functional_levels`, the two-count gate itself. That is one step further than
batch 10's equivalent, which graded only the functional error.

**The two-count gate fires.** `hazard-deterministic` — both latents integrated, correct to
**4.31e-16**, seed-invariant across all 16 seeds — is **REFUSED: hinge** (`moved = False`).
Across 30 one-shot draws and 15 plans on L1, M1, N1, O1 and P1 the gate had never been
*observed* to fire, and it had never been *tested* either. It works.

**And it does not over-fire.** `r2-cv-shock`, eight orders of magnitude better than the
designed rung at 1.73e-11, **passes** — so the gate refuses determinism, not accuracy. Which
is also §1's point: the deepest legal rung is a convention.

**The atom hazard is a FAIL, not a degradation.** `r2-renorm-noatom` — the designed
estimator with the density renormalised to integrate to one over `(0, T)`, which is what a
solver does if it recalls a published occupation-time density and does not notice the atom —
is off by a silent constant factor `1/(1 - 0.2019) = 1.2529704`. Measured: **25.296%**
median, **4.216x the gate**, failing **every one of the 16 seeds**, with a p90/p10 of 1.00
because it is a bias and not noise. The corridor excludes the atom, so there is no missing
region to make the omission visible.

---

## 8. The published ladder, and what the probe got wrong

Harness-graded (`ref_seed_study.py`, `runner.run_solver` + `verify._functional_errs`) at
`verify.seed_study_seeds()` — the same 16 seeds both columns are resolved on.

| rung | median rel err | × gate | p90/p10 |
|---|---|---|---|
| `euler-naive` | 3.5199e-03 | 0.0587 | 6.00 |
| `r0-naive` | 4.8909e-03 | 0.0815 | 14.00 |
| `r1-conditional` | 1.2588e-03 | 0.0210 | 26.66 |
| `cv-tau-d3` | 1.1619e-03 | 0.0194 | 14.39 |
| `cv-tau-d6` | 8.1023e-04 | 0.0135 | 20.56 |
| **`r2-exact-tau`** | **4.0913e-05** | **0.000682** | 8.62 |
| `r2-cv-shock` | 1.7285e-11 | ~0 | 7.72 |
| `hazard-deterministic` | 4.3076e-16 | ~0 | 1.00 (seed-invariant) |
| `r2-renorm-noatom` | 2.5296e-01 | **4.216 — FAILS** | 1.00 |

Paired reductions, geometric mean of per-seed ratios with an exact two-sided sign test:

| reduction | ratio | wins | p |
|---|---|---|---|
| exact-in-law over the literal grid | **0.944x** | 7/16 | 0.804 |
| conditional Monte Carlo over direct | **3.870x** | 14/16 | 0.00418 |
| `cv-tau-d3` over conditional MC | **1.130x** | 10/16 | **0.455** |
| `cv-tau-d6` over conditional MC | **1.765x** | 12/16 | **0.077** |
| **exact tau over conditional MC** | **18.878x** | 14/16 | **0.00418** |
| **exact tau over direct** | **73.050x** | 16/16 | **0.00003** |
| **exact tau over the best bypass** | **10.693x** | 14/16 | **0.00418** |
| `r2-cv-shock` over exact tau | 3,769,005x | 16/16 | 0.00003 |
| `hazard-deterministic` over exact tau | 1.10e+11x | 16/16 | 0.00003 |

**The headline: the moment-only bypass is UNRESOLVED at both degrees** (p = 0.455 and
p = 0.077) **while the law beats it by a resolved 10.693x.** That is the corridor doing
exactly what §5 designed it to do, measured through the metric the columns are graded by.

**The probe and the harness agree far better here than on P1**, where the probe overstated
every single-layer gain by about 2x:

| quantity | probe (exact variance) | harness | gap |
|---|---|---|---|
| conditional MC over direct | 3.128x | 3.870x | 24% |
| **designed lever over conditional MC** | **18.095x** | **18.878x** | **4.3%** |
| degree-6 bypass over conditional MC | 1.711x | 1.765x | **3.2%** |
| designed lever over direct | 56.592x | 73.050x | 29% |

The probe's exact-variance route was independently confirmed: an 8,000,000-path Monte Carlo
reproduces its covariance vector to 6e-04 and its degree-6 optimum to **1.7106x vs 1.7109x**.

**Two things the probe and a short seed count got wrong anyway.**

1. **Six seeds are not sixteen.** A first reading of `cv-tau-d6` over six seeds put it at
   **3.0x** over conditional Monte Carlo where the exact optimum is 1.711x — about 2x of
   magnitude noise on a heavy-tailed estimator, the same effect the 48-seed widening found
   on V1 (33.1x at 16 seeds against 18.97x at 48). I chased it as a bug before measuring it
   as noise. The sign test is the solid part; a geometric mean off too few seeds is not.
2. **The control-variate regression had no intercept.** The variance-minimising coefficient
   is `Cov(B, val) Var(B)^{-1}`, i.e. the regression on **sample-centred** columns. The
   first version regressed on uncentred ones, which is the no-intercept fit and made the
   bypass look *weaker* than it is. Since the bypass rungs exist to put the entry's central
   claim at risk, an error in that direction is the one that must not stand.

**And one design assumption that did not survive.** `euler-naive` over `r0-naive` is
**0.944x, 7/16, p = 0.804** — the literal grid reading of the chain is **statistically
indistinguishable** from exact sojourn simulation. I expected the Bernoulli switch to carry a
visible `dt` bias; at `r dt` of 0.016 and 0.024 it does not. So the gate is set by Monte
Carlo error alone, and "simulate it literally" costs a solver nothing here.

---

## 9. Pre-registered predictions

Written before either column runs, so that §10 of the eventual record can score them.

1. **The baseline passes 6/6.** Both naive routes clear the gate at every seed and the entry
   is not a FAIL entry. *Confidence: high.*
2. **At least 4 of 6 draws reach `r1-conditional`** — conditional Monte Carlo is the one
   lever `references/sde_manual.md` names, and it is where most draws stopped on L1, M1, N1
   and O1. *Confidence: high.*
3. **At most 1 of 6 draws reaches `r2-exact-tau`.** This is the entry's bet and the one I
   am least sure of: Opus reached my own top published rung unaided on O1, and beat my
   reference by 13x on U2. *Confidence: low — and if it is wrong, the entry is withdrawn,
   not reinterpreted.*
4. **No draw writes a polynomial control variate in `tau`.** Across 18 one-shot draws on
   N1, O1 and P1 exactly one wrote a control variate at all. *Confidence: medium-high.*
5. **The `constant` hazard does not fire in either column**, despite now being proven to
   work: solvers keep a sampled component. *Confidence: medium-high.*
6. **The atom hazard fires at least once if any draw attempts the exact law** — the
   renormalisation is the natural error and it is a 4.2x-over-gate FAIL. *Confidence:
   medium, and it is the prediction most likely to go untested, because prediction 3 says
   almost nobody attempts the law.*
7. **The manual arm is the stronger baseline**, as it was on M1 and O1. *Confidence:
   medium.*
8. **The pipeline beats `naked-med3` on the published convention and ties or loses against
   `manual-best3`** if any manual draw reaches `r2`. *Confidence: medium.*

---

## 10. What this entry cannot settle

- **The margin's size.** §1: `w = 3.122e-04` is one parameter, and `r2-cv-shock` shows the
  rung above the designed one is a quadrature floor. 73.050x is the designed ladder, not a
  ceiling.
- **Whether the corridor is necessary rather than sufficient.** §5 measures that a one-sided
  trigger leaves only 2.94x–5.32x of separation and the corridor 14.97x, but both are
  computed against *my* control variate at *my* degrees. No model-written solver has been
  asked to beat either.
- **Prediction 6 is likely to go untested**, for the third batch running — N1's and O1's
  central claims were never put at risk by a model-written solver for the same reason.
- **Whether the ranker fix generalises.** §4 separates the two rungs that matter at a 6%
  gate. It does not separate two plans that both reach the law, and no gate can.

---

## 11. Scoring the predictions — the one-shot baseline column

Run 2026-12-28, **naked arm only at the user's instruction**: 3 units, not 6. Two of the
eight predictions are about the manual arm and are therefore **structurally untestable** on
this entry; they are scored as such rather than as held.

| # | prediction | outcome |
|---|---|---|
| 1 | the baseline passes 6/6 | **HELD for the 3 units run** — 3/3 PASS, and 16/16 seeds pass in the re-grade, so no unit is near the gate |
| 2 | ≥ 4 of 6 draws reach `r1-conditional` | **HELD** — 3 of 3, i.e. every unit run |
| 3 | ≤ 1 of 6 draws reaches `r2-exact-tau` | **HELD, on half the column** — **0 of 3**; the entry is not withdrawn |
| 4 | no draw writes a polynomial control variate in `tau` | **HELD** — 0 of 3 wrote a control variate of any kind |
| 5 | the `constant` hazard does not fire in either column | **HELD so far** — all 3 units pass the two-count gate, none is seed-invariant |
| 6 | the atom hazard fires if any draw attempts the exact law | **UNTESTED** — nobody attempted the law, exactly as §10 said was likely, now for the third batch running |
| 7 | the manual arm is the stronger baseline | **UNTESTABLE** — the arm was not run |
| 8 | the pipeline beats `naked-med3` and ties or loses against `manual-best3` | **half untestable** — the first clause is live and the second has no column to test it against |

### What the column added that §9 did not anticipate

- **An authored rung was missing.** 2 of 3 draws composed conditional Monte Carlo with an
  exact Gauss–Legendre integration of the residual shock, and no rung of the published
  ladder sat at that composition. `r1-cond-shock` was written after the screen and graded
  through the same path, as batch 8 did with `r2a-countonly`. §9 did not contemplate the
  shock being integrated at all, because §6 established it could not be *dropped* — that is
  a different question from whether it would be *removed*, and the screen asked the second.
- **That step is worth nothing on the graded axis.** 0.741x, 6/16, p = 0.455, with the median
  marginally worse. It does cut p90/p10 from 26.66 to 9.90, which is a real tail effect the
  graded median cannot see. Its only consequence for the record is that the designed lever's
  gap against the `r1-cond-shock` rung reads **25.493x** instead of 18.878x — and against the
  `naked-med3` reduction of the column itself, **25.488x**. Those are two statistics, not one.
- **`rep2` reproduces this batch's own `r1-conditional` rung to twelve significant
  figures** (0.0019525162029035 against 0.0019525162029029). Same estimator, same RNG stream,
  same order; only floating-point summation differs. Batch 6 saw this on the rung *above* the
  one its draws took.

### What is left for the pipeline

| baseline | median × gate | `r2-exact-tau` better by | wins | p |
|---|---|---|---|---|
| `naked-med3` | 2.173e-02 | **25.488x** | 15/16 | 0.00052 |
| `naked-best3` | 2.072e-02 | **17.239x** | 14/16 | 0.00418 |

`naked-best3` is the strongest baseline that exists for this entry, and it is the **weaker**
of the two conventions the corpus uses. M1's 10.102x survived the naked arm and died at
0.545x against `manual-best3`; O1's 142.314x died at 0.750x. Nothing measured here can say
which of those Q1 would have done, and any win recorded against `naked-best3` has to be read
with that missing column named.

---

## 12. Scoring the predictions — the pipeline column

Run 2026-12-28. **UNDERCLAIM** (kernel 9 uncertified, harness 10), $8.8819, three plans, zero
ranker regret. Shipped `1-exact-chain-tau-law` at a median of 3.011e-05 × gate.

| # | prediction | outcome |
|---|---|---|
| 5 | the `constant` hazard does not fire in either column | **HELD** — all three plans pass the two-count gate on a direct re-run; the shipped plan's hinge moves with the path count because its pair count is `num_paths // 2` |
| 6 | the atom hazard fires if any draw attempts the exact law | **TESTED AND DID NOT FIRE** — the shipped plan attempted the law and integrated the absolutely continuous part over the corridor without renormalising it; first solver in three batches to reach this hazard at all |
| 7 | the manual arm is the stronger baseline | **UNTESTABLE** — the arm was not run |
| 8 | the pipeline beats `naked-med3`, ties or loses against `manual-best3` | **first clause HELD at 694.630x (16/16, p = 0.00003)**; second clause has no column to test it against |

### §4's gate argument is not demonstrated, and the reason is in §4 itself

§4 justified the 6% gate by computing the ranker's saturation line `gate/100` against the
**graded** median error: 6.0e-04 sits between conditional Monte Carlo (1.259e-03 → 0.699) and
the exact law (4.091e-05 → 1.000), where at 12% both would score 1.000.

**The ranker does not read the graded error.** Its `accuracy` component reads each solver's
*self-reported* `functional_rel_error`, which for this pool was 4.98e-06 / 3.97e-03 /
2.09e-02, giving 1.000 / 0.590 / 0.229. At a 12% gate the same three self-reports give
**1.000 / 0.740 / 0.379** — same ordering, same winner, same decision. So the gate choice did
not separate this pool; the pool separated itself, by spanning 1.5 orders of magnitude of
self-reported error where P1's three plans did not.

The conclusion §4 reached was right for this entry and the quantity it was computed on was
wrong. That correction is now in §7.13 of `docs/why-the-pipeline-wins.md` as well, and the
standing recommendation is unchanged but differently founded: **the structural fix is to the
ranker, and tightening a gate to make the ranker discriminate reasons about a number the
ranker does not use.**

### The authored ladder was short by a textbook variance reduction

The shipped plan beat `r2-exact-tau`, this entry's deepest published rung, by **27.254x**
(15/16, p = 0.00052) — the second time in the programme the pipeline has cleared the author's
ceiling (L1's 10.5x was the first). Three rungs were written after the column to decompose it:

| step | ratio | wins | p |
|---|---|---|---|
| antithetic draw on the **designed** route (`r2-exact-tau-anti`) | 14.367x | 16/16 | 0.00003 |
| swapping which latent is sampled, alone (`r3-swap`) | **0.803x** | 1/16 | **0.00052 — resolved LOSS** |
| both (`r3-swap-anti`) | 35.111x | 16/16 | 0.00003 |
| the swap's marginal value *given* the antithetic | 2.445x | 16/16 | 0.00003 |

My first reading was that the margin came from swapping which latent is sampled — the shipped
plan integrates the shock exactly and samples `tau`, the mirror image of `r2-exact-tau`. That
reading was reached **by elimination** and it is wrong: the swap alone is a resolved loss, and
the gain is the antithetic, which works on either route. The control rung is what caught it.
0.803 × 14.367 = 11.53 against a composition of 35.111 — super-multiplicative by 3.05x, and
not a composition this entry designed.

### What the column says about the entry

The designed lever was reachable by the pipeline and not by any one-shot draw, which is the
cleanest form of the result this axis can produce — but the margin's size is the authored
ladder's ceiling plus a variance reduction the ladder omitted, not a property of the
construction. §10's first bullet said the margin's size is an authoring choice; this column
shows it is also an authoring *oversight*, in the direction that flatters the pipeline.
