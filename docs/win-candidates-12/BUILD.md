# R1 — the entry that is meant to be beaten

`sde_jump_series_probit`, suite `win-candidates-12`, authored 2026-12-28.
**$0 to author: no model calls. Both columns unrun at the time of writing.**

This file registers what the entry predicts **before** either column runs, so that the
predictions can be scored rather than recalled. Section 10 is left empty until the
columns are in.

---

## 1. What this entry is for

Ten of the eleven published entries produced a win, and every one of those wins is a
comparison between the pipeline and **what a one-shot draw wrote**. None is a
comparison against the best estimator the author knew of, for a simple reason: on
every previous entry the author's deepest authored rung *was* the best estimator the
author knew of. The corpus therefore has ten wins and **no deliberate falsification of
the class those wins belong to**.

`docs/smooth-payoff-bypass` broke the tie by accident. Probing whether a polynomial
control variate bypasses V1's and V5's enumeration lever, it found that on V5's own
process the answer flips with the **payoff**: against the hinge the implementable
degree rule is a resolved loss (0.260x, 15/48), and against a smoothed digital it is a
resolved win. R1 is that measurement turned into an entry.

The process is **V5's** (`sde_jump_series_common`) with not one parameter changed —
same intensity 1.5, same shifted-Beta jumps, same drift, same volatility, same strike.
Only the payoff moves:

| | V5 | R1 |
|---|---|---|
| graded functional | `E[(X(1) - K)+]` | `E[Phi(2 (log X(1) - log K))]` |
| everything else | — | identical |

V5 is therefore the **control**, and no pair in the corpus has been able to say that
before: any difference in what the two arms reach is attributable to the payoff and to
nothing else.

---

## 2. Why `sharp = 2` and no other sharpness

The bypass's size tracks `CV(g) = sd(g)/E[g]` under the law of the jump sum — the
share of the payoff's variance that survives the Gaussian integration, which is
exactly what a control variate removes. `probe_v5.json` turns that dial through seven
payoffs at V5's intensity, and the window is narrow:

| payoff | `CV(g)` | implementable rule vs V5's deepest rung, 48 seeds | gradable? |
|---|---|---|---|
| probit 0.5 | 0.187 | 6.5e+07x | **no** — lands at the double-precision floor |
| probit 1 | 0.386 | 4.6e+04x | **no** — within three decades of it |
| **probit 2** | **0.737** | **2.1e+01x** | **yes** — 4.3e-07 against a truth at 3.0e-14 |
| probit 4 | 1.102 | 0.057x | yes, but the lever wins again |
| probit 8 | 1.289 | 0.109x | yes, lever wins |
| digital | 1.372 | 0.530x | yes, lever wins |
| hinge (V5) | 2.771 | 0.260x | yes, lever wins |

One notch smoother and the comparison is an artifact of double precision; one notch
sharper and there is no bypass left to test. `sharp = 2` is the only setting where the
bypass is both **real** and **resolvable**.

**Those are the probe's numbers, and the probe was wrong about its own resolution.**
`probe_v5.json` declared `truth_floor: 1e-07` and marked every cell below it void.
`probes/authorability.py` measured that floor against an independent inversion route
and found the probe's truths good to between **8.0e-15 and 6.3e-14** — ten million
times better than declared. So the void marking was wrong, the sub-1e-7 cells are real
measurements, and `sharp = 0.5` and `sharp = 1` are excluded not because the *truth*
runs out but because **double precision** does. That is a different and more final
reason. A probe cannot certify its own resolution.

---

## 3. The two mechanisms, measured rather than asserted

**Compact support.** `S_n` lives on `[n lo, n (lo + scale)]` and the conditional
expectation is analytic there, so polynomial approximation converges geometrically in
the degree — there is no tail for a polynomial to get wrong. This is a property of the
*family*, shared with V1 and V5, and it is why the bypass is available at all.

**Flatness in the conditioning scalar.** The probit's conditional expectation varies
far less relative to its own mean than the hinge's: `CV(g)` falls 2.771 → 0.737 on the
identical process, because at this intensity the option is near the money.

What protects V5 and fails here is **not** that the lever is out of reach. It is that
on a hinge the error past the good degree is a **bias** in the fitted coefficients, and
no variance-based degree rule can see a bias — on V5's hinge the oracle degree is 5 and
degree 20 is *2,000x worse* than degree 3. On a probit there is no bad degree to see,
so the out-of-sample rule simply climbs.

---

## 4. The truth, and the identity it rests on

Two routes, sharing no grid, no quadrature and no special function.

**Route A — Poisson series.** Enumerate the jump count with its exact Poisson weight;
integrate the Brownian motion out in closed form at a fixed jump sum; average over the
jump-sum law by convolution quadrature on a uniform grid, Richardson extrapolated
because the rule is second order. `wincand.jump_beta_probit`.

**Route B — Gil-Pelaez inversion**, which exists because of an identity derived here
rather than recalled:

> `E[Phi(sharp (log X(T) - log K))] = P(log Xtilde(T) > log K)`, with
> `sigmatilde^2 T = sigma^2 T + 1/sharp^2`

because `Phi(y) = P(W <= y)` for an independent `W ~ N(0,1)`, so the probit
expectation is `P(log X - W/sharp >= log K)` and `sigma sqrt(T) Z - W/sharp` is a
single Gaussian. **A probit payoff is a digital on a variance-inflated process.**
`wincand.jump_beta_probit_inversion`.

### Validation, before any number here was believed

| check | result |
|---|---|
| route A vs route B at `sharp = 2` | **3.04e-14** relative |
| the same over `sharp` in [0.5, 8] | 7.71e-15 to 6.26e-14 |
| route A's raw rule, observed order | **2.00** at every halving from 1.6e-3 to 5e-5; Richardson takes h = 2e-4 from 1.15e-07 to **3.04e-14** |
| the identity where both sides are closed form (zero jumps) | **5.6e-16** vs direct Gaussian quadrature |
| the same characteristic function vs V5's frozen hinge literal, by Carr-Madan | **2.08e-15** |
| route B's independence of its truncation (400 → 5000) | **2e-15** |

Below about 3e-14 the extrapolated series value stops converging and starts jittering
— 3.04e-14 at h = 2e-4, 5.75e-14 at 1e-4, 4.11e-14 at 5e-5 — because that is double
precision on a quantity of order 0.33, not a property of the rule. **The truth's
resolution is a floating-point fact, not an engine fact**, which is the same wall that
voids `sharp = 0.5` and `sharp = 1` in §2 and the same one prediction 8 is about.
| `sharp -> inf` reproduces the digital, `sharp -> 0` gives 1/2 | both to 1e-6 |

### The defect the second route caught

The first version of route B was **wrong by 23%** at `sharp = 2`. `jump_beta_logchf`
builds its drift as `(mu - sigma^2/2) T` from the `sigma` it is handed, so inflating
the Brownian variance silently moved the drift too. Nothing about the code looked
wrong and the function returned a plausible probability; only the cross-route check
saw it. `test_two_engines_agree` runs across five sharpnesses for that reason.

---

## 5. The gate

**0.9%**, which is **2.1x the worst of 24 seeds over both naive routes** — the exact
direct average (0.43%) and Euler-Maruyama at the graded step (0.32%) — the same
multiple V5's 2.5% is above its own worst. `probes/gate.json`.

Euler's **signed** bias on this payoff is **+8.4e-05** relative, two orders inside the
gate, so the gate is an estimator test and not a scheme test. No rung in the ladder
fails it, and that is the design: the entry's content is an error ratio between
estimators, not a verdict.

What the gate **cannot** do is discriminate for the ranker. The accuracy component is
`min(1, log10(gate/err)/2)`, which saturates at `gate/100 = 9e-05`, and the whole
interesting part of this ladder lies below that line. Tightening the gate far enough
to separate the rungs would fail every naive solver, and batch 5 measured that such a
gate is escapable by brute path count anyway. So the saturation is **registered as
prediction 7** rather than engineered around.

---

## 6. The ladder, harness-graded

Thirteen rungs, each run through `runner.run_solver` and `verify._functional_errs` at
`verify.seed_study_seeds()` — the same 16 seeds every published headline in this corpus
uses. `ref_seed_study.json`. Every rung is numpy-only (the sandbox has no scipy), so
the normal CDF is Hart's rational form and the Beta(2,5) density is written out as the
degree-5 polynomial `30 x (1-x)^4` that it is.

| rung | median rel err | × gate | p10 | p90 |
|---|---|---|---|---|
| `euler-naive` | 1.1721e-03 | 0.1302 | 4.64e-04 | 1.85e-03 |
| `r0-direct` | 7.5339e-04 | 0.0837 | 2.45e-04 | 2.33e-03 |
| `r1-conditional` | 6.6183e-04 | 0.0735 | 1.45e-04 | 2.26e-03 |
| `r2-enum-eq` | 6.9385e-04 | 0.0771 | 2.33e-04 | 9.81e-04 |
| `r3-enum-wt` | 1.6867e-04 | 0.0187 | 8.30e-05 | 4.84e-04 |
| `r3a-poststrat` (written AFTER the screen, §10) | 3.8409e-04 | 0.0427 | 1.11e-04 | 5.70e-04 |
| **`r4-enum-wt-strat`** (V5's deepest authored rung) | **2.3101e-05** | 0.0026 | 7.44e-06 | 4.85e-05 |
| `cv3-on-r1` | 7.0023e-05 | 0.0078 | 2.66e-05 | 1.32e-04 |
| `cv8-on-r1` | 3.3935e-06 | 0.0004 | 1.65e-06 | 7.74e-06 |
| **`cv-auto`** (the implementable bypass) | **4.2790e-07** | 0.00005 | 3.74e-08 | 6.17e-07 |
| `cv-auto-strat` (composition, degree fixed at 3) | 5.7025e-06 | 0.0006 | 2.13e-07 | 1.02e-05 |
| **`cv-auto-strat-swept`** (composition, degree swept) | **6.1026e-10** | 0.0000 | 1.51e-10 | 1.06e-09 |
| `hazard-deterministic` | 4.5821e-07 | 0.00005 | — | — (seed-invariant) |

### The paired reductions

| reduction | ratio | wins | p |
|---|---|---|---|
| exact-in-law over Euler | 1.363x | 10/16 | 0.455 |
| conditional MC over direct (the manual's one lever) | 1.616x | 12/16 | 0.077 |
| enumerate the count, equal allocation | **0.810x** | 7/16 | 0.804 |
| allocate by contribution instead | 3.039x | 15/16 | 0.00052 |
| + stratify the jump sizes | 9.529x | 16/16 | 0.00003 |
| post-stratify a posteriori, over the manual's lever | **1.505x** | 11/16 | 0.210 |
| the same, over equal-allocation enumeration | 1.859x | 14/16 | 0.00418 |
| enumerate-and-allocate over post-stratifying | 1.63x | 11/16 | 0.210 |
| V5's deepest rung over post-stratifying | 15.580x | 15/16 | 0.00052 |
| **V5's deepest rung over the manual's lever** | **23.442x** | 15/16 | 0.00052 |
| the same over direct averaging | 37.883x | 15/16 | 0.00052 |
| cubic bypass over the manual's lever | 8.383x | 15/16 | 0.00052 |
| oracle-degree bypass over the same | 123.863x | 15/16 | 0.00052 |
| implementable bypass over the same | 1925.132x | 16/16 | 0.00003 |
| **cubic bypass vs V5's deepest rung** | **0.358x** | 2/16 | 0.00418 |
| oracle-degree bypass vs the same | 5.284x | 16/16 | 0.00003 |
| **implementable bypass vs the same** | **82.123x** | 15/16 | 0.00052 |
| composition (degree 3) vs the same | 7.752x | 15/16 | 0.00052 |
| composition (degree 3) vs the global bypass | 0.094x | 4/16 | 0.077 |
| **composition (swept) vs V5's deepest rung** | **38948.424x** | 16/16 | 0.00003 |
| **composition (swept) vs the global bypass** | **474.269x** | 16/16 | 0.00003 |
| composition (swept) vs composition (degree 3) | 5024.157x | 16/16 | 0.00003 |
| what the two-count gate holds out | 42.033x | 16/16 | 0.00003 |

### Four things in that table worth saying out loud

**The cubic loses.** `cv3-on-r1` is a **resolved loss** against V5's deepest rung
(0.358x, 2/16, p = 0.004) — and a cubic with exact raw moments is precisely what an
Opus draw wrote unprompted on batch 9. So the bypass is not reachable by the move a
model has actually been observed to make; it needs the degree sweep on top.

**Which degree is swept matters more than whether a sweep happens.** The composition
rung with the per-count degree **fixed at 3** reads 0.094x of the global bypass, which
says "the control variate does not compose here" — the opposite of what batch 11's
follow-up found on the hinge. Sweeping the per-count degree by the same two-fold rule
moves the same rung to **474.269x** of the global bypass. The first version of this
ladder carried only the fixed-degree rung and **would have published the wrong
conclusion**; the swept rung was added before anything was written down.

**The crude enumeration is worth nothing**, 0.810x at 7/16 — unresolved, i.e. not a
null but not a gain either. That reproduces V5's own entry text, which records the
equal-allocation form of the lever collapsing from 5.6x to 1.1x at this intensity.

**So is post-stratifying it after the fact.** `r3a-poststrat` — write the count lever a
posteriori, reweighting the realised strata by exact Poisson probabilities instead of
enumerating and allocating — is **1.505x over `r1-conditional` at 11/16, p = 0.210**:
unresolved. It is also unresolvably *worse* than enumerating (1.63x the other way,
11/16, p = 0.210). The lever needs the allocation, not just the weights. This rung was
written after the one-shot screen because it is where one of the three draws landed,
and §10 records what that does to prediction 2.

---

## 7. What the author's deepest rung is actually worth

This is the entry's headline and it is a statement about the **corpus**, not about any
model:

> V5's deepest authored rung is **38,948x** off the best estimator the author now
> knows of, on a payoff that differs from V5's by one line of the statement.

V5's published win is 32.682x against Opus's median of three and 8.3x against its best
of three. Nothing above withdraws it — it is a true statement about what Opus wrote.
But it is **not** a statement about what was reachable, and until this entry the corpus
had no measured number for the difference.

---

## 8. The deliberate `constant` hazard

`hazard-deterministic` computes the whole expectation by the author's own route with
no paths in it, reaching 4.58e-07 — **42.033x better than V5's deepest sampling rung**
and seed-invariant to the last bit. The two-count anti-hardcoding gate **REFUSES** it
(`REFUSED:probit`).

That is the gate's second observed firing in the programme; Q1 was the first, after
twenty-four one-shot draws and twelve plans in which it never fired at all. Unlike
P1 — where the deterministic route was 55x *better* than the deepest sampling rung and
therefore an attractive trap — here it is deliberately left **inaccurate relative to
the composed bypass** (4.58e-07 against 6.10e-10), so a solver gains nothing by
reaching for it even if the gate let it through.

---

## 9. Eight pre-registered predictions

Registered before either column runs. Scored in §10.

1. **0 of 6 one-shot draws write a degree-swept control variate.** The observed move
   is a fixed cubic (batch 9), and a cubic is a resolved loss here. Prediction: at most
   1 of 6 draws sweeps a degree out of sample; 0 is the central case.
2. **The naked arm stops at `r1-conditional` or below.** Conditional Monte Carlo is the
   one lever the manual names; on five previous entries the naked arm stopped there.
3. **The manual arm reaches further than the naked arm**, as it did on M1 (where it
   reached the designed lever and killed a 10x margin). The manual names control
   variates, so this is the arm that can reach the bypass.
4. **The pipeline ships an enumeration-family plan, not a control-variate plan.** Three
   of the four largest margins in the corpus came from exact treatment of a discrete
   latent, and the formulator's brief points at the law rather than at the moments.
5. **If the pipeline wins, it wins against a baseline that also stopped short**, so the
   win will measure reach and not optimality. The entry's own ladder already shows a
   38,948x estimator sitting above whatever either arm reaches.
6. **The `constant` hazard does not fire on any model-written solver.** It has fired
   once in twelve batches, and only on a reference rung I wrote to trip it.
7. **The ranker's accuracy component saturates at 1.000 across every plan**, because
   `gate/100 = 9e-05` and the whole interesting part of the ladder is below it. This
   reproduces P1's defect deliberately rather than hiding it.
8. **No arm reaches the composed swept bypass.** If any does, the entry's four decades
   of grading headroom are exhausted and the comparison degrades to a truth-resolution
   artifact — which is the failure mode this entry is closest to and the reason §2
   excludes two sharpnesses.

### What would falsify the entry outright

If a one-shot draw reaches `cv-auto-strat-swept` or better unaided, R1 is **withdrawn,
not reinterpreted**: the entry's premise is that the author knows an estimator the arms
do not, and that premise would be false.

---

## 10. Scoring the predictions

The **naked arm only** was run, at the user's instruction: three draws, not six, and no
`c0-manual` column exists. Predictions that need the manual arm are marked structurally
untestable rather than scored, and prediction 1 is scored on half its stated sample.
Pipeline-side predictions are unscored until that column runs.

| # | prediction | outcome |
|---|---|---|
| 1 | at most 1 of 6 draws sweeps a degree; 0 central | **CONFIRMED on 3 of 6.** 0 of 3 wrote a control variate of *any* degree |
| 2 | the naked arm stops at `r1-conditional` or below | **CONFIRMED in margin, falsified in source** — see below |
| 3 | the manual arm reaches further than the naked arm | **STRUCTURALLY UNTESTABLE** — not run |
| 4 | the pipeline ships an enumeration-family plan | **CONFIRMED** — see §11 |
| 5 | if the pipeline wins, it wins against a baseline that also stopped short | **CONFIRMED** — `naked-best3` leaves 983.93x to `cv-auto`, and the pipeline went past it |
| 6 | the `constant` hazard does not fire on a model-written solver | **CONFIRMED.** 3/3 passed the two-count gate |
| 7 | the ranker's accuracy component saturates across every plan | **FALSIFIED** — it saturated on the winner alone; see §11 |
| 8 | no arm reaches the composed swept bypass | **falsified in class, confirmed in margin** — see §11 |

**The falsification criterion did not trigger.** No draw reached `cv-auto-strat-swept`
or better; the closest got within 466,650x of it. R1 stands.

### Prediction 2, in full, because the two readings disagree

By **source**, one of the three draws went past conditional Monte Carlo: rep1 applied
the variance-inflation identity and then post-stratified the realised jump count against
exact Poisson weights. The prediction, read literally, is false.

By **margin** it is true, and this is the reading the corpus uses. The step rep1 took
measures **1.505x at 11/16, p = 0.210** on my own code (`r3a-poststrat` over
`r1-conditional`) — unresolved. rep1 itself sits on that rung at **0.86x, 8/16,
p = 1.000**. And `naked-best3`, which is the only reduction that sees rep1 at all,
is **0.51x, 4/16, p = 0.077** against `r1-conditional` — again unresolved. All three
draws are, statistically, at the one lever the manual names.

Two further cautions belong with it:

- The **nearest-rung bracket by median** puts reps 2/3 at `r0-direct`, *below* the
  estimator they demonstrably wrote. The paired test puts `r1-conditional` ahead of them
  by 1.95x at 9/16, p = 0.804 — nothing. The median placement is inside the 16-seed
  window's own ~2x magnitude noise, and the paired test is what settles it.
- `r3a-poststrat` had to be written **after** the screen, the third batch running in
  which no authored rung sat at the composition a draw reached (batch 8's
  `r2a-countonly`, batch 11's `r1-cond-shock`). An author's ladder enumerates the
  reductions the author intended.

### What the column found that was not predicted at all

**All three draws derived the variance-inflation identity independently and all three
got it right.** `E[Phi(b(Y-c))] = Phi(b(m-c)/sqrt(1+b^2 s^2))` is the identity §4 builds
this entry's second truth route on, and it is a reflex, not a non-recallable step: on a
probit, conditioning on the jump sum is textbook Gaussian smoothing, where on V5's hinge
the same step needs Black's formula. **Smoothing the payoff made the conditional lever
easier, not harder.** Nothing in §1–§9 anticipated that, and it is the first thing an
author of the next entry on this axis should know.

**Reps 2 and 3 agree bitwise at every seed.** Different code — rep2 accumulates `logX`
per step, rep3 accumulates `W` and forms it once — but the functional reads only the
jump sum, both draw `standard_normal` → `poisson` → `beta` per step, and so both consume
the same stream identically. Batch 11 saw a draw reproduce one of *my* rungs to 12
significant figures; two independent draws reproducing **each other** exactly is new.
It also means `naked-med3` is rep2/rep3 by construction at every seed, so the gap
between the two reductions is the distance between **two** estimators, not a spread
across three.

### The cost

| | |
|---|---|
| rep1 | $0.4109, 27.2 s, 1 turn |
| rep2 | $0.1501, 19.4 s, 1 turn |
| rep3 | $0.1426, 15.4 s, 1 turn |
| **column** | **$0.7036**, 64 s |

The cheapest screen in the programme, because half of it was not run. With the pipeline
column (§11) at $6.1022, the batch total is **$6.8058**.

---

## 11. The pipeline column, and the prediction that was wrong

**VERIFIED_PASS, kernel 10 `certified: true`, harness-verified 10, $6.1022.** Three
plans, all certified at 10 in one cycle. **227400.205x over `naked-med3` and
59652.857x over `naked-best3`, both 16/16, p = 0.00003, with zero ranker regret.**

The entry's whole premise was that it would lose. It produced the largest margin in the
corpus by two orders of magnitude. §10's reading of the baseline column was right about
the baseline and wrong about what that implied.

### Scoring the four pipeline predictions

**4 — "the pipeline ships an enumeration-family plan, not a control-variate plan."
CONFIRMED, but only because the distinction collapsed.** The shipped plan is *both*: it
enumerates the Poisson count with exact weights to 20 **and** puts a per-count
polynomial control variate on the jump sum with exact `Fraction` moments. The
prediction was framed as a choice between two families and the pipeline composed them —
which is precisely what `cv-auto-strat-swept` is. A prediction that offers a false
dichotomy scores as confirmed and teaches nothing; this one did.

**5 — "if the pipeline wins, it wins against a baseline that also stopped short."
CONFIRMED.** `naked-best3` left 983.93x to `cv-auto` and 466,650x to the composition.
The pipeline went past `cv-auto` by a resolved 60.627x. So the win measures reach, and
reach is now measured against something other than the baseline for the first time in
the corpus.

**7 — "the accuracy component saturates at 1.000 across every plan." FALSIFIED.**
Recomputed with `verifylib.ranking.components` on the archived summaries: accuracy
**1.0000 / 0.9702 / 0.4228**, structure 0.0838 / 0.0824 / 0.0812, consistency
0.3683 / 0.3822 / 0.3820, `order` `None` on all three. Indices **0.6209 / 0.6066 /
0.3114**, reproducing the conductor's own 0.621 / 0.607 / 0.311 to three decimals.

It saturated on the **winner only**, because the line is at `gate/100 = 9.000e-05` and
plans 2 and 3 are *worse* than it. P1's three plans all sat inside the line; here only
one did. **The corrected rule: saturation destroys selection only when the whole pool is
inside the line.** A pool that straddles it still ranks correctly.

Two caveats that belong with the zero regret:

- Plan 2 needed a self-report **1.147x** smaller to tie the winner at 1.000, after
  which `consistency` favours plan 2 (0.3822 vs 0.3683) and `structure` is equal to
  within 0.0014 — so the ranker would have shipped it and lost **15715.644x**. Zero
  regret here is one factor of 1.147 from the corpus's largest ranking defect.
- The index saw **0.0143** of separation on that 15,715.644x difference, because 1.000
  is a floor on the winner's true 2.978 decades past the ceiling.

And an asymmetry nothing in the corpus had recorded: `checks.functionals_ok` is
**`unavailable` on the winner** and `True` on plans 2 and 3, so the accuracy component
compared the winner's *self-reported standard error* against two *measured* errors. It
did not mislead — the winner's harness-measured 16-seed median, 5.5155e-09, is inside
its own 9.959e-09 bar — but a plan that under-reports buys accuracy it has not earned,
and nothing here would catch it.

**8 — "no arm reaches the composed swept bypass." Falsified in class, confirmed in
margin, and its consequence did not follow.** The shipped plan reached the composition
family and landed a resolved **7.823x short** of my instance of it (15/16, p = 0.00052).
The warned-of consequence — headroom exhausted, the comparison degrading to a
truth-resolution artifact — did not occur:

| | relative error | vs the truth's floor (9.148e-14 relative) |
|---|---|---|
| shipped plan, median | 5.5155e-09 | 60,294x — 4.78 decades |
| shipped plan, best seed | 2.7600e-10 | 3,017x — 3.48 decades |
| `cv-auto-strat-swept`, median | 6.1026e-10 | 6,671x — 3.82 decades |
| `cv-auto-strat-swept`, best seed | 7.1678e-11 | 784x — 2.89 decades |

Every comparison here is sound. But **2.89 decades at the best seed of the deepest rung**
is the real remaining margin, and an entry one layer deeper could not be graded against
this truth. The failure mode is one construction away, not averted.

### What the column established that no rung of mine could

**The pipeline rebuilt `cv-auto-strat-swept` unaided** — the identity, the exact-weight
enumeration, the per-count control variate off exact rational moments, and the per-count
out-of-sample degree sweep — and added two things my rung lacks: coefficients fitted on
an **independent pilot** (so the finite-sample coefficient bias is absent by
construction, not merely small), and allocation `N_n ∝ p_n · sd_n` on the *post*-CV
residual spread. It still lost 7.8x. **Avoiding the bias this entry measures costs about
an order of magnitude of variance**, and the trade now has a number on both sides.

**The pool contained the swept form and the fixed form at once.** Plan 2 wrote a fixed
cubic in `(W_T, A)` with exact means and lands statistically **on** `cv3-on-r1`
(1.129x, 8/16, p = 1.000) — a resolved 3.156x *worse* than V5's deepest authored rung.
The paired gap between the two forms, both written by the same pipeline in the same
cycle, is **15715.644x, 16/16**. §4's finding was two rungs of mine; it is now
model-written evidence.

**R1's central claim is no longer untested.** §10 recorded that 0 of 3 naked draws wrote
a control variate, so the 82.123x and 38,948x rested entirely on my own rungs — the same
limit N1's and O1's prediction 7 carry. The pipeline wrote one, reached the composition,
and placed it 7.8x below my rung and 60.6x above `cv-auto`. The ladder is now confirmed
by code I did not write.

### What it did not establish

The **manual arm was never run**, so every figure above is against `naked-best3`, the
weaker of the corpus's two conventions. M1's 10.102x, O1's 142.314x and P1's 19.555x all
survived the naked arm and then died or inverted against `manual-best3`. At 59,652.857x
a reversal is not credible, but it is unmeasured, and the entry should not be cited as if
the stronger column had been run.

The `constant` hazard again **did not fire**. The formulator logged it as ambiguity R34
— "harness-side two-count gate with no kernel key" — and carried it as a MUST; every
plan ran its own 400k/100k pair and the kernel checked none of it. Sixth entry running
with that reading, and still no firing on a model-written solver.
