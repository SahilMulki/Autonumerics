# Win candidates, batch 4 (suite `win-candidates-5`)

> **Superseded in part by [`BUILD.md`](BUILD.md) (2026-12-12).** This document is the
> **pre-registered** proposal and has deliberately not been edited since: three of its
> predictions turned out wrong, and a proposal rewritten after the fact is not a
> prediction. V1, V5 and U2 were built; V5's role changed, U2 was rebuilt twice, and
> V2/V3/V4/U1 were not built. Read `BUILD.md` for what the build measured.

Proposed 2026-12-11, after `../win-candidates-unrun/` closed the programme at **16 entries
run, 96 of 96 one-shot draws passing, and two resolved wins** — C2 (96.4x / 126x vs Opus
median-of-3, 48.2x / 63.2x vs its best-of-3, replicated) and D04 (2.409x vs Opus median,
13/16 seeds, p=0.021).

Written for the programme record: seven proposed entries, five shaped like the two wins
and two built to be failed. This document records the proposal *as proposed* and, in §2,
the **design probes already run** — §18's calibrate-before-you-measure rule, applied to
authoring rather than to gates. Four candidate constructions were killed by those probes
before a dollar was spent, and the two that survive carry measured headroom.

---

## 1. What the two wins actually have in common

Neither win is an accuracy win on the mathematics. Both are **estimator** wins, and the
record is explicit about it in both cases:

| | C2 | D04 |
|---|---|---|
| graded quantity | terminal moments + a time average of fractional GBM | terminal moments of a Lamperti-route control |
| the pipeline's winning move | stratify the one Gaussian that determines the moments; integrate the path interior out analytically | elect a transformed, weak-order-2 scheme over the reflex one |
| where the margin lived | **variance of the estimator** (headroom 1.02x i.i.d. → 96.4x stratified) | draw-to-draw spread of the one-shot (3-draw spread 21.5x the harness margin) |
| what closed the other axis | the path law is exactly samplable, so there is **no bias axis** | the structural error survives refinement (22.5% at `dt`, 20.4% at `dt/8`) |

The unifying property, and the organising principle of this batch:

> **The pipeline wins on the one axis it can measure without ground truth.** Estimator
> variance is self-measurable — a seed study, a path-count ladder and `functional_se`
> all see it, and `rank` can act on it blind. Bias is not. So put the whole margin on
> the variance axis and close the bias axis by construction.

This also explains the 14 deaths. Every authored trap so far lived on the bias axis —
wrong generator, wrong calculus, wrong step — and bias is exactly what a single blind
draw either gets right (batches 1 and 3: it was answered) or removes for free (batch 2b:
substepping). `forced-step-not-enforceable` and `generator-derivation-not-a-gap` are two
readings of one fact: **a one-shot's reflexes are good enough on the bias axis and
nothing on the variance axis.** Batch 2b's killer becomes this batch's premise — let them
substep; if the base is exactly samplable, substepping buys nothing at all.

### The lever that is not in the manual

`references/sde_manual.md` names exact and moment-matched sampling (rules 0, 0c),
conditional Monte Carlo / Rao–Blackwellisation (rule 0b), and antithetics and control
variates (rule 4). Verified by grep, it contains **no occurrence of** `stratif`,
`quasi-monte`, `sobol`, `quadrature`, `importance`, `tilt`, `likelihood ratio` or
`girsanov`. Rule 4 goes further and tells a pool *not* to spend a plan slot on variance
reduction ("a variance-reduced copy is not a third plan").

So the levers below split cleanly:

* **named, and therefore available to the manual-armed baseline too**: conditional MC,
  control variates, antithetics. Rule 0b's own measured note says conditional MC appeared
  in *zero of thirty* pipeline plans and in **the best unaided model draw** on
  `sde_heston_call_feller` — i.e. the named levers favour the one-shot's lottery. Avoid
  building an entry whose only lever is one of these, and avoid the shape
  `verifylib/pool.py` detects.
* **unnamed**: stratification, QMC, quadrature over a latent, importance sampling /
  tilting. C2's winning plan used the first of these. These are the levers to build on.

---

## 2. Design probes, run before authoring (all $0, no API spend)

Seven probes, in `probes/`. They measure **available headroom**, not a baseline, so §18's
rule does not bind; they are the authoring analogue of wc4's two pre-checks, and they
killed more candidates than they passed.

### 2a. The governing formula

For an estimator that removes a fraction `rho^2` of the graded quantity's sampling
variance, the error ratio against i.i.d. is `1 / sqrt(1 - rho^2)`. C2's 96x therefore
required `rho^2 = 0.99989`. **That is the bar, and it is far higher than it looks.**

### 2b. Killed: path averages (`probe_lever.py`)

OU, exactly sampled, `A = (1/T) int_0^T phi(X_t) dt` with `phi` a logistic; truth by
deterministic Gauss–Hermite (1-d for the mean, 2-d over all 325 grid pairs for the second
moment), 200k paths, 16 seeds.

| estimator | rel err, mean of `A` | rel err, var of `A` |
|---|---|---|
| i.i.d. | 3.66e-04 | 1.20e-03 |
| stratify the dominant projection | 6.76e-05 — **5.4x** | 2.69e-04 — **4.5x** |
| stratify + full Rao–Blackwell | 1.52e-05 — **24.1x** | 1.03e-03 — **1.2x** |

**A path average self-averages**: the dominant direction explains only `rho^2 = 0.966` of
the variance, so one coordinate is worth 5x and no more. The graded *variance* resists
even full conditioning, because it needs pair-conditioning the inner quadrature does not
supply. **Every occupation-time / time-average design is dead on this measurement**, which
is most of what this batch would otherwise have proposed.

### 2c. Live: tail-dominated payoffs with tilting (`probe_tail.py`)

`E[(X_T - L)+]` on an exactly samplable base, 200k paths, 16 seeds, exact likelihood ratio.

| strike | `P(X > L)` | i.i.d. | tilted IS | headroom | paths i.i.d. needs to match |
|---|---|---|---|---|---|
| 2.5 sd | 6.2e-03 | 2.27e-02 | 1.33e-03 | **17.0x** | 5.8e+07 |
| 4.0 sd | 3.2e-05 | 2.47e-01 | 1.94e-03 | **127.1x** | 3.2e+09 |
| 5.0 sd | 2.9e-07 | 1.00e+00 | 2.46e-03 | **406.5x** | 3.3e+10 |

Two further measurements in the same probe:

* **The brute-force wall is real here, unlike in wc4.** wc4's pre-check killed its own
  Family II because "a scalar 400k-path solve costs milliseconds, so 100x inflation is
  free" — true, but the inflation a tail gate demands is *quadratic* in the error ratio.
  Measured: 1e8 standard normals cost 0.6 s and 0.8 GB, so the 300 s budget tops out near
  5e10 normals, i.e. ~2e9 paths at 25 steps. A 4-sd gate needs 3.2e9 and a 5-sd gate
  3.3e10. **wc4's kill of P3 was too broad: it generalised from a 100x demand to a
  10,000x one.** Build at >= 4.5 sd and inflation cannot reach the gate.
* **The trap inside the lever**: tilting with the `-1/2 theta^2` term dropped from the
  likelihood ratio gives a **99-100% error with a tight confidence interval** at every
  strike. A solver that reaches for the right technique and botches the Radon–Nikodym
  derivative is confidently wrong — and that is a forced-failure mechanism, not a hoped-for
  one.

### 2d. Killed: three non-affine bases (`probe_truth.py`, `probe_cubic.py`, `probe_tanh.py`)

The obvious way to block a closed form is a non-affine diffusion. Measured, all three
candidates fail, each differently, and the three failures delimit a **gradeable window**:

| base | what it does | verdict |
|---|---|---|
| `dX = k(th - X)dt + sig X^1.3 dW` | power-law tail: a "5 sd" strike is still worth 2.4e-03, and the Kolmogorov truth's domain/resolution spread is **0.3-0.8%** | too fat: not rare, and not gradeable at a 1% gate |
| `dX = (a - gam X^3)dt + sig dW` | quartic tail: a 3.5-sd payoff is **1.2e-10** and the truth engine returns negative values at 4.5 sd | too light: the quantity sits under the truth floor |
| `dX = (a - gam X - d tanh(kX))dt + sig dW` | Gaussian-like tail, truth spread 1.5-4.4%; at the graded 25 steps the **Euler tail bias swamps the lever**: headroom 1.1-1.6x, rising to 12.6x only at 200 steps | the bias axis reopens and dominates |

The third is the important one. It is the measured form of the rule stated in §1: **if the
base is not exactly samplable, the discretisation bias of the tail swamps the variance
lever at the graded step** (1.1x against 12.6x, same entry, same strike, 8x the steps). A
variance-axis entry on an inexactly-sampled base is not a variance-axis entry.

### 2e. Live and gradeable: a rare-multi-jump payoff (`probe_jump2.py`, `probe_jump3.py`)

The construction that satisfies both halves at once — exactly samplable *and* no closed
form to recall:

```
X_T = X0 exp( (mu - sig^2/2) T + sig W_T + sum_{i<=N} J_i ),
N ~ Poisson(lam T),   J_i ~ 0.15 + 0.65 * Beta(2, 5)   iid
```

* exactly samplable, so **there is no bias axis at all**: substepping buys nothing;
* `Beta(2,5)` jump sizes, so the N-fold convolution has **no closed form**. This is the
  distinction `no-closed-form` C1 vs C2 turns on: **C1 died to recall** (Sonnet rep3 wrote
  the Gaussian closed form and scored 8.5e-14, putting best-of-3 permanently out of
  reach), **C2 survived because only invention was available**. Merton's and Kou's
  formulas are recall; a Beta convolution is invention. Not `sde_merton_jump_call`, which
  has the textbook series.
* the right estimator is unnamed in the manual: enumerate the Poisson series with exact
  weights, integrate the Gaussian leg out in closed form, and quadrature the jump sum.

**Truth is validated, not asserted** (`probe_jump2.py`): the series against a 20M-path
sample agrees to 1.1e-03 / 2.2e-03 / 5.2e-03 at the three strikes — which is that
sample's own standard error, and it grows with the strike exactly as a Monte-Carlo error
must. The jump-sum densities integrate to 1.000000000000 and their means are exact to 8
digits at every order to `N = 16`.

Headroom at the pinned count (200k paths, 16 seeds, `probe_jump3.py`), with a
deliberately **crude** implementation of the right idea — uniform path allocation across
terms and independently stratified marginals, not quadrature:

| `K` | truth | `P(payoff > 0)` | reflex | enumerate + condition | headroom | paths to match |
|---|---|---|---|---|---|---|
| 1.6 | 3.849e-02 | 1.0e-01 | 7.24e-03 | 1.86e-04 | **39.0x** | 3.0e+08 |
| 2.2 | 8.859e-03 | 2.0e-02 | 1.29e-02 | 1.39e-03 | **9.3x** | 1.7e+07 |
| 2.8 | 2.584e-03 | 4.9e-03 | 3.27e-02 | 2.68e-03 | **12.2x** | 3.0e+07 |
| 3.4 | 8.962e-04 | 1.5e-03 | 3.63e-02 | 4.68e-03 | **7.8x** | 1.2e+07 |
| 4.0 | 3.553e-04 | 5.3e-04 | 7.61e-02 | 4.43e-03 | **17.2x** | 5.9e+07 |

These are **lower bounds**: the truth engine in the same file is the same construction
done properly (quadrature over the convolution rather than stratified sampling) and is
exact to the validation above, so a plan that implements the idea well lands orders of
magnitude below the "enumerate" column.

The table also reads as a **gate dial**, which §3 uses: at `K = 2.2` the reflex estimator
is at 1.29% and a 3% gate passes it — an accuracy margin, the win-candidate shape. At
`K = 4.0` the reflex estimator is at 7.6% and a 2% gate **cannot** be passed by it, while
the enumerating estimator sits 4.5x inside — the forced-failure shape. *Same mathematics,
same truth engine, two gates.*

### 2f. Live, with a caveat: the nested conditional expectation (`probe_nested.py`)

`Q = E[ ( E[g(X_T) | X_{T/2}] - kappa )+ ]`, exactly sampled OU, `g` smooth and curved,
200k outer paths. Truth by two spectral quadratures, machine precision. The inner count
`M` is the solver's own choice — the harness hands it nothing.

| `M_inner` | rel bias, `kappa` mid | rel bias, `kappa` in the tail | bias / reported SE (tail) | truth inside the 2-SE CI? |
|---|---|---|---|---|
| 5 | **+48.4%** | **+370.6%** | 43.3 | no |
| 10 | +24.5% | +148.3% | 25.5 | no |
| 25 | +9.9% | +51.3% | 11.6 | no |
| 50 | +4.6% | — | 9.5 | no |
| 100 | +1.9% | — | 4.0 | no |
| 200 | +0.4% | +3.7% | 1.0 | yes |
| 500 | -0.4% | -1.5% | 0.5 | yes |

Three things are confirmed and one is refuted.

* **The bias is `O(1/M)` and one-signed** — always high, as the hinge's convexity
  requires. Halving `M` doubles it, across two decades.
* **It is invisible from inside the solve.** At `M <= 100` the reported standard error
  excludes the truth by **4 to 76 standard errors**. The estimator is not noisy, it is
  *confidently wrong*, and every self-check a one-shot runs — more outer paths, a second
  seed, a finer step — tightens the interval around the wrong number. This is the only
  mechanism in the programme with that property.
* **Pushing `kappa` into the tail multiplies the bias** (370% against 48% at `M = 5`)
  while shrinking `Q`, so the gate can be placed to fail everything up to `M = 200`.
* **Refuted: the work budget is not a wall.** `M = 500` at 200k outer paths is 1e8 inner
  draws and runs in seconds. So **U1 discriminates on the solver's allocation choice, not
  on feasibility** — unlike U2, where the inflation needed is measured to be past the
  budget. U1 is therefore the weaker of the two breakers, and its prediction below is a
  behavioural claim, not an impossibility claim. It is still worth building, because it
  is cheap and because the confidently-wrong property is unique.

---

## 3. The seven entries

Family V is the win-shaped set (§1's shape, built on §2's two live levers). Family VI is
the pair built to be failed. All seven are scalar or 2-component, `T = 1`, and declare
`state_dimension >= 2` wherever the moments route is graded — see §4 R5.

### Family V — the estimator is the entry

| id | slug | base | graded | lever | measured headroom |
|---|---|---|---|---|---|
| **V1** | `sde_jump_series_moderate` | jump-diffusion, exact (§2e) | `E[(X_T-K)+]`, `K=2.2`, + moments of `(X, A)` | Poisson-series enumeration + conditional Gaussian + jump-sum quadrature | **9.3x** |
| **V2** | `sde_tilted_tail_hinge` | subordinated exact law | a **saturating** hinge `(x-L)+/(1+(x-L))` at 4.5 sd | exponential tilting + stratify the subordinator | **127x** at 4 sd on the clean base; to re-probe on the subordinated one |
| **V3** | `sde_commuting_funnel` | Stratonovich, commuting noise: `X_T = Phi(T, W1_T, W2_T)` exactly | terminal moments + one non-elementary functional | stratify / QMC the 2-d funnel: averaging becomes quadrature | 1000x+ available (`rho^2 = 1`); **highest recall risk**, see §5 |
| **V4** | `sde_gamma_subordinated_tail` | Gamma subordinator, exact | tail functional | stratify the subordinator — enumeration is *unavailable*, the latent is continuous | to probe; **mechanism control**: is the win about the discrete latent or about rarity? |
| **V5** | `sde_jump_series_common` | V1's base at `lam T = 1.5` | same functional, matched gate | — (reflex is already near-optimal) | **~1x by construction: the negative control** |

**One calibration hazard, named before it bites.** The numbers in §2e are medians over
16 seeds, and a gate frozen against a median will fail correct solvers in the tail of
the seed distribution. wc4's closest call was exactly this: a *correct* Opus solver at
10.66% against a 12% gate, which the calibration pass is the only reason did not record
as a false FAIL. Every gate here must be frozen against the **p90 of the reflex
estimator's own 16-seed distribution**, not its median — for V1 that means re-running
`probe_jump3.py` with the per-seed values retained, which it already computes and
currently reduces away.

V1 and V5 are a matched pair in the D01/D03 spirit, on the **rarity** axis rather than the
presentation axis: identical mathematics, identical truth engine, identical gate shape,
and the only difference is whether the graded quantity is carried by rare events. If V5
also shows a pipeline margin, the margin is not the mechanism — it is the draw lottery,
and the right conclusion is `../selection-ceiling/`'s, not an authoring one.

V3 is the only entry that can reach C2's size, and the only one with C1's death available
to it: a funnel to `(W1_T, W2_T)` is findable, and `sde_kubo_oscillator` is the precedent
where **both arms found the exact pathwise solution and agreed to machine precision**. It
is proposed with `Phi` as a non-elementary ODE flow precisely so that the funnel is an
invention rather than a recall, and it should be built last, after V1 settles whether the
family bites at all.

### Family VI — built to be failed

**U1 `sde_nested_conditional_hinge`.** `Q = E[ ( E[g(X_T) | X_{T/2}] - kappa )+ ]` on an
exactly sampled OU, so every error is estimator bias and none of it is discretisation.
Naive nested Monte Carlo is biased by `~ (1/2) f'' Var / M_inner` and the bias is
**invisible from inside the solve**: more outer paths shrink the reported standard error
*around the biased value*, so self-checking increases confidence in the wrong number.
Truth is two spectral solves (inner `h(y) = E[g(X_T)|X_{T/2}=y]`, outer a kinked
expectation over the law of `X_{T/2}`), machine precision.

wc4 listed this as "the best mechanism of the six" and did not build it, on the grounds
that "a nested conditional expectation is not a functional of terminal paths [and] needs
a new harness route". **That is wrong, and it is why this is cheap**: the answer is a
reported scalar, so `functional_truth` grades it exactly as the route stands today.

Measured in §2f: with `kappa` in the tail, the reflex allocation is **+370% at
`M_inner = 5`, +148% at 10, +51% at 25 and +3.7% at 200**, and at `M <= 100` the
reported standard error excludes the truth by 4-76 SEs. Gate 3%, which fails every
allocation up to `M = 200`. The caveat in §2f stands: `M = 500` is affordable, so this
entry asks whether a one-shot *chooses* a sound allocation, not whether it can.

**U2 `sde_jump_series_subfloor`.** V1's mechanism at `K = 4.0` with the gate placed
**below the measured i.i.d. floor**: reflex 7.6%, enumerating 0.44%, gate 2%. A correct
but naive solver fails it; the statement therefore names the accuracy requirement
explicitly, as a specification rather than a trick.

This is **C1's exclusion argument inverted.** C1 was excluded partly because "the gate
sat below the floor" — and `no-headroom-left-vs-opus` then established that the i.i.d.
floor *is not a floor*: C2 went 1.02x → 96.4x against the same baseline once the floor
was measured with stratification. A gate below the i.i.d. floor is illegitimate only when
no better estimator exists. Here one is measured, 4.5x inside the gate.

It is also **not `sde_dufresne_functional`**, and the difference is the whole legitimacy
argument. Dufresne's variance is *irreducible* at the pinned count (kurtosis ~348, no
technique available, so the entry caps at 6 uncertified and the unresolved retry cannot
be acted on). U2's variance is *reducible, by a measured factor of 17*, and a passing
estimator exists. The entry is hard, not unfair.

---

## 4. The kill screen, extended

wc4's four checks, plus three this batch's probes add. Any `yes` in the first block, or
`no` in the second, and the entry is not built.

| # | check | kills |
|---|---|---|
| K1 | Does the terminal law have a closed form — including the stationary law of any scalar additive-noise SDE run to relaxation? | C1, C2 |
| K2 | Is the discriminator a step-size effect on the moments route? | G01-G03 |
| K3 | Is the required technique named in the manual (rules 0, 0b, 0c, 1, 2, 4, 6)? | batch 1 |
| K4 | Can the gate be met by brute force inside the ungated work budget? | G01-G03 |
| **K5** | Is the graded quantity a **path average**, or otherwise self-averaging? `rho^2 = 0.966` measured, so one coordinate is worth 5x and no more (§2b) | every occupation-time design |
| **K6** | Is the base **inexactly sampled**? Then the tail's discretisation bias swamps the lever at the graded step: 1.1x against 12.6x measured (§2d) | the three non-affine bases |
| **K7** | Is the exact route a **recall** (a named formula) rather than an **invention** (a quadrature or a series)? | C1's best-of-3, and `sde_merton_jump_call` as a template |

Two further requirements, stated as design rules rather than screens:

* **R5 — `state_dimension >= 2`.** wc4's pre-check 1 found that the scalar moments route
  scores the solver's *own reported* moments (`verify.py:705`, explicitly), so a solver may
  draw 10x the handed paths and return a conforming subsample; for `d > 1` the moments are
  recomputed from `terminal_paths` and `_orient_paths` pins the count (`verify.py:714`).
  Every entry here carries a second component so that the hole is closed structurally
  rather than by the observation that 0 of 53 naked solvers used it. **This is the
  condition wc4 named for building its Family II at all** ("P3 becomes buildable only if
  it is made multi-dimensional"), and it costs nothing.
* **R6 — the gradeable window.** The truth engine must resolve the graded quantity at
  least 100x better than the gate. Both failure modes were measured (§2d): too fat and the
  Kolmogorov spread is 0.5-0.8%; too light and the quantity is 1e-10 and the engine
  returns negative values. V1/U2's truth is validated against an independent 20M-path
  sample instead (§2e).

## 4b. What each entry declares

So the harness checks the design rather than taking it on trust:

* `stationary_moments` on every entry, so `sde_vacuity_table` tests rule 6 rather than
  assuming it. V1/U2's second component `A = sum J_i` has an exact compound-Poisson
  mean and variance, which is also the **"the bias axis is closed" control**: every
  solver should pass those two gates, and an entry where they do not is miscalibrated,
  not hard.
* `functional_truth` for the graded tail quantity, with the gate frozen from §2e before
  any screen runs, as D01-D04's were.
* `exact_sampling_components` where the base is exactly sampled — rule 0's declaration,
  which is what keeps a correct exact-law plan from being failed by the order study (the
  measured Andersen-QE defect in the manual's own rule 0).

---

## 5. Pre-registered predictions

In the form §18 requires, recorded before any screen runs.

The honest prior is set by 96 of 96 one-shot draws passing. These predictions are
therefore about **margins**, not about pass/fail, except for Family VI where pass/fail is
the claim.

1. **V1: the screen passes, and the margin appears.** 24 of 24 units PASS at a 3% gate
   (reflex is at 1.29%), and **no naked draw enumerates the Poisson series.** Predicted
   pipeline margin vs Opus median-of-3, 16 seeds: **3-10x**, resolved. Falsified if any
   naked draw enumerates, which would make the lever a recall and close Family V the way
   batch 3 was closed — *answered*, not evaded.
2. **U2: at least 4 of 6 naked draws FAIL**, and every failure is a variance failure with
   a correct estimator. If 6 of 6 pass, one-shot reaches for variance reduction unprompted
   when the gate demands it, and the whole premise of §1 is wrong — which would be the
   most useful single result this batch can produce.
3. **U1: at least 3 of 6 naked draws FAIL** at a 3% gate — i.e. at least half pick
   `M_inner <= 200` — and **every failing draw's reported standard error excludes the
   truth**, so the failures are confident rather than noisy. The second clause is the
   one worth the entry: it is a prediction about the *character* of the failure and it
   is falsifiable independently of the count. Deliberately a weaker count than U2's,
   for the reason §2f gives.
4. **V5 shows no margin** (within the harness margin of 1.0x). If it shows a margin
   comparable to V1's, the margin is the draw lottery and this batch's authoring claim is
   dead regardless of what V1 does.
5. **The cost conclusion does not move.** Every prior column recorded 11-47x the cost of
   the draws it beat. Nothing here changes that, and no prediction is being made that it
   does.

And the one prediction that is not about this batch: because V1/U2/V5 share one truth
engine and one base, the marginal cost of the matched pair and the control is close to
zero. **If Family V dies, it should die cheaply and with its control attached**, which
is the thing batches 1-3 each lacked.

## 6. What to build, in order

1. **V1 + U2 + V5 together** — one truth engine (`probe_jump2.py`, validated), one base,
   three gates. This is the whole argument at minimum cost: a win candidate, a
   forced-failure twin, and a negative control.
2. **U1** — second cheapest; truth is two spectral solves and the mechanism is already
   measured in §2f.
3. **V2 / V4** — need their own headroom probe first; `probe_tail.py` is written and the
   subordinated variants are a parameter change.
4. **V3 last**, and only if V1 lands — the biggest headroom and the highest recall risk.

**Not built:** anything on the bias axis, anything whose graded quantity is a path
average (K5), and anything whose base is inexactly sampled (K6).

## 7. Registration checklist

Its own suite, so that batch 3's recorded 24-unit screen denominator cannot move — the
reason wc4 gave for not adding four more entries to `win-candidates`:

* `benchmark/problems.py` — a `WIN_CANDIDATES_5` list, `PROBLEMS.extend(...)`, and the
  suite accessor next to `win_candidates_4()`;
* `benchmark/setup.py:674` — add `"win-candidates-5"` to `SUITES`;
* `benchmark/tests/test_notable_suite.py:39` and `test_sciml_suite.py:59` — both pin
  `n_by_suite` and `n_total`, and both must move in the same commit;
* ids must be globally unique. wc4's `W01`-`W04` collided with batch 1's `W02`-`W04`
  and the uniqueness test caught it only *after* the screen had run. **`V1`-`V5` and
  `U1`-`U2` are free**: the live id set is `B01-B10, C1-C2, D01-D04, G01-G03, H01-H10,
  M01-M09, N01-N09, P01-P33, S01-S23, W02-W16`, checked before authoring, and no `V` or
  `U` prefix is in use.
