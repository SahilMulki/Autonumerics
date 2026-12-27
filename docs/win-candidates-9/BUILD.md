# O1 — the atomic-lattice entry

`sde_lattice_vol_call`, authored 2026-12-27. Built against the one direction
[`why-the-pipeline-wins.md`](../why-the-pipeline-wins.md) §7.7 leaves open and §7.9
explicitly withdraws a claim to: **a reduction that is not quadrature-shaped.**

Both columns are **unrun**. Everything below cost $0.

---

## 1. Why this entry, and what it is for

N1 settled that composition depth buys reach — three forced reductions put the strongest
baseline 10.62x short of the depth-3 reference and the pipeline took it at 90.672x. But
§7.9's first correction withdrew N1's claim to §7.7's second bullet: its "non-recallable"
shifted-Beta jump convolution turned out to be **worth nothing** once the Poisson count
was summed out (1.24x, 10/16, p = 0.455). The lesson written down there is the design
brief for this entry:

> Design a non-recallable reduction for the step that carries the variance, not for the
> step that is merely unfamiliar.

Both levers in every win so far have been reachable by quadrature over a smooth
one-dimensional density — M1's second latent by a 12x12 Gauss-Legendre tensor, which one
of six one-shot draws wrote unprompted. This entry removes that route by construction:
the volatility's regime component is an **atomic lattice**, and no quadrature rule applies
to an atomic measure.

## 2. The construction

Quarterly volatility on `[0, 1]`, four quarters, and on quarter `k`

    sigma(t)^2 = u_k + 0.10 * theta_k

* `u_k` from a **64-atom lattice** `u_j = 0.0100 + 0.0055 j`, `j = 0..63`, with integer
  weights `w_j = 2 + (j*j mod 23)`;
* `theta_k` with density `10 th (1 - th^2)^4` on `(0, 1)` — L1's latent, whose CDF and
  quantile are elementary so sampling it needs no special function.

Graded on the **variance-triggered call**

    hinge = E[ 1{V(1) >= 0.22} (X(1) - 1.15)^+ ],   V(1) = Int_0^1 sigma(t)^2 dt

The lattice is arithmetic, so `V`'s regime part depends on the configuration **only
through the integer index sum** and its law is the four-fold discrete convolution of
`w` — **253 atoms, exactly rational**, where the configuration tensor has
`64^4 = 16,777,216`. The weights are non-smooth in the index on purpose
(successive-difference RMS is 1.46x the vector's own), which closes the one escape:
replacing the atomic measure by a continuous density and recovering L1's quadrature.

## 3. Three designs measured and discarded first, at $0

Reproducible: [`probes/discarded.py`](probes/discarded.py).

**(i) Lattice + a jump layer, payoff smooth in `V`. Capped at 1.48x.**

| K | lattice share of variance | collapse | `1/sqrt(1-share)` |
|---|---|---|---|
| 1.15 | 0.3076 | 1.20x | 1.20x |
| 1.50 | 0.4638 | 1.37x | 1.37x |
| 1.80 | 0.5438 | 1.48x | 1.48x |

The measured collapse equals the cap to two decimals at every strike. This is §7.2's
`1/sqrt(1 - share)` law again, and the reason is worth stating plainly: **collapsing an
atomic latent exactly IS perfect stratification of it**, so it removes that latent's
variance share and nothing else. Exactness of a new lever is self-limiting.

**(ii) Lattice + a small smooth residual, payoff still smooth in `V`. Bypassed 1,700x
over.**

| `C` | collapse | degree-6 CV in `V` |
|---|---|---|
| 0.05 | 11.81x | **7,019.51x** |
| 0.10 | 5.97x | **10,040.66x** |

`E[V^m]` needs only `E[u^m]`, a 64-term sum over the atoms. **Moments of sums factor
through the components; laws of sums do not.** So a polynomial control variate — L1's
own winning lever — never needs the lattice at all, and the collapse is not load-bearing.

**(iii) A discrete trigger on the regime configuration. Bypassed harder.**

Trigger on `R = #{k : j_k >= j*}`, so the trigger is not a function of `V` and a
polynomial in `V` cannot fit it. It does not help: stratify on `R`, which is Binomial
with an exactly computable `q`, then run a per-stratum polynomial CV in `V` with
**sub-population** moments. Measured **126,688x / 134,679x / 244,299x** against a collapse
worth 11.6x–31.7x. Conditional moments of sums factor too.

**What survives: a threshold on the scalar itself.** A step in `V` cannot be fitted by a
polynomial in `V` at any degree, and `P(V >= v*)` is not a moment, so no moment-based
method reaches it. At the entry's own parameters:

| | |
|---|---|
| lattice collapse alone | 7.28x |
| degree-6 CV in `V` alone | 2.67x |
| degree-12 | 3.22x |
| **degree-20** | **3.33x** |
| CV in `theta` alone | 1.01x |
| **collapse + CV** | **191.45x** |

The bypass **saturates** from degree 6 to degree 20 — the Gibbs obstruction, not a tuning
accident.

## 4. The mechanism, which is new to the corpus

Collapsing the lattice does not merely remove variance: it replaces **one sharp indicator
in `V`** by a **sum of 253 small steps**, which is nearly smooth in `theta`. So the
collapse *regularises the integrand*, and that is why the same control variate is worth
2.56x before it and 12.90x after. Neither half clears an order of magnitude alone and
their product clears two.

This is N1's "partial credit does not exist" finding with a mechanism attached, and it is
symmetric by design rather than inherited from an ordering.

## 5. Truth

Frozen `_LATVOL_HINGE = 8.8920701823662379e-02`. Reproducible:
[`probes/truth_routes.py`](probes/truth_routes.py).

Two of three ingredients carry **no rounding at all**. The lattice weights are an exact
rational (four-fold convolution of an integer vector, denominator 176,319,369,216). The
density of `Theta = sum_k theta_k` is an **exact piecewise polynomial of degree 39**,
obtained in `fractions.Fraction`: the per-quarter density is itself a degree-9 polynomial,
so its four-fold convolution is *written down* rather than approximated on a grid. Only
the outer integral is quadrature, and it is split at the density's knots **and at the
threshold's cut**, so every piece is analytic.

| route | | |
|---|---|---|
| **A** exact rational + split Gauss-Legendre | `8.8920701823662379e-02` | stable to **4.7e-16** over nq = 32–96 |
| **B** FFT grid density, Richardson | `8.8920701816119663e-02` | second order confirmed (ratio **3.893**), **8.5e-11** from A |
| **C** 4M paths, exact in law, lattice collapsed | `0.0889203998` | **z = −0.053** |

Independently of the hinge: the density's total mass is 1 to 1.0e-15, its mean reproduces
the exact rational `4 * 5 * B(3/2, 5)` to 7.5e-16, and the pieces agree at the interior
knots to 2.0e-16 absolute.

The moment gates are closed form and exact — `E[X] = X0 e^{mu T}` because the stochastic
exponential is a martingale, and `E[X^2]` factors over the independent quarters — so, as
in V1/L1/M1/N1, the moment axis stays a pure control. (`Int_0^1 th^n e^{a th} dth` is
computed by its series: the forward recursion amplifies rounding by `n/a`, 360 per step
at `a = 0.025`.)

## 6. The measured ladder

24 paired seeds at the graded 400,000 paths, geometric mean of per-seed ratios with an
exact two-sided sign test. [`probes/study.py`](probes/study.py),
[`probes/study.json`](probes/study.json).

| rung | median rel. err | of the 0.08 gate |
|---|---|---|
| `r0-naive` | 3.215e-03 | 0.0402x |
| `euler-naive` | 2.922e-03 | 0.0365x |
| `r1-conditional` | 8.480e-04 | 0.0106x |
| `r3-cv-only` | 3.323e-04 | 0.0042x |
| `r2-latticecollapse` | 8.518e-05 | 0.00106x |
| `r4-collapse-cv` | 6.595e-06 | 0.0000824x |
| `r5-collapse-strat` | 4.750e-06 | 0.0000594x |
| `hazard-quadrature` | 2.756e-05 | **seed-invariant** |

| gap | probe, 24 seeds | | | harness, 16 shared seeds | | |
|---|---|---|---|---|---|---|
| direct → conditional (the manual's lever) | 3.00x | 18/24 | p = 0.023 | **1.77x** | 11/16 | **p = 0.210 — unresolved** |
| **conditional → CV alone** | 2.56x | 17/24 | p = 0.064 — unresolved | **4.53x** | 14/16 | **p = 0.004 — resolved** |
| **conditional → collapse alone** | 8.62x | 23/24 | p < 0.0001 | **14.02x** | 16/16 | p = 0.00003 |
| collapse → +CV | 12.90x | 23/24 | p < 0.0001 | **11.92x** | 15/16 | p = 0.0005 |
| CV → +collapse | 43.45x | 23/24 | p < 0.0001 | **36.93x** | 15/16 | p = 0.0005 |
| collapse → +stratification | 19.05x | 23/24 | p < 0.0001 | **13.95x** | 15/16 | p = 0.0005 |
| **conditional → collapse + CV** | 111.22x | 24/24 | p = 0.00000 | **167.13x** | 16/16 | p = 0.00003 |
| **conditional → collapse + stratification** | 164.21x | 24/24 | p = 0.00000 | **195.64x** | 16/16 | p = 0.00003 |

All seven real rungs **PASS at score 10** through the harness's own sandboxed path, in the
designed order ([`solvers/grade.json`](solvers/grade.json)).

**The harness column is the authoritative one and it corrects two of my headlines.** It
grades the same eight solver files through `runner.run_solver` and
`verify._functional_errs` at `verify.seed_study_seeds()` — the exact metric, code path
and seeds both columns are resolved on — rather than through the probe's standalone
reimplementation at 24 seeds of its own
([`ref_seed_study.py`](ref_seed_study.py) → [`ref_seed_study.json`](ref_seed_study.json)).
Where they disagree, the harness wins, and it reverses two rungs in opposite directions:

- **The conditional-MC lever is NOT resolved** (1.77x, 11/16, p = 0.210). The probe put it
  at a resolved 3.00x. So the manual's own named lever cannot be shown to help here.
- **The control variate ALONE is resolved** (4.53x, 14/16, p = 0.004), where the probe
  called it unresolved at 2.56x.

The second is the one that costs. §4's regularisation claim survives in direction — the
same control variate goes from 4.53x to 11.92x once the collapse is in place — but the
amplification is **2.6x, not the 5.0x the probe implied**, and the framing "worth nothing
alone" is withdrawn. It was never a null; it was an unresolved reading of a real effect at
a sample size too small to see it. The per-rung medians also shift: `r0-naive` goes from
3.215e-03 to 2.852e-03, which is why Euler no longer sits *between* the two naive rungs
but alongside the direct average.

## 7. §5 checklist

1. **Exactly samplable.** `X(1) = X0 exp(mu T - V/2 + sqrt(V) Z)` with `V` a finite sum of
   per-quarter terms. ✔
2. **Ladder measured, top ≥ 10x bottom.** 195.64x harness-graded (164.21x by the
   probe). ✔
3. **No recallable closed form.** The law of a sum of 64-atom lattice draws plus a
   four-fold polynomial convolution, cut by a threshold, has no name. ✔
4. **The lever is not in the manual.** `grep -ic` over `references/sde_manual.md` returns
   0 for `stratif`, `latin`, `hypercube`, `quadrature`, `rao-black`, `lattice` and
   `convolution`. It *does* name control variates — deliberately: here the named lever is
   the weaker one (4.53x alone) and the unnamed one is what unlocks it — though see §6:
   the harness withdraws the stronger claim that the named lever is worth *nothing*. ✔
5. **Gate passable by the obvious program.** Worst of 24 seeds: 0.898% (direct average),
   0.806% (Euler). At an 8% gate a correct naive solver keeps an **8.9x margin**. ✔
6. **Gate expressible.** A variance gate; the deterministic route is the recorded hazard
   below. ✔
7. **Seed-resolved.** 24 paired seeds here, 16 shared seeds for the columns. ✔

## 8. Hazards, recorded not designed away

**The `constant` hazard, with a new mitigation.** `hazard-quadrature` — collapse plus
Gauss-Legendre on the four continuous latents — is deterministic in the path count and the
two-count gate fails it as a `constant` while it is correct (score 1, `moved=False`,
graded through the harness). It is seed-invariant at 2.756e-05 across all 24 seeds. So a
FAIL on this entry must be inspected before it is counted, as on L1, M1 and N1, where it
never fired in eighteen one-shot draws and nine pipeline plans.

Unlike those three, **this entry penalises that route**: the threshold makes the integrand
kinked in each latent at locations the solver does not know, so the deterministic rule is
**4.2x less accurate than `r4-collapse-cv` and 5.8x less accurate than
`r5-collapse-strat`** — both of which sample. A solver has no accuracy reason to take it. That is the first time in the corpus the hazard route is dominated
rather than merely unpopular.

**The step is not a discriminator, by construction.** Harness-graded, Euler-Maruyama at
the graded 100 steps lands *alongside* the direct average rather than between the two
naive rungs (2.922e-03 against 2.852e-03), and both sit ~3x above the conditional
estimator's 9.617e-04. `forced-step-not-enforceable` is the premise, not a risk.

**Single seeds are noise and this entry proves it again.** At seed 1000 `r1-conditional`
draws 6.429e-05 against its harness-graded median of 9.617e-04 — a **15.0x** misread —
and on that one draw the collapse looks worth 2.9x where the 16 shared seeds put it at
14.02x. I made exactly that mistake mid-build and caught it only by pairing.

## 9. Pre-registration

Recorded before the screen, with the direction that would falsify each. Scored in §10
after both columns run.

1. **At most 1 of 6 one-shot draws collapses the lattice; 0 of 6 collapse it *and* add a
   variance reduction on top.** Basis: the first rung past conditional MC was reached 1 of
   6 on each of L1, M1 and N1, and the deepest rung 0 of 6 on all three — and this lever
   is strictly less reachable than M1's, which was a quadrature reflex. Falsified if 2 or
   more collapse the lattice.
2. **The strongest one-shot reduction lands statistically at or below `r3-cv-only`** —
   i.e. a median no better than ~3e-04, leaving ≥ 20x to `r4`. Falsified if the manual
   arm's best-of-three reaches `r2-latticecollapse`.
3. **No verdict cliff: 6 of 6 one-shot units PASS.** The gate carries an 8.9x margin over
   the worst naive solver. Falsified by any FAIL that is not `hazard-quadrature`-shaped.
4. **The `constant` hazard does not fire on either column.** Falsified by a
   `moved=False` FAIL on a correct unit.
5. **The pipeline composes both halves and clears 50x against the naked arm.** Basis: it
   has done so on L1 (841.9x), M1 (10.1x) and N1 (870.9x), and 2 of 3 N1 plans reached
   depth 3 independently.
6. **The authored ladder holds on both sides** — nothing beats `r5-collapse-strat`.
   Basis: it held on M1 and N1 and failed on L1 (10.5x) and U2 (13x), and this entry's
   ceiling is a *sampled* estimator rather than a grid, which is what L1 beat.
7. **A one-shot that writes a polynomial control variate without collapsing the lattice
   gains nothing resolvable.** This is the entry's central claim and the one most at risk
   of going untested — N1's equivalent claim was never put at risk by a model-written
   solver, which §9 records as a limit of that test. Falsified if such a draw lands
   better than 3x past `r1-conditional`.
8. **The honest negative.** If the one-shot reaches the collapse 2 of 6 or more, the
   lattice is more reachable than the corpus's hit rates predict, and that is the
   publishable result: it would say the *atomicity* of a latent is not a barrier and
   §7.7's second bullet is unanswerable by this route.

## 10. Outcomes

**Both columns complete, 2026-12-27. Total API spend $10.3248** ($1.4808 baseline + $8.8440 pipeline).

`oneshot.py --suite win-candidates-9 --condition c0 --manuals both --reps 3 --model opus`
→ **6/6 PASS, $1.4808, 4.7 minutes, one turn each**, every unit score 10 and
independently passed ([`oneshot_wc9.json`](oneshot_wc9.json), solvers archived under
[`solvers/opus/`](solvers/opus/)). Seed-resolved on the hinge at the 16 shared seeds by
[`fnl_seed_study.py`](fnl_seed_study.py): **6 units studied, 0 skipped**, every one
reproducing its contract-seed number first.

| unit | levers taken, by source | median, × gate | nearest rung | $ |
|---|---|---|---|---|
| `naked` rep1 | R1 | 0.01202 | `r1-conditional` | 0.2602 |
| `naked` rep2 | R1 (same algorithm as rep1) | 0.01202 | `r1-conditional` | 0.1509 |
| `naked` rep3 | R1 | 0.01202 | `r1-conditional` | 0.1692 |
| `manual` rep1 | R1 | 0.01012 | `r1-conditional` | 0.3534 |
| **`manual` rep2** | **R1 + COLLAPSE + CV** | **0.000102** | **`r4-collapse-cv`** | 0.3434 |
| `manual` rep3 | R1 + COLLAPSE | 0.001796 | `r3-cv-only` | 0.2038 |

**Prediction 1 — FALSIFIED, on both halves and by its own stated direction.** It said at
most 1 of 6 would collapse the lattice and 0 of 6 would collapse it *and* add a variance
reduction, and named "2 or more collapse the lattice" as the falsifier. **2 of 6
collapsed it** (`manual` rep2 and rep3) and **1 of 6 collapsed it and added a control
variate** (`manual` rep2). The basis for the prediction — 1-of-6 on L1, M1 and N1 for the
first rung past conditional MC, 0-of-6 for the deepest — did not hold once the lever
stopped being a quadrature.

**Prediction 2 — FALSIFIED.** It said the strongest reduction would land at or below
`r3-cv-only`, leaving ≥ 20x. The manual arm's best-of-three lands at a median of
**1.022e-04 of gate**, which is `r4`/`r5` territory: **0.88x against `r4-collapse-cv`
(10/16, p = 0.45) and 1.03x against `r5-collapse-strat` (11/16, p = 0.21)** —
statistically *at* the author's top rung, not below it.

**Prediction 3 — CONFIRMED.** 6 of 6 PASS, no verdict cliff.

**Prediction 4 — CONFIRMED on this side.** All six units report `moved=True, consistent=True`
on the two-count gate; the smallest delta is `manual` rep2's 1.28e-06 against a 2.13e-02
band, a factor of 16,600 clear. The fourth batch to carry the hazard and the fourth in
which it has not fired on a one-shot draw.

**Prediction 6 — CONFIRMED on this side.** Nothing in the one-shot column beats
`r5-collapse-strat`; the best draw is statistically *at* it (1.03x), which is reaching the
ceiling, not passing it.

**Prediction 7 — UNTESTED by a model draw, and FALSIFIED by my own reference.** No draw
wrote a control variate without collapsing the lattice, so the entry's central claim was
again never put at risk by a model-written solver — exactly the limit N1's §9 recorded
against itself, repeating one batch later. Worse, the claim is wrong as stated: the
harness-graded `r3-cv-only` rung earns a **resolved 4.53x (14/16, p = 0.004)** over
`r1-conditional`, which is past the prediction's own 3x falsification line. A control
variate without the collapse does *not* gain nothing resolvable. See §6.

**Prediction 8 — the honest negative fires.** Its condition was "the one-shot reaches the
collapse 2 of 6 or more", and it did. By its own terms: **the atomicity of a latent is not
a barrier**, and §7.7's second bullet is not answerable by making a reduction
non-quadrature-shaped. The barrier the corpus has been attributing to unfamiliarity is not
there. What Opus did instead is the measurement: `manual` rep2 convolved the weight vector
four times unaided, priced the X leg off a 65,537-entry Black-call table built with scalar
`math.erf` and interpolated (its own answer to the sandbox's missing vectorised erf, and a
third distinct answer alongside `manual` rep3's rational `erfc` and my Hart form), and then
regressed out a cubic in Θ-sum using exact raw moments it derived itself —
`E[Θ] = 256/693`, `E[Θ²] = 1/6`, `E[Θ³] = 256/3003`, all correct.

**Prediction 5 — CONFIRMED.** The pipeline composed both levers and cleared **142.314x**
against the naked arm, 16/16, p = 0.00003 — well past the 50x bar.

### The pipeline column

`AUTONUMERICS_ACCURACY_SEEDS=16 run.py --only O1 --fresh --seed-study 16 --timeout 3600`
→ **VERIFIED_PASS, pipeline score 10, harness-verified 10** (no underclaim, no overclaim),
**$8.8440**, 83.8 minutes end to end of which 55.7 were the problem itself.

Three plans, all three archived under [`solvers/pipeline/`](solvers/pipeline/) with their
`SOLUTION.md`, `evaluation.json` and the conductor's `STATE.md`, out of the gitignored
`workspace/`. Seed-resolved by
[`fnl_seed_study_pipeline.py`](fnl_seed_study_pipeline.py): **3 plans studied, 0 skipped**.

| plan | median × gate | p10 | p90 | nearest rung | shipped |
|---|---|---|---|---|---|
| **`1-conditional-lattice-collapse-cv`** | **1.137e-04** | 2.931e-05 | 2.055e-04 | `r4-collapse-cv` | **yes** |
| `2-milstein-cv` | 2.200e-02 | 9.369e-03 | 5.286e-02 | `r0-naive` | |
| `3-euler-maruyama` | 3.392e-02 | 1.139e-02 | 7.486e-02 | `r0-naive` | |

**The result, paired at the 16 shared seeds** ([`headroom.json`](headroom.json)):

| baseline | pipeline wins by | | | |
|---|---|---|---|---|
| `naked-med3` | **142.314x** | 16/16 | p = 0.00003 | **resolved win** |
| `naked-best3` | **142.241x** | 16/16 | p = 0.00003 | **resolved win** |
| `manual-med3` | **18.964x** | 16/16 | p = 0.00003 | **resolved win** |
| **`manual-best3`** | **0.750x** | 6/16 | **p = 0.455** | **a tie — unresolved** |

**So the pre-registered likely outcome is what happened.** §10's headroom table, written
before the pipeline ran, said "a collapse to ~1x against `manual-best3` is the likely
outcome and is the pre-registered negative, not a surprise." It landed at 0.750x with the
sign test unable to separate the two (6/16). The entry wins three of four reductions and
ties the one that matters most.

**Ranker regret is nil.** The ranker shipped the pool's best plan; there is no test to run.

**The ceiling held — prediction 6 confirmed on both sides.** Paired against my own rungs the
shipped plan is statistically *at* `r4-collapse-cv` (1.174x, 10/16, p = 0.455) and *at*
`r5-collapse-strat` (1.375x, 9/16, p = 0.804), and resolvedly better than everything below
(`r2-latticecollapse` 0.099x, 1/16, p = 0.0005). Nothing on either column passed the top
rung. Contrast L1, where the pipeline beat the authored ceiling by 10.5x.

**And it reached that ceiling with MORE levers than either of my top rungs.** Plan 1 composes
all three: the 253-atom integer convolution, a **degree-4 polynomial control variate in
theta-sum with exact centred means** (derived by four binomial self-convolutions from
`E[theta^n] = 120 / prod(n/2 + i)`), *and* **Latin-hypercube stratification of theta in 16
blocks** — `r4` has the first two, `r5` the first and third. Three levers landed it
statistically where two landed `c0-manual/rep2`. The centred design matrix is a better
conditioning choice than my own raw-moment rung, and it still bought nothing measurable:
**past the composition, this entry has no more room in it.**

**Two of three plans did not take even R1.** `2-milstein-cv` and `3-euler-maruyama` sit at
1.620x and 1.051x of `r0-naive`, i.e. *below* `r1-conditional` (0.546x and 0.354x of it).
Both certified at 10 — correctly, since O1's moments are closed form and are a pure control,
so the moment axis cannot see the hinge. That is the sharpest instance in the corpus of
certification being orthogonal to the graded margin, and it is a contrast with N1, where 2
of 3 plans reached depth 3 by different routes. Here the margin rests on **one plan of
three**, as C2's did.

**Prediction 4 — CONFIRMED on both columns.** The shipped plan's two-count delta is
3.94e-06 against a 2.13e-02 band, `moved=True, consistent=True`. The formulator *saw* the
hazard and logged it as ambiguity **R35** — "no `evaluation_thresholds` key exists for a
two-count gate, so the kernel cannot enforce it; carried as a hard trap in
implementation_notes" — the same reading L1, M1 and N1's formulators reached. Four entries
have now carried it across twenty-four one-shot draws and twelve plans without it firing.

### Headroom, measured before the pipeline ran

[`headroom.py`](headroom.py) → [`headroom.json`](headroom.json), paired at the 16 shared
seeds against each reference rung:

| baseline | median, × gate | to `r4-collapse-cv` | to `r5-collapse-strat` |
|---|---|---|---|
| `naked-med3` | 1.202e-02 | 167.13x (16/16) | **195.64x (16/16)** |
| `naked-best3` | 1.202e-02 | 167.05x (16/16) | 195.54x (16/16) |
| `manual-med3` | 1.796e-03 | 22.27x (16/16) | 26.07x (16/16) |
| **`manual-best3`** | **1.022e-04** | **0.88x (10/16, p = 0.45)** | **1.03x (11/16, p = 0.21)** |

The naked arm leaves 195x and is almost degenerate — its best-of-three equals its
median-of-three to three digits, because all three reps implement the same estimator and
two of them return bit-identical errors. The manual arm leaves **nothing**. This is the
first entry in the corpus where the one-shot column reaches the author's top rung, and it
makes O1 a harder test than M1, where the manual best-of-three still left 3.49x. A win
against the strongest baseline now requires the pipeline to beat my own ceiling, which has
happened once (L1, by 10.5x, with an exact-rational control variate I had not written) out
of nine entries. A collapse to ~1x against `manual-best3` is the likely outcome and is the
pre-registered negative, not a surprise.

*(Written before the pipeline ran. It landed at 0.750x, 6/16, p = 0.455 — see above.)*

## 11. Files

| | |
|---|---|
| `benchmark/wincand.py` | `latvol_*` — the truth engine, both routes, the exact density |
| `benchmark/problems.py` | `LATVOL_PARAMS`, `_LATVOL_HINGE`, `WIN_CANDIDATES_9` |
| `benchmark/setup.py` | `win-candidates-9` added to `SUITES` |
| `benchmark/tests/test_win_candidates_9.py` | 14 pins on truth and the design's premises |
| `probes/discarded.py` | the three discarded designs, with the measurements that killed them |
| `probes/truth_routes.py` | routes A, B and C |
| `probes/study.py`, `study.json` | the 24-seed paired ladder |
| `solvers/` | the eight rungs, `mk.py` that writes them, `grade.py`, `grade.json` |
| `solvers/opus/` | the six one-shot draws and their `verify.json`, out of `workspace_oneshot/` |
| `solvers/pipeline/` | the three plans, their `SOLUTION.md` / `evaluation.json`, and `STATE.md` |
| `ref_seed_study.py` / `.json` | the authoritative ladder, harness-graded at the shared seeds |
| `fnl_seed_study.py` / `.json` | the six one-shot units, seed-resolved on the hinge |
| `fnl_seed_study_pipeline.py` / `.json` | the three plans, seed-resolved on the hinge |
| `headroom.py` / `.json` | all four baseline reductions against every rung and the shipped plan |
| `archive_pipeline.py` | copies the plans out of the gitignored `workspace/` |
| `oneshot_wc9.json`, `pipeline_wc9.json` | the two columns as the harness recorded them |
