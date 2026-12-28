# Probe B — does a polynomial control variate bypass the enumeration lever once the payoff is smooth?

Authored and run 2026-12-27, extended with two follow-ups 2026-12-28. **$0, no model
calls; every probe is deterministic or simulated locally.** No entry is authored and
no suite is added; this is a design measurement against an open concession in
[`why-the-pipeline-wins.md`](../why-the-pipeline-wins.md) §9.

> **Status.** Four probes, all at $0 and no model calls: the sharpness sweep at
> V1 (§1–§8), the composition measurement at both intensities (§10), the sweep
> repeated at V5 (§11) and the cap check against `why-the-pipeline-wins.md` §7.11
> (§12). §1's headline is V1-specific and §10 answers a different question in the
> opposite direction; read §9 before §1 if you are here for the conclusion. §12
> corrects two things said earlier in this file and one in §7.11.

## 0. The question, and why it was worth $0 to answer

§9 records the obstruction found while authoring `O1`: a polynomial control variate
needs only the **moments** of the conditioning scalar, and moments of a sum factor
through the components while the law of a sum does not. It then concedes, in the same
paragraph, the thing this probe exists to test:

> "enumerating or stratifying an exactly-samplable latent, the shape of C2, V1 and
> V5, may be reachable by a named lever on any entry whose payoff is smooth, **which
> none of those three columns tested**."

Three of the corpus's ten wins are that shape. If the concession is right, their
margins rest on a property of the *payoff* (a threshold) rather than on the property
of the *latent* they claim, and `references/sde_manual.md` — which names control
variates — already hands the baseline the lever.

## 1. The answer

**After guarding both sides of every comparison against the truth's own resolution,
exactly one cell in the whole sweep shows the bypass beating the lever as a genuine
measurement.** It is not V1's cell, and it needs an oracle to choose its degree.

| payoff | CV(g) | det. bound | cv3 vs r4 | oracle | oracle vs r4 | auto vs r4 | verdict |
|---|---|---|---|---|---|---|---|
| probit b=0.5 | 0.10 | 420163x | 4.676x † | 12 | 3130325x † | 1671060x † | **void** — truth floor |
| probit b=1 | 0.26 | 840877x | 0.975x 24/48 p=1.0000 | 20 | 403133x † | 403133x † | tie, marginal |
| probit b=2 | 0.79 | 90413x | **0.351x 9/48 p=0.00000** | 20 | 345.035x † | 345.035x † | lever holds |
| probit b=4 | 2.24 | 20209x | **0.141x 3/48 p=0.00000** | 8 | **3.148x 36/48 p=0.00070** | 0.480x 16/48 p=0.0293 | lever holds |
| probit b=8 | 3.67 | 1678x | **0.108x 4/48 p=0.00000** | 8 | 1.145x 25/48 p=0.8854 | 0.032x 3/48 p=0.00000 | lever holds |
| digital (b=inf) | 4.51 | 560x | **0.127x 4/48 p=0.00000** | 8 | 0.980x 22/48 p=0.6655 | 0.034x 8/48 p=0.00000 | lever holds |
| **hinge — V1 itself** | 8.19 | 2546x | **0.579x 16/48 p=0.02930** | 5 | **0.638x 14/48 p=0.00550** | 0.091x 4/48 p=0.00000 | **lever holds** |

`CV(g) = sd(g)/E[g]` under the law of the jump sum: how much of the payoff's variance
survives the Gaussian integration, measured rather than named, and the sweep variable
the probe turns on. `r4` is V1's deepest rung (jump count enumerated, paths allocated
by contribution, jump sizes stratified). `cv3` is the **pre-registered** degree — not
chosen from this data, but the degree an Opus draw actually wrote on O1, "a cubic in
the surviving latent with exact raw moments it derived itself" (§9). `oracle` is the
best fixed degree judged against truth, so not implementable. `auto` chooses the
degree out-of-sample per seed, the only rule a solver could run. **†** means one side
of the cell sits below `1e-7` relative, the resolution of the truth itself, so the
cell measures the convolution quadrature and is not a measurement at all.

> **Both follow-ups this section listed as unmeasured have since been run, at $0,
> and each one cuts against a reading below.** §10 measures the *composition*
> question and finds that the control variate does **not** replace the lever but
> **composes** with it, 18.5x past V1's deepest authored rung at the same
> pre-registered cubic that loses to it alone. §11 repeats the whole sweep at V5's
> intensity and finds the crossover **moves**: a global degree-5 control variate,
> with no enumeration at all, beats the same rung by 2.610x resolved. Reading 1
> below stands as written — it is a statement about V1 and about *replacement* —
> but it does not generalise to V5 and it is not the whole of the concession.

Three readings, in descending order of how much they change.

**1. §9's concession is not supported at V1's own operating point.** On V1's actual
payoff the lever holds against the pre-registered cubic (0.579x, p = 0.029), against
the best oracle-selected degree (0.638x, p = 0.0055) and against the implementable
rule (0.091x). All three are *resolved losses for the bypass*. The specific worry —
that a manual-named lever reaches what V1's enumeration reaches — is **falsified for
V1**, which is the first deliberate falsification attempt the programme has run
against its own class, and it came back in the class's favour.

**2. A smooth payoff does not produce a bypassable entry; it produces an
unbuildable one.** The rows where the bypass wins big are the rows where *everything*
wins big, the lever included, and both sides run out of truth. At `b = 0.5` the
lever's own median error is 2.4e-08 and the bypass's is below that: there is no
margin to grade because the graded quantity is resolved to 1e-8 and every estimator
reaches it. This is the more useful design finding, and it closes the family rather
than warning about it: an entry on this axis needs a payoff sharp enough that a
polynomial cannot follow the conditional **and** a truth engine far more accurate
than the one the family can support. The two requirements pull against each other.

> **AMENDED 2026-12-28 — this reading was right about the wall and wrong about where
> it stands, and the entry it declared impossible has since been built
> (`docs/win-candidates-12`, R1).** The `1e-7` floor above is *this probe's own
> declaration*, never measured. `docs/win-candidates-12/probes/authorability.py`
> measured it against an independent Gil-Pelaez inversion through the
> variance-inflation identity and found **this probe's truths good to between
> 8.0e-15 and 6.3e-14 at V5's intensity, and between 1.8e-15 and 1.8e-13 at V1's** —
> ten million times better than declared, at both intensities and across the whole
> sharpness dial. So the cells marked
> void in the table above are real measurements, not quadrature artifacts, and the
> family is **buildable**: at `sharp = 2` on V5's process the bypass lands at 4.3e-07
> against a truth resolved to 3.0e-14, with seven decades to spare.
>
> What survives is the *shape* of the constraint, with its reason replaced. The smooth
> end of the family really is ungradable — at `b = 0.5` the implementable rule reaches
> 1e-14 — but the binding limit is **double precision**, not "a truth engine more
> accurate than the family can support". That is a harder wall (no engine can pass it)
> standing much further out (seven decades further). The two requirements therefore do
> **not** pull against each other over most of the dial; they collide only in the last
> two notches.
>
> **A probe cannot certify its own resolution.** This is the third standalone probe in
> the programme to be overruled, after O1's (two sign-test verdicts reversed) and P1's
> (every single-layer gain overstated ~2x). What makes this instance worse than those
> is the direction: a conservative floor does not look like an error, it looks like
> caution, and it closed a family for a week.

**3. The one honest bypass win sits at an intermediate sharpness and needs an
oracle.** `probit b=4`, `CV(g) = 2.24`, degree 8: **3.148x, 36/48, p = 0.0007**. The
same payoff's pre-registered cubic loses to the lever by 7.1x and its implementable
rule loses by 2.1x. So the bypass *exists* in a window and is *not reachable* in it,
which are different claims; the corpus had only the first.

## 2. The construction

V1 is `E[(X(1) - K)+]` for the shifted-Beta jump diffusion of `JUMP_BETA_PARAMS`:
`X(T) = X0 exp((mu - sigma^2/2) T + sigma W(T) + S)` with `S = sum_{i<=N} J_i`,
`N ~ Poisson(lam T)` and `J ~ 0.15 + 0.65 Beta(2, 5)`. The jump sum `S` is the
conditioning scalar, the Gaussian integrates out in closed form at fixed `S`
(Black's formula), and the whole published margin is the estimator for the outer
average over `S`'s law — an `n`-fold convolution of shifted Betas with no closed form.

The sweep keeps that structure and moves only the payoff's sharpness, so V1's own
hinge sits at one end of a continuum rather than beside an unrelated construction:

    phi_b(x) = Phi( b (log x - log K) )      ->      g_b(S) = Phi( b (m0 + S - log K) / sqrt(1 + b^2 sigma^2 T) )

The conditional is closed form for every `b`, exactly as the hinge's is, and
`b -> inf` is the digital `1{X > K}`. **Nothing else moves**: same process, same
truth engine, same ladder, same seeds, same path count.

The bypass is conditional Monte Carlo plus a polynomial control variate in `S` whose
basis means come from the **exact** compound-Poisson moments, computed in rational
arithmetic (`fractions.Fraction`) through the binomial convolution of the jump
moment sequence — the place where "moments of a sum factor" is literally true. The
law of `S` is never built. That is the whole point: it is the step V1's lever
requires and the control variate does not.

## 3. Validation, before any number above was believed

Three independent checks, because the two previous batches each lost a published
figure to a probe measured outside the grading path (§8.5, and P1's layers
overstated by 2x):

| check | result |
|---|---|
| the generic truth engine against V1's own frozen hinge literal `_JUMP_HINGE_RARE` | **relative gap 4.04e-13** |
| exact rational basis means against the convolution quadrature, at `h` and `2h` | 3.42e-08 and 1.37e-07, **ratio 4.0** — the gap is the rectangle rule's own `O(h^2)` error, so the exact side is the moments |
| this reimplementation of V1's ladder, `r4` against `r0`, 48 paired seeds | **39.165x, 46/48** against V1's published **35.7x** (a different seed set and a different reduction) |

The law itself: the atom at `S = 0` carries **0.7408** of the mass, `E[S] = 0.100714`,
`sd(S) = 0.192470`.

The two follow-ups carry three more, run the same way before their numbers were read:

| check | result |
|---|---|
| the truth engine against **V5's** frozen literal `_JUMP_HINGE_COMMON`, at `lam T = 1.50` | **relative gap 3.37e-13** |
| the **exact per-stratum** basis means against the convolution quadrature, at `h` and `2h` | 2.21e-05 and 8.84e-05, **ratio 4.0** — again the rectangle rule's own error, so the exact side is the per-count moments |
| the per-stratum rungs' plain values against `probe_smooth.r_enum` at the same seed | asserted equal to 1e-14 relative on **every seed and every payoff**, so the composition pairs are paired by construction and not merely seeded alike |

## 4. The deterministic column, and why it is only a bound

The conditional-MC estimator's variance *is* `Var_S(g)`, so a degree-`d` control
variate with **known** coefficients leaves `Var_S(g - proj_d g)` and its gain is
`1/sqrt(relative residual variance)` — computable from the law of `S` with no
simulation and no seeds at all.

| payoff | d=1 | d=2 | d=3 | d=5 | d=8 | d=12 | d=20 |
|---|---|---|---|---|---|---|---|
| probit b=0.5 | 84.5x | 206.1x | 16755x | 420163x | 5.8e7x* | 5.2e9x* | 8.7e8x* |
| probit b=1 | 21.6x | 53.6x | 1200.9x | 9626.6x | 840877x | 1.5e7x* | 1.7e9x* |
| probit b=2 | 6.0x | 15.6x | 105.0x | 412.8x | 5093.2x | 90413x | 1.0e7x* |
| probit b=4 | 2.3x | 6.5x | 15.8x | 50.0x | 197.7x | 928.8x | 20209x |
| probit b=8 | 1.6x | 4.5x | 6.6x | 19.3x | 48.7x | 142.3x | 1678.3x |
| digital | 1.4x | 3.8x | 4.7x | 12.7x | 27.1x | 64.0x | 559.8x |
| hinge (V1) | 1.2x | 2.8x | 10.9x | 21.0x | 80.8x | 319.5x | 2545.9x |

`*` marks a residual below `1e-13` of the total, where the least-squares solve is
measuring float noise rather than the projection.

Monotone in smoothness exactly as §9 predicts — and **up to five orders of magnitude
above anything the simulated column achieves**. The bound is attained only with the
coefficients known. Cross-checked against a 4-million-path realised fit, which agrees
with it to 4% at low degree (hinge `d=3`: 11.37x realised against 10.89x predicted)
and exceeds it at high degree, where the in-sample fit is optimistic.

## 5. Why the bound is not reached: a bias, not a variance

Measured in [`probe_bias.py`](probe_bias.py), 48 seeds, signed relative errors:

| hinge (V1) | mean signed | median signed | sd signed | t | one sign |
|---|---|---|---|---|---|
| d=3 | 1.70e-04 | 9.49e-05 | 8.61e-04 | 1.4 | 0.56 |
| d=5 | -2.54e-04 | -3.48e-04 | 5.85e-04 | 3.0 | 0.71 |
| **d=8** | **-6.14e-04** | -5.34e-04 | 4.47e-04 | **9.5** | **0.98** |
| d=12 | -1.53e-03 | -1.42e-03 | 1.23e-03 | 8.6 | 0.88 |
| d=20 | 6.55e-03 | 7.95e-03 | 1.17e-02 | 3.9 | 0.75 |

`t` is the mean signed error in units of its own standard error. A pure variance
effect keeps it near zero at every degree; **at degree 8 it is 9.5 with 98% of seeds
sharing one sign.** The control variate
`mean(g) - beta_hat . (mean(B) - mu_exact)` is unbiased only for a fixed `beta`;
estimating `beta_hat` on the same sample correlates it with `mean(B) - mu_exact`, and
against a latent whose basis takes very large values on rare large jump sums that
correlation does not stay small.

**The consequence is the reason `auto` fails.** A bias is invisible to any selection
rule built on residual variance, out-of-sample or not — and the two criteria are
numerically identical here to the printed digits, so the obvious fix is not one. The
out-of-sample rule picks degree 12 or 20 on 40 of 48 hinge seeds and lands in the
bias, which is why `auto vs r4` reads 0.091x where the oracle reads 0.638x. **A
solver cannot choose the degree from its own data.** It can only write a low degree
on judgement and collect the modest gain, which is what O1's draw did.

## 6. What this does change in the record

**The manual's reach on V1 is understated by about 13x, and that is a correction to
V1's challenge text.** That text credits the manual with one step of the four-step
ladder — "integrating the Gaussian out (manual rule 0b)" at 1.4x — and concludes
"only the first of which the manual names". A polynomial control variate is a
*different* step, also named by the manual, and on V1 at 48 paired seeds:

| | 48-seed paired, geomean | |
|---|---|---|
| `r1 cond` vs `r0 direct` — the manual's rule 0b | **1.195x, 28/48, p = 0.312** | **unresolved** |
| `cv3 on r1` vs `r1 cond` — the manual's control variate | **18.971x, 45/48, p = 0.00000** | resolved |
| `cv3 on r1` vs `r0 direct` — both manual-named levers together | **22.674x, 46/48, p = 0.00000** | resolved |
| `r4 enum-wt-strat` vs `r0 direct` — the full authored ladder | **39.165x, 46/48** | |

So the manual-named repertoire reaches **22.674x of the authored ladder's
39.2x**, not 1.4x of it. V1's text is not false as written — a control variate is not
one of its four steps — but it is incomplete in a way that matters for how V1's
margin is attributed. This is §8.6's lesson in a new place: there, the author's
deepest rung was short; here, a **parallel ladder made entirely of manual-named
levers** runs beside the authored one.

Note also that rule 0b itself is **unresolved** on V1 at 48 paired seeds (1.195x,
p = 0.312) where the entry states 1.4x. The two are not in contradiction — V1's figure
is a median of per-seed ratios over a different 24 seeds — but the stated value does
not reproduce as a resolved effect under the reduction the corpus now uses.

**None of this moves V1's published win**, which was measured end-to-end against a
model-written baseline, not against this ladder.

**The follow-ups add two more corrections, and both are larger than the one above.**

*V1's and V5's stated ladders are not their ceilings (§10).* Both entry texts present
their four-step ladder as "the available margin" — 35.7x at V1, 18.4x at V5. A
per-stratum cubic control variate on top of the deepest rung is a further **18.506x**
at V1 and **21.270x** at V5, both resolved at 46–48 of 48 seeds, and at degree 5 it is
92x and 105x. The available margin on the estimator axis is therefore about an order
of magnitude larger than either entry claims, and the extra lever is one the manual
names. As above, this does not move either published win — both were measured against
model-written baselines — but it does mean the headroom figures in both texts and in
`why-the-pipeline-wins.md` §7.12 understate the axis.

*Probe B's own headline is V1-specific (§11).* The first run of this probe concluded
that the smooth-payoff concession is "largely not supported", and amended §9 of
`why-the-pipeline-wins.md` to say so with V1's three numbers. At V5's intensity the
same sweep, the same code path, gives a **resolved bypass win** at degree 5 (2.610x,
34/48, p = 0.0055) and at the oracle degree 8 (2.480x, 35/48, p = 0.0021). The
amendment has been rewritten to name both intensities. An entry's intensity is not a
nuisance parameter here: it moves `CV(g)` on the identical payoff from 8.19 to 2.77,
which is most of the sweep's range.

## 7. What this probe does NOT establish

- **It is outside the grading path.** Nothing here is publishable until it is
  re-measured through `runner.run_solver` against the entry's own gate. Both of the
  last two batches had a probe verdict withdrawn by the harness (§8.5, §8.6), and
  this probe found three numerical defects in *itself* (§8) before it produced a
  number, which is not an argument that it has no fourth.
- **`r4` is my rung, not a model's.** The comparison is bypass-versus-author's-
  ceiling. Whether a one-shot draw reaches `r4` at all is a different question, and
  only a screen answers it. On O1 a draw reached the author's top rung unaided; on V1
  the published column says none did.
- **~~One parameter point.~~ Two now, and they disagree.** `lam T = 0.30` and
  `lam T = 1.50`, both at `K = 2.2` and 400 000 paths — see §11, where the answer
  reverses. **C2 remains untested** and is a different process entirely, so the third
  entry §9's concession named is still unmeasured. Two points that disagree is a
  reason to distrust extrapolating from either.
- **Every figure in §10 is my construction against my reference.** The composed
  estimator is 18–21x past the deepest authored rung, but no model has been asked to
  write one, and `r4` is not a baseline — it is my own top rung. Whether this route
  is reachable is a harness question and costs model budget.
- **The 16-seed window carries about 2x of magnitude noise here.** The hinge's
  `cv3 vs r1` reads 33.1x over the first 16 seeds and 18.97x over all 48, against a
  deterministic bound of 10.9x. The sign tests agree throughout; only the magnitudes
  move. Every published headline in this corpus uses that 16-seed window.
- **`CV(g)` is a one-number summary of "sharpness" and may not be the mechanism.**
  It orders this sweep cleanly, but the sweep varies one family of payoffs on one
  process; it is a correlate until something else varies.

## 8. Five defects found in this probe, recorded rather than quietly fixed

1. **A normal-equations solve produced a non-monotone ladder** — degree 2 worse than
   degree 1 on the hinge — because the mapped basis is evaluated on a narrow
   sub-interval of `[-1, 1]` and the normal matrix is correspondingly near-singular.
   Replaced by one QR per seed, whose leading blocks give every degree at once.
2. **The truth-floor guard covered only one side of each comparison.** The first
   summary reported a **345x bypass win** at `probit b=2`; the oracle rung there sits
   at 5.8e-09, two decades below the truth's resolution, and the cell was measuring
   the convolution quadrature. The guard is now per-cell and two-sided, and that
   number is withdrawn.
3. **`cv*` was oracle-selected.** The first version chose the degree by median error
   against truth and reported it as the bypass's value — which no solver could do.
   Replaced by a pre-registered degree plus an explicitly-labelled oracle and an
   implementable out-of-sample rule; the three differ by up to 1000x, and the
   difference is §5.

**8.4 — the per-stratum L² residual was not clamped at its own variance, and one
garbage stratum crushed a deterministic prediction by 18x.** In the far count tail
`g(S_n)` is constant to float precision. At V5 the digital's stratum 16 has variance
2.1e-84 while the `lstsq` returns 1.2e-32 of residual — pure cancellation noise —
and the unclamped `residual / sqrt(variance)` term then contributed 5.8e-02 against
the real strata's 1e-04, reading the composed gain as **1.3x where the simulation
measured 23.4x**. A projection residual cannot exceed the variance it is a residual
of, so the clamp is exact arithmetic rather than a cutoff; it fires on 7 strata at V1
and 18 at V5, all in the smooth-at-tail payoffs, and `float_clamped_strata` records
every one. The corrected prediction is 17.8x against 23.4x measured. **This was found
by the two redundant measurements disagreeing**, which is the third time in this
probe that the redundancy earned its cost.

**8.5 — `mg` was bound twice in one function and the run crashed at the final JSON
dump, after nine minutes of compute.** The validation helper's return value and a
per-payoff median shared a name. Cheap to fix, nine minutes to learn, and the reason
the probe now writes its self-checks to the JSON rather than only to stdout.


## 9. Next, if this family is pursued

The first two items below were listed here as unmeasured and have since been run, at
$0; both are now sections of their own and both changed the answer.

- ~~The composition question is unmeasured: does the control variate compose with the
  enumeration lever, or replace it?~~ **Measured — §10. It composes, decisively, and
  the authored ladders of V1 and V5 are short by 18.5x and 21.3x.**
- ~~The same probe on V5 (`lam T = 1.5`) costs nothing and tests whether the intensity
  moves the crossover.~~ **Measured — §11. The crossover moves, and at V5 a global
  control variate with no enumeration beats V1's deepest rung.**
- ~~If an entry is wanted from this, the finding in §1.2 is the binding constraint, not
  the bypass: **the payoff must be sharp and the truth must resolve far below the
  sharpest estimator**, and this family's convolution quadrature stops at about 1e-8.~~
  **Built — `docs/win-candidates-12`, R1, 2026-12-28, and the quoted 1e-8 was wrong by
  seven decades.** This probe's truths are good to 8.0e-15–6.3e-14 against an
  independent inversion route, so the constraint binds at double precision rather than
  at the quadrature. The entry sits at `sharp = 2`, and its harness-graded ladder puts
  the implementable rule **82.123x** past V5's deepest authored rung and the same rule
  composed with that rung **38948.424x** past it — both larger than this probe's 48-seed
  figures.
- Still unmeasured, and now the obvious next question: **is the composed estimator
  reachable by a model?** Every figure in §10 is my own construction against my own
  reference. The corpus has twice been wrong about a ceiling it authored (wc6's
  pipeline beat my reference by 10.5x; P1's ladder was short by 642x), and the
  per-stratum control variate is the kind of thing a solver that already enumerates
  counts is one step away from. That is a harness question, and costs model budget.


## 10. Follow-up 1 — the control variate COMPOSES with the lever

> §12 re-measures this section's ladder on a variance-consistent scale (RMS rather
> than medians) in order to instantiate §7.11's cap. The composition verdicts below
> are unaffected — they are sign tests — but any product-vs-composition ratio taken
> off these medians is not: see §12.

`probe_compose.py`, both intensities, 48 paired seeds, 400 000 paths, the same
reduction. The construction is a **per-stratum** control variate: once the Poisson
count is enumerated, the conditional law inside count `n` is the `n`-fold jump
convolution, whose moments `E[S_n^k]` are exactly known — `sum_moments_exact` already
returns them per count, and `probe_smooth` mixes them against the Poisson weights and
throws the per-count structure away. Keeping it gives a separate degree-d polynomial
in each count, each with its own exact mean, each mapped to that count's own support
`[n·lo, n·(lo+scale)]`.

**At the pre-registered cubic, reduced over all 48 seeds** (`†` = one side under the
1e-7 truth floor, so not a measurement):

| payoff | med `r4` | med `r4+cv3` | `r4+cv3` vs `r4` | vs the global `cv3` | `r3+cv3` vs `r4` | verdict |
|---|---|---|---|---|---|---|
| | | | | | | **V1, `lam T = 0.30`** |
| probit b=2 | 2.338e-06 | 2.591e-07 | **11.921x** 46/48 | 33.935x 48/48 | 8.426x 47/48 | composes |
| probit b=4 | 2.486e-05 | 2.652e-06 | **7.427x** 44/48 | 52.560x 47/48 | 6.411x 43/48 | composes |
| probit b=8 | 7.421e-05 | 8.425e-06 | **7.809x** 45/48 | 72.584x 48/48 | 4.446x 39/48 | composes |
| digital | 1.415e-04 | 2.057e-05 | **6.401x** 45/48 | 50.587x 48/48 | 6.577x 43/48 | composes |
| **hinge — V1** | 2.734e-04 | 1.407e-05 | **18.506x 48/48** | **31.965x** 46/48 | **9.295x** 44/48 | **composes** |
| | | | | | | **V5, `lam T = 1.50`** |
| probit b=1 | 3.302e-06 | 1.108e-07 | **42.049x** 48/48 | 54.372x 48/48 | 29.298x 47/48 | composes |
| probit b=2 | 1.390e-05 | 1.255e-06 | **10.149x** 43/48 | 48.568x 48/48 | 12.156x 45/48 | composes |
| probit b=4 | 4.397e-05 | 6.285e-06 | **6.105x** 44/48 | 29.067x 47/48 | 6.212x 40/48 | composes |
| probit b=8 | 6.965e-05 | 1.654e-05 | **4.902x** 40/48 | 22.536x 47/48 | 4.404x 38/48 | composes |
| digital | 9.046e-05 | 2.554e-05 | **3.397x** 39/48 | 13.861x 47/48 | 4.073x 40/48 | composes |
| **hinge — V5** | 1.490e-04 | 7.475e-06 | **21.270x 46/48** | **20.148x** 46/48 | **22.156x** 47/48 | **composes** |

Every p-value in the table is below 1e-5 except three, the largest of which is
**6.2e-5** (`b=8` at V5, `r3+cv3`); the hinge rows are at 7.1e-15 (V1, 48/48) and 8.4e-12 (V5, 46/48).
`probit b=0.5` is void at both intensities and is omitted; at V5 `b=1` clears the
floor and at V1 it does not.

**The answer is composition, not replacement, and it is unanimous.** On every cell
that clears the truth floor, at both intensities, adding a per-stratum cubic to the
full lever is a resolved improvement over the lever, *and* the composed estimator is
a resolved improvement over the global control variate alone. The two things are not
the same lever seen twice.

**The authored ladders of V1 and V5 are short.** V1's published ladder tops out at
`r4`, 35.7x over the direct average; the composed estimator is **18.506x past that**
at degree 3 and **92.433x past it** at degree 5 (48/48, p = 0.00000). V5's is
**21.270x** and **104.894x**. This is the third time the corpus has found a ceiling it
authored was not the ceiling — wc6's pipeline beat my reference by 10.5x, P1's ladder
was short by 642x — and it is the first time on V1 and V5, whose entry texts state
their ladders as the available margin.

**The control variate is a superior SUBSTITUTE for stratifying, which matters more
than the composition.** `r3+cv3` — enumerate, weight by contribution, then a
per-stratum cubic, with **no stratified sampling at all** — beats the fully worked
`r4` by 9.295x at V1 and 22.156x at V5. Stratified sampling is not named in
`references/sde_manual.md`; a control variate is. So the cheapest route past V1's
deepest authored rung drops the one step the entry treats as the hard one and
replaces it with the one the manual hands the solver.

**Degree 1 adds exactly nothing, and that is the mechanism.** `r4+cv1` vs `r4` is
1.000x (25/48, p = 0.885) at V1 and 0.996x (21/48, p = 0.471) at V5. Enumerating the
count with exact Poisson weights *already* removes everything linear in the jump sum;
the control variate's value begins at the quadratic and is mostly the cubic. That is
why composition was not predictable from either measurement alone — the two levers
overlap exactly in their first-order term and nowhere else.

**The deterministic column predicted it, on all 14 cells.** Seed-free, from the
per-stratum L² residuals against the same convolution densities the truth uses:
predicted `+cv3 vs r3` against measured, as a ratio — V1: 1.41, 0.93, 0.76, 1.02,
0.65, 1.06, **0.99** (hinge); V5: 1.28, 0.93, 1.40, 1.17, 1.25, 1.32, **1.36**. Every
cell agrees within the ~2x magnitude noise a 48-seed paired geomean carries on a
heavy-tailed residual, and the hinge at V1 agrees to 1%: **31.9x predicted, 31.6x
measured**. Two independent routes, one with no sampling in it at all.

**The composed estimator is NOT biased, unlike the global one.** This was the first
thing to check, because §5 found the global exact-moment control variate biased in
its own estimated coefficients at high degree (t = 9.5 on the hinge at degree 8) and
the per-stratum form fits coefficients on as few as 200 draws inside the small
counts. Signed relative error over 48 seeds on the hinge: `r4+cv3` t = −0.83 (V1) and
1.36 (V5), `r3+cv3` t = 0.25 and −0.11, `r4+cv5` t = −0.92 and −0.20, one-sign
fraction 0.50–0.58 throughout. Clean. Stratifying the fit by count is what fixes it:
inside a count the conditional is smooth and low-curvature, so a cubic is a good
model rather than an overfit, which is the same reason the gains are large.

**One methodological note that is easy to get backwards.** At the smooth end the bias
diagnostic reads t = 7.83, 7.25 and 4.86 on `r4+cv5` (b = 0.5, 1, 2 at V1) with
one-sign fractions above 0.8 — and that is **the truth's** error, not the
estimator's. At `b = 0.5` the mean signed error is 1.7e-12 against a reference
resolved to about 1e-8. Once an estimator is far more accurate than the thing it is
measured against, its signed error measures the reference; the diagnostic inverts,
and the cells it fires on are exactly the ones already marked void.

> **AMENDED 2026-12-28 — the mechanism here is right and this paragraph's application
> of it is backwards.** `docs/win-candidates-12/probes/authorability.py` measured V1's
> own probit truths against an independent Gil-Pelaez inversion: **1.8e-15 at
> `b = 0.5`**, rising to 1.8e-13 at `b = 8`, where this paragraph assumed ~1e-8. A
> mean signed error of 1.7e-12 against a reference good to 1.8e-15 is **a thousand
> times larger than the reference's own error**, so at `b = 0.5` it is the estimator's
> bias after all and the diagnostic was reading exactly what it was built to read.
>
> The general point — that a signed-error diagnostic inverts once the estimator is
> better than the reference — stands, and it is worth keeping. What was wrong is
> *where* that happens. Here it would begin below about 1e-14, and no cell in either
> sweep is there; the cells this paragraph excused are measurements.


## 11. Follow-up 2 — the crossover moves with the intensity, and moves against V5

`probe_v5.py` reruns `probe_smooth.main` unchanged at `lam T = 1.50`. V1 and V5 are
the *same* process, strike and gate multiple; `problems.py` differs in the intensity
alone. Two things had to move with it and are not free parameters: `nmax` 14 → 24,
because the Poisson weight at 15 counts is 7.5e-08 at this intensity against below
1e-15 at V1's and would truncate the truth above its own resolution; and `s_hi`
7.2 → 12.8, the smallest count whose Poisson tail is under 1e-12, because leaving it
would evaluate the Legendre basis outside [−1, 1] on exactly the paths carrying the
tail. The self-check is against V5's own frozen literal: **relative gap 3.37e-13**.

| | V1 `lam T = 0.30` | V5 `lam T = 1.50` |
|---|---|---|
| `CV(g)` of the hinge | 8.19 | **2.77** |
| `cv3` (pre-registered) vs `r4` | **0.579x** 16/48 p=0.029 — resolved loss | **1.056x** 24/48 p=1.0000 — tie |
| `cv5` vs `r4` | **0.638x** 14/48 p=0.0055 — resolved loss | **2.610x** 34/48 p=0.0055 — **resolved win** |
| oracle degree vs `r4` | 0.638x (d=5) — resolved loss | **2.480x** (d=8) 35/48 p=0.0021 — **resolved win** |
| `auto` vs `r4` | 0.091x — resolved loss | 0.339x 15/48 p=0.013 — resolved loss |

**The intensity moves the crossover, and probe B's headline does not generalise.**
§1's reading 1 — "the lever holds against all three selection rules" — is a statement
about V1. At V5 the same pre-registered cubic *ties* the deepest authored rung, and a
degree-5 polynomial control variate in the jump sum, **with no enumeration, no
weighting and no stratifying**, beats it by 2.610x on a resolved sign test. The same
estimator at V1 loses by 1.57x. The 16-seed window — the one every published headline
in this corpus uses — says the same thing more strongly: `cv5` 3.535x (13/16,
p = 0.021) and `cv8` 4.319x (13/16, p = 0.021).

**The mechanism is measured, not guessed: V5's payoff is intrinsically smoother in
the conditioning scalar.** `CV(g)`, the share of the payoff's variance surviving the
Gaussian integration, falls from 8.19 to 2.77 on the identical payoff when the
intensity rises, because at `lam T = 1.5` the option is near the money
(`E[phi] = 0.293` against 0.0089) and the conditional expectation varies far less
relative to its own mean. V5's hinge therefore sits roughly where V1's `b = 2`–`b = 4`
sits, and that is precisely the window §1's reading 3 identified as the one where the
bypass wins. The sweep predicted V5's answer before V5 was run; it just was not read
that way, because the sweep was indexed by `b` and V5 is indexed by `lam`.

**What still protects the entry is degree selection, and only that.** `auto` — the
out-of-sample two-fold rule, the only one a solver could run — is a resolved loss at
both intensities (0.091x at V1, 0.339x at V5). At V5's hinge it picks degree 5 on 15
seeds, 12 on 19, 20 on 11, and the winning degree 8 on only 3 of 48. §5's finding is
what does the work: the failure past the good degree is a *bias* in the estimated
coefficients, and no variance-based rule can see a bias. The entry is not protected
by the lever being out of reach; it is protected by the solver not being able to tell
which polynomial to use.

**One consistency check worth recording.** This independent reimplementation
reproduces V5's published entry text where that text is checkable: conditioning on
the jump sum is *worse* than doing nothing (`r1` vs `r0` = 0.858x, against the
entry's "1.4x → 0.9x") and enumerating with paths spread equally across counts is
worth 1.071x (against the entry's "5.6x → 1.1x"). The deepest rung reads 13.2x here
against the entry's 18.4x, a different seed set and a different reduction on the same
construction.

## 12. The cap check — §7.11's ceiling, instantiated on V1 and V5

Run at **$0** by [`cap_check.py`](cap_check.py) after §10 measured the composition at
hundreds of times conditional Monte Carlo, which sits far past the *"~87x for a flat
ladder"* that `why-the-pipeline-wins.md` §7.11 publishes as a cap on composition depth.
Either that cap's `CV_payoff` term was doing work unaccounted for, or the cap is
narrower than its wording suggests. It is the second.

**§7.11's arithmetic is self-consistent and reproduces from its own stated inputs.**
From P1's `v = (2.0048, 1.9867, 1.9825, 2.0117)`, `w = 0.0199`, naive error
`7.2383e-03`, gate 0.12 and a million paths: `CV_payoff` **0.8062** (published 0.798),
the bound on `sqrt(prod(1+v_k))` **148.85** (published 150.3), the flat ceiling
**85.99** (published ~87), P1's own ceiling **1055.2** (published ~1065), and the
removal-gain prediction **63.646** against a measured 65.773 (published 64.23). All
five inside 2%, which is the rounding of the inputs as published. Nothing here is a
correction to P1's numbers.

**The cap has an assumption-free form, and stating it that way is what resolves the
question.** `prod(1+v_k)` and `CV_payoff` both cancel:

    ceiling(w) = slack / sqrt(w),        slack = gate / err_naive

where `w` is the share of the naive estimator's variance the deepest estimator still
samples. On P1: slack **16.58x**, a flat ladder's `w = (1+v)/prod = 0.03717`, and
`16.58/sqrt(0.03717) = 85.99x` — the published ~87x, with no factorisation anywhere.

**Instantiated on V1 and V5 the ceiling is not 87x. It is 4.70x and 5.24x.** The
number is set by how far inside its gate the entry's naive solver sits, and P1 sits
**3.5x further inside** than V1 and **3.2x further** than V5:

| | gate | `CV_total` | naive rel. err at `N` | **slack** |
|---|---|---|---|---|
| P1 | 0.12 | — | 7.2383e-03 | **16.58x** |
| V1 | 0.08 | 10.759 | 1.701e-02 | **4.70x** |
| V5 | 0.025 | 3.018 | 4.771e-03 | **5.24x** |

So the 87x is specific to P1's gate, path count and payoff CV. Quoting it as a
corpus-wide constant — which §7.11's wording invites and which I did when proposing
the next entry — is wrong by 18.5x on V1 and 16.6x on V5.

**And the line §7.11 draws is in the wrong place.** It says the cap *"bounds
removals"* and that *"a control variate whose moments are known exactly has no share
to leave."* On V1 and V5 the **removal half alone** is already past the ceiling:

| | removal alone (`r4` vs `r1`) | ceiling | past it by |
|---|---|---|---|
| V1 | **33.63x** | 4.70x | **7.2x** |
| V5 | **20.87x** | 5.24x | **4.0x** |

The enumeration is not a partial removal that leaves a layer sampled; it is an **exact
integration** of a discrete latent, and it leaves no share at all. The real boundary
is between a residual that is still **sampled** and one that has been **integrated or
projected exactly** — not between removals and control variates. P1's formula held at
2.3% precisely because P1's four removals each left the remaining layers sampled, with
`w = 0.0199` the still-sampled uniform; `r11-four-cv` escaped it for the same reason
V1's enumeration does.

**What actually binds on V1 and V5 is the truth's own resolution, four orders of
magnitude further out.**

| | deepest measured (`r4+cv5` vs `r1`) | truth-floor ceiling | headroom left |
|---|---|---|---|
| V1 | 2813x | **170,112x** | 46.0x |
| V5 | 2699x | **47,711x** | 16.2x |

**The multiplicativity reading taken off §10 was on the wrong scale, and it moves.**
§10 does not publish a product-vs-composition ratio; one was computed from its medians
(`0.975` at V1, `1.511` at V5) and reported in conversation, and it is wrong. §10's
geometric means are reduced over medians, and a median is ~0.67 of a standard error
for a normal but 0.38–0.46 of one on V5's heavier tail, which is exactly where the
apparent super-multiplicativity came from. A variance *share* needs an estimate of the
standard error, so this check uses the RMS relative error over the 48 seeds instead. On that scale V1 is `33.63 x 14.61 = 491.30` against a composed
**495.08**, ratio **1.008**, and V5 `20.87 x 19.89 = 415.10` against **443.93**, ratio
**1.069** — so **V5's apparent 1.511x super-multiplicativity was a
median-scale artifact** and both entries are multiplicative to within 7%. But the verdict moves
again with which standalone CV is used: against the *deterministic* asymptotic factor
(V1 10.89x rather than the in-sample 14.61x) the ratios are **1.352** and **1.112**.
The defensible statement is the weak one: **roughly multiplicative, and in no reading
sub-multiplicative** — which agrees in direction with P1's 32x-conservative reading
and with nothing stronger.

**Validation.** The ladder is carried on one scale: `r0` and `r1` from exact
quadrature (a closed-form conditional *second* moment, `E[(X-K)_+^2 | S]`, integrated
against the probe's own law of `S`), `r3` from the compose probe's deterministic
per-path variance, and every other rung by its RMS ratio to `r3`. The three rungs with
both an exact and a measured value agree: **RMS / exact SE = 0.959, 1.155, 0.980** at
V1 and **0.969, 1.010, 1.090** at V5. The truth reproduces both frozen literals
(4.04e-13, 3.37e-13) and `Var(g)` reproduces the compose probe's `global_var` to
5.2e-07 and 5.7e-07. `CV(g)` comes back as **8.193** and **2.771** against §11's
published 8.19 and 2.77.

**Two things this check does not settle.** The measured standalone cubic beats its own
deterministic asymptote by **1.342x** at V1 and 1.039x at V5 — in-sample coefficient
fitting, the same effect §5 measures as a bias, and it is why the multiplicativity
ratio is not pinned. And none of this is harness-graded: per §8.4 these are design
numbers computed outside `runner.run_solver`, so no published headline is restated
from them.

## Files

| file | what it is |
|---|---|
| [`probe_smooth.py`](probe_smooth.py) | the sweep: deterministic projection column, simulated 48-seed paired ladder, the summary of §1 |
| [`probe_smooth.json`](probe_smooth.json) | every per-seed error, the deterministic gains and residual shares, the summary, the `auto` degree picks |
| [`probe_bias.py`](probe_bias.py) | the signed-error diagnostic of §5 |
| [`probe_bias.json`](probe_bias.json) | its output |
| [`probe_compose.py`](probe_compose.py) | follow-up 1: the per-stratum control variate and the composition 2x2 of §10, at both intensities |
| [`probe_compose_lam030.json`](probe_compose_lam030.json) | its output at V1's `lam T = 0.30` — per-seed absolute and signed errors, the deterministic per-stratum residuals, the bias table |
| [`probe_compose_lam150.json`](probe_compose_lam150.json) | the same at V5's `lam T = 1.50` |
| [`probe_v5.py`](probe_v5.py) | follow-up 2: `probe_smooth.main` at `lam T = 1.50`, same code path |
| [`probe_v5.json`](probe_v5.json) | its output, §11 |
| [`cap_check.py`](cap_check.py) | §12: reproduces §7.11's cap from P1's inputs, then instantiates it on V1 and V5 from exact variances |
| [`cap_check.json`](cap_check.json) | its output — the variance ladder, the shares, the ceilings, the cross-checks |
