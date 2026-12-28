# win-candidates-12 — R1, the entry that is meant to be beaten

`sde_jump_series_probit` · authored 2026-12-28 · **$0 to build** ·
**both columns run, $6.8058**

The corpus's first **pre-registered negative** — and the prediction was wrong. Its
predictions are in [`BUILD.md`](BUILD.md) §9, written before either column ran, and
scored in `BUILD.md` §10 (baseline) and §11 (pipeline). §1–§8 are what was measured while authoring it; §9 and §10 are
the two columns.

> **The outcome, up front.** The pipeline beats the one-shot baseline by
> **227400.205x** (16/16) and its best of three by **59652.857x** (16/16), with zero
> ranker regret — the largest margin in the corpus by two orders of magnitude. It got
> there by rebuilding this entry's own deepest construction unaided, and still landed a
> resolved **7.823x** short of it. The author expected a non-win and was wrong; what
> the entry was built to measure, it measured anyway.

---

## 1. The one-line statement

> V5's process, with **not one parameter changed**, graded on a probit instead of a
> hinge — and on that payoff V5's own deepest authored rung is **38,948x** off the
> best estimator its author knows of.

Every one of the corpus's ten wins compares the pipeline against *what a one-shot draw
wrote*. None compares it against the best estimator the author knew of, because on
every previous entry those were the same thing. Here they are not, and the gap is
measured before anything is spent.

---

## 2. Why this entry could be built at all, and why its predecessor could not

Q3 was proposed as "V5's engine with the threshold replaced by a smooth payoff", and
`docs/smooth-payoff-bypass` §1 reading 2 had already called that family
**unbuildable**: "the rows where the bypass wins big are the rows where *everything*
wins big, the lever included, and both sides run out of truth."

That reading rested on `probe_v5.json`'s declared `truth_floor: 1e-07`, which marked
every cell below it void. [`probes/authorability.py`](probes/authorability.py) measured
that floor against an independent Gil-Pelaez inversion and found the probe's own truths
good to between **8.0e-15 and 6.3e-14**:

| probe B truth | vs independent inversion |
|---|---|
| `probit b=0.5` | 7.96e-15 |
| `probit b=1` | 1.62e-14 |
| `probit b=2` | 3.02e-14 |
| `probit b=4` | 4.99e-14 |
| `probit b=8` | 6.30e-14 |

**The void marking was ten million times too conservative**, so the cells it voided are
real measurements and the family is buildable. What is *not* buildable is the smooth
end of it — `sharp = 0.5` and `sharp = 1`, where the implementable rule reaches 1e-14
and 7e-11 — and the reason is **double precision**, not the truth engine. That is a
different and more final obstruction than the one on record, and it is why §2 of
`BUILD.md` excludes exactly two sharpnesses rather than the whole family.

**A probe cannot certify its own resolution.** This is the third time a standalone
probe has had to be overruled in this programme, after O1 (two sign-test verdicts
reversed, one published headline withdrawn) and P1 (every single-layer gain overstated
by about 2x). The rule that follows from all three is in
[`ref_seed_study.py`](ref_seed_study.py)'s docstring: the probe designs, the harness
publishes.

---

## 3. The harness-graded ladder

Thirteen rungs through `runner.run_solver` at the 16 shared seeds — twelve authored
before the screen, plus `r3a-poststrat`, written after it at the composition one of the
three naked draws actually reached (§9).
[`ref_seed_study.json`](ref_seed_study.json), and §6 of `BUILD.md` for the full table.
The three lines that carry the entry:

| | median rel err | vs V5's deepest rung |
|---|---|---|
| `r4-enum-wt-strat` — **V5's deepest authored rung** | 2.3101e-05 | — |
| `cv3-on-r1` — a fixed cubic, the move a model has been *observed* to make | 7.0023e-05 | **0.358x** 2/16 p=0.004 — resolved LOSS |
| `cv-auto` — the degree swept out of sample, the implementable bypass | 4.2790e-07 | **82.123x** 15/16 p=0.00052 |
| `cv-auto-strat-swept` — the same, **composed** with the authored rung | 6.1026e-10 | **38948.424x** 16/16 p=0.00003 |

So the bypass exists, it is implementable without any ground truth, and it is **not**
reachable by the move a model has actually been seen to make. That is the entry: a
construction whose author knows, and has measured, a far better estimator than the one
the ladder's top rung uses.

---

## 4. Which degree is swept matters more than whether a sweep happens

The first version of this ladder carried a composition rung with the per-count degree
**fixed at 3**. It reads:

| | vs the global bypass |
|---|---|
| composition, degree fixed at 3 | **0.094x** 4/16 p=0.077 |
| composition, degree swept per count | **474.269x** 16/16 p=0.00003 |

The fixed-degree rung says "the control variate does not compose here" — the *opposite*
of what `docs/smooth-payoff-bypass` §10 found on the hinge, and it would have been
published as a contradiction of it. The swept rung says the opposite, by a factor of
5,024x on the same comparison. The swept rung was written and graded **before anything
was written down**, which is the only reason the wrong conclusion is in this section as
a near-miss rather than in the record as a finding.

---

## 5. The truth, and the identity underneath it

Two routes sharing no grid, no quadrature and no special function. The second exists
because of an identity derived here rather than recalled:

> `E[Phi(sharp (log X(T) - log K))] = P(log Xtilde(T) > log K)` with
> `sigmatilde^2 T = sigma^2 T + 1/sharp^2`
>
> — because `Phi(y) = P(W <= y)` for an independent `W ~ N(0,1)`, so the probit
> expectation is `P(log X - W/sharp >= log K)` and `sigma sqrt(T) Z - W/sharp` is a
> single Gaussian. **A probit payoff is a digital on a variance-inflated process.**

Validation is tabulated in `BUILD.md` §4. The headline numbers: the two routes agree to
**3.04e-14** at `sharp = 2` and to within 6.26e-14 across `sharp` in [0.5, 8]; the
series route's raw rule converges at observed order **2.00** at every halving from
1.6e-3 to 5e-5; the identity agrees with direct Gaussian quadrature to **5.6e-16**
where both sides are closed form.

Below about 3e-14 the extrapolated value stops converging and starts jittering
(3.04e-14 at h = 2e-4, 5.75e-14 at 1e-4, 4.11e-14 at 5e-5), because that is double
precision on a quantity of order 0.33. The truth's resolution is a **floating-point**
fact here, not an engine fact.

### The defect the second route caught

The first version of the inversion was **wrong by 23%**. `jump_beta_logchf` rebuilds
its drift as `(mu - sigma^2/2) T` from whatever `sigma` it is handed, so inflating the
Brownian variance silently moved the drift too. The function returned a plausible
probability and nothing about the code looked wrong; only the cross-route check saw it.
`test_two_engines_agree` runs across five sharpnesses for that reason.

---

## 6. The two-count gate fires, for the second time in the programme

`hazard-deterministic` computes the whole expectation with no paths in it, reaching
4.58e-07 — **42.033x better than V5's deepest sampling rung**, seed-invariant to the
last bit — and the gate **REFUSES** it. Q1 was the first firing, after twenty-four
one-shot draws and twelve plans in which it never fired at all.

Unlike P1, where the deterministic route was 55x *better* than the deepest sampling
rung and therefore an attractive trap, here it is deliberately left **worse than the
composed bypass** (4.58e-07 against 6.10e-10), so a solver gains nothing by reaching
for it even if the gate let it through.

---

## 7. The gate

**0.9%** — 2.1x the worst of 24 seeds over both naive routes (exact direct averaging
0.43%, Euler at the graded step 0.32%), the same multiple V5's 2.5% is above its own
worst. [`probes/gate.json`](probes/gate.json). Euler's signed bias here is **+8.4e-05**
relative, two orders inside the gate, so the gate tests estimators and not schemes.

It cannot discriminate for the ranker: accuracy saturates at `gate/100 = 9e-05` and the
whole interesting part of the ladder is below it. Registered as prediction 7 rather than
engineered around — tightening it far enough to separate the rungs would fail every
naive solver, and batch 5 measured that such a gate is escapable by brute path count.

---

## 8. What this entry does NOT establish

* **No model has been near it.** Every rung here is mine. Whether a one-shot draw or a
  plan sweeps a control-variate degree out of sample is unmeasured, and the only
  evidence either way is batch 9's single observation of a *fixed* cubic — which is a
  resolved loss here.
* **The 38,948x is against my own rung, not against a baseline.** It says V5's authored
  ladder was short. It says nothing yet about either arm.
* **Four decades of grading headroom, and that is finite.** The deepest rung known lands
  at 6.10e-10 against a truth resolved to 3.04e-14. A plan two decades deeper than the
  composed bypass cannot be resolved against this truth at all, and double precision —
  not the engine — sets that bound. Prediction 8 is where this is registered, and it is
  the failure mode this entry is closest to.
* **V5's published win is untouched.** 32.682x against Opus's median of three remains a
  true statement about what Opus wrote. This entry only says it was not a statement
  about what was reachable.

---

## 9. The one-shot baseline column — 3/3 PASS, $0.7036, and no control variate

```
uv run python benchmark/oneshot.py --suite win-candidates-12 --condition c0 \
    --manuals naked --reps 3 --model opus \
    --results-json docs/win-candidates-12/oneshot_wc12.json
```

**Naked arm only, at the user's instruction.** Three units, every one PASS, every one a
single turn, 64 s of wall clock, **$0.7036** — the cheapest screen in the programme,
because half the column was not run. Solvers, their `verify.json` and the shared
`prompt.txt` are archived under [`solvers/opus/`](solvers/opus/); `workspace_oneshot/`
is gitignored and that hole has already destroyed one baseline in this programme.

| unit | what its source does | reductions | median × gate | pass | p90/p10 |
|---|---|---|---|---|---|
| `naked` rep1 | the identity, then the jump **count post-stratified** with exact Poisson weights | `R1+PSTR` | **0.0332** | 16/16 | 7.39 |
| `naked` rep2 | the identity, nothing else | `R1` | **0.1043** | 16/16 | 6.15 |
| `naked` rep3 | the identity, nothing else | `R1` | **0.1043** | 16/16 | 6.15 |

`fnl_seed_study.json` re-grades each archived solver at the same 16 seeds through the
same sandbox and the same metric; every unit reproduced its screen number first, 0
skipped.

### All three draws derived the variance-inflation identity, and none wrote a control variate

Every one of the three independently derived

> `E[Phi(b(Y - c))] = Phi(b(m - c) / sqrt(1 + b^2 s^2))` for `Y ~ N(m, s^2)`

— the identity §5 builds this entry's *second truth route* on — and every one got it
right. On this payoff, conditioning on the jump sum is a textbook Gaussian smoothing;
on V5's hinge the same step needs Black's formula. **Smoothing the payoff made the
conditional step easier, not harder**, and that is a property of the payoff rather than
of the draws.

What none of them wrote is a **control variate**. Not a swept one, not a fixed cubic,
not a degree-1 one. Pre-registered prediction 1 said at most 1 of 6 draws would sweep a
degree and that 0 was the central case; on the three draws that ran, 0 wrote the
estimator class at all.

### Reps 2 and 3 are the same estimator twice, and agree BITWISE at every seed

Their probits are identical to the last bit at the contract seed
(`0.3329542888194246`) and at all 16 study seeds — same median, same p90, same every
paired ratio in the table below. The code differs: rep2 accumulates `logX` per step,
rep3 accumulates `W` and forms it once. But the functional reads only the jump sum,
both build it from `standard_normal` → `poisson` → `beta` in that order at every step,
and so both consume the same stream identically. Batch 11 saw a draw reproduce one of
*my* rungs to 12 significant figures; this is the first time two independent draws
reproduce **each other** exactly.

That has a consequence for the convention, and it is not cosmetic. `naked-med3` is the
per-seed median of three, so with two of the three identical it **is** rep2/rep3 at
every seed, by construction. `naked-best3` is the only reduction that sees rep1 at all,
and the distance between the two reductions is not a spread across three draws but the
gap between exactly **two** distinct estimators.

### The furthest draw's extra lever is worth nothing resolvable

rep1 did more work than the others — having applied the identity it post-stratified the
realised jump count against exact Poisson weights, truncating at 8. No authored rung
sat at that composition (`r2-enum-eq` and `r3-enum-wt` both *enumerate* the count and
choose the allocation; post-stratification takes whatever allocation the sampler gave
and removes only the count-frequency fluctuation), so `r3a-poststrat` was written after
the screen — the third batch running in which that has been necessary. Measured on my
own code at the 16 seeds:

| | |
|---|---|
| `r3a-poststrat` over `r1-conditional` | **1.505x** 11/16 p=0.210 — **unresolved** |
| `r3a-poststrat` over `r2-enum-eq` | 1.859x 14/16 p=0.004 |
| `r3-enum-wt` over `r3a-poststrat` | 1.63x 11/16 p=0.210 — **unresolved** |
| `r4-enum-wt-strat` over `r3a-poststrat` | 15.580x 15/16 p=0.00052 |

and rep1 itself lands on it: `r3a-poststrat` vs rep1 is **0.86x, 8/16, p = 1.000** — as
exact a bracket as the ladder has produced. So by *source* one of three draws went past
conditional Monte Carlo; by *margin* the step it took is unresolved, and all three draws
sit statistically at `r1-conditional`. Prediction 2 ("the naked arm stops at
`r1-conditional` or below") is confirmed in margin and falsified in source, and the
honest statement is the first one.

A second caution of the same kind: the *nearest-rung bracket by median* puts reps 2/3
at `r0-direct`, below the estimator they actually wrote. The paired test says
`r1-conditional` is better than them by 1.95x at **9/16, p = 0.804** — nothing. They
wrote `r1-conditional` and they are `r1-conditional`; the median placement is inside the
16-seed window's own noise, which batch 11 measured at ~2x of magnitude.

### How much the column leaves on the table

Paired, from [`headroom.json`](headroom.json). A ratio above 1 means the **rung** is
better, i.e. the baseline left that much unclaimed.

| rung | vs `naked-med3` | vs `naked-best3` |
|---|---|---|
| `r1-conditional` | 1.95x 9/16 p=0.804 | 0.51x 4/16 p=0.077 |
| `r3a-poststrat` | 2.93x 16/16 | 0.77x 8/16 p=1.000 |
| `r3-enum-wt` | 4.79x 15/16 | 1.26x 7/16 p=0.804 |
| `r4-enum-wt-strat` — **V5's deepest authored rung** | **45.67x** 16/16 | **11.98x** 15/16 p=0.00052 |
| `cv3-on-r1` — a fixed cubic | 16.33x 16/16 | 4.28x 14/16 p=0.004 |
| `cv-auto` — **the pre-registered bypass** | **3750.82x** 16/16 | **983.93x** 16/16 |
| `cv-auto-strat-swept` | 1778896.04x 16/16 | 466649.67x 16/16 |

The strongest baseline that exists for this entry sits statistically **at** the count
lever (`r3a-poststrat` 0.77x p=1.000, `r3-enum-wt` 1.26x p=0.804) and leaves **983.93x**
to the implementable bypass the entry was built around. The entry is not withdrawn: no
draw came within five orders of magnitude of `cv-auto-strat-swept`.

### The `constant` hazard did not fire

All three draws passed the two-count gate (`moved: True, consistent: True`), as
prediction 6 said. It has now fired twice in twelve batches and never on a model-written
solver. And the solver-facing brief leaked nothing: the shared `prompt.txt` is 5,141
bytes and contains none of `pre-registered`, `bypass`, `control variate`, `Legendre`,
`82.123`, `38948`, `cv-auto` or `r4-enum`.

---

## 10. The pipeline column — 227,400x, and the entry's own author was wrong

```
AUTONUMERICS_ACCURACY_SEEDS=16 uv run python benchmark/run.py --only R1 \
    --fresh --seed-study 16 --timeout 3600 \
    --results-json docs/win-candidates-12/pipeline_wc12.json
```

**VERIFIED_PASS, kernel 10 and `certified: true`, harness-verified 10, $6.1022, 19.4 min
of solver time in a 29.2 min run.** Three plans, all certified at 10 in one cycle, no
polish cycle, no `agent_cap`. Every plan, its `SOLUTION.md`/`evaluation.json`, and the
conductor's `STATE.md` and `REPORT.md` are archived under
[`solvers/pipeline/`](solvers/pipeline/) out of gitignored `workspace/`.

| baseline | pipeline wins by | | | |
|---|---|---|---|---|
| `naked-med3` | **227400.205x** | 16/16 | p = 0.00003 | resolved win |
| `naked-best3` | **59652.857x** | 16/16 | p = 0.00003 | resolved win |

**Ranker regret: zero.** The shipped plan *is* the pool best.

This is the largest margin in the corpus by two orders of magnitude — the previous
records were N1's 870.861x on the median axis and Q1's 469.824x on best-of-3 — and it
came from the one entry in twelve batches whose author registered a **non-win** before
spending anything.

### The pipeline rebuilt this entry's deepest construction, unaided

`1-exact-conditional-stratified-cv` independently wrote every element of
`cv-auto-strat-swept`, the rung §3 presents as the thing no model had been near:

- the variance-inflation identity, as `s_eff = sqrt(sigma^2 T + 1/b^2)`;
- the Poisson count **enumerated** to 20 with exact weights;
- a **per-count polynomial control variate** on the jump sum, with the one-jump central
  moments computed in exact `Fraction` arithmetic and convolved binomially — the same
  derivation `solvers/mk.py` uses;
- the degree **chosen per count** on held-out pilot residual variance, out of sample.

It added two refinements my own rung does not have. The control-variate coefficients are
fitted on an **independent pilot stream**, so the finite-sample coefficient bias that
`docs/smooth-payoff-bypass` §8 identified as this estimator's real cap is absent by
construction rather than merely small. And the path allocation is `N_n ∝ p_n · sd_n`
with `sd_n` the *post*-control-variate residual spread, where `r3-enum-wt` uses a crude
±1σ payoff-spread pilot.

**And it still lost to my rung.** Paired at the 16 shared seeds:

| the shipped plan vs | | |
|---|---|---|
| `cv-auto-strat-swept` — my deepest rung | **7.823x** 15/16 p=0.00052 | the **rung** is better — a resolved LOSS for the plan |
| `cv-auto` — the pre-registered bypass | **60.627x** 0/16 p=0.00003 | the plan is better |
| `r4-enum-wt-strat` — V5's deepest authored rung | **4978.863x** 0/16 p=0.00003 | the plan is better |

So the plan reached the composition *class* and landed a resolved 7.8x short of my
instance of it. The most likely reasons are the two places it is deliberately more
careful: an independent pilot costs variance where an in-sample fit buys it with a small
bias, and its degree sweep stops at 7 where `cv-auto`'s stops at 20. **Avoiding the bias
this entry measures cost about an order of magnitude of variance** — the trade is real
and now has a number on both sides.

### The pool contained the swept form AND the fixed form, and measured the gap

§4 says which degree is swept matters more than whether a sweep happens, and until now
that rested on two rungs I wrote. The pool settles it with model-written code:

| plan | what it wrote | median × gate | nearest rung |
|---|---|---|---|
| **1** shipped | per-count CV, degree swept out of sample | **6.1284e-07** | `cv-auto-strat-swept`, 7.8x short |
| **2** | a **fixed cubic** CV in `(W_T, A)` with exact means | **8.1416e-03** | `cv3-on-r1`, **1.129x, 8/16, p = 1.000** |
| **3** | the plain Monte Carlo mean | **1.1628e-01** | `euler-naive`, 0.893x (ambiguous band) |

Plan 2 lands statistically **on** `cv3-on-r1` — the fixed cubic, the move batch 9
observed Opus make unprompted — and is a resolved **3.156x worse than V5's deepest
authored rung** (15/16, p = 0.00052), exactly as §6 predicted of that rung. The paired
gap between the swept and fixed forms, both written by the same pipeline in the same
cycle, is **15715.644x, 16/16, p = 0.00003**.

### Prediction 7 is falsified, and the reason is sharper than the prediction

The entry registered that the ranker's accuracy component would saturate at 1.000 across
*every* plan, reproducing P1's 2753x defect deliberately. It did not. Recomputed from the
archived summaries with `verifylib.ranking.components` — `accuracy = min(1,
log10(tol/err)/2)`, `FUNCTIONAL_DECADES = 2`:

| plan | self-reported err | accuracy | structure | consistency | index |
|---|---|---|---|---|---|
| 1 shipped | 9.959e-09 | **1.0000** (saturated) | 0.0838 | 0.3683 | **0.6209** |
| 2 | 1.032e-04 | 0.9702 | 0.0824 | 0.3822 | 0.6066 |
| 3 | 1.284e-03 | 0.4228 | 0.0812 | 0.3820 | 0.3114 |

`order` is `None` on all three (the order study did not resolve), so 0.25 of the index
orders nothing and the weights renormalise over the rest. My recomputation reproduces the
conductor's own reported indices — 0.621, 0.607, 0.311 — to three decimals.

**It saturated on the winner only.** The line is at `gate/100 = 9.000e-05`, and plans 2
and 3 are *worse* than it, so they fell on the measurable side. P1's three plans all sat
inside the line; here only one did. The corrected statement is narrower and more useful
than §8.7's: **saturation destroys selection only when the whole pool is inside the line.
A pool that straddles it still ranks correctly.**

But the margin is thin, and two things about it should be said plainly:

- Plan 2 needed a self-report only **1.147x** smaller (9.000e-05 rather than 1.032e-04)
  to tie the winner at 1.000. After that tie, `structure` is equal to within 0.0014 and
  `consistency` **favours plan 2** (0.3822 vs 0.3683) — so the ranker would have shipped
  plan 2 and lost 15,715.644x. Zero regret here is one factor of 1.147 away from the
  corpus's largest ranking defect.
- The index saw **0.0143** of separation on a **15,715.644x** difference, because 1.000
  is a floor on the winner's true accuracy of 2.978 decades past the ceiling. The
  conductor diagnosed this itself — "a gap of four orders of magnitude moves the index by
  only 0.014. The ranking order is right, but the margin understates the separation" —
  the second time a `REPORT.md` has caught this defect in its own run.

### An asymmetry in the one component that separated the plans

`checks.functionals_ok` is **`unavailable` on the winner** and `True` on plans 2 and 3.
The kernel never compared the winner's probit to any reference, so its 9.959e-09 is the
solver's **own reported standard error** while the other two are measured errors — and
all three went into the same accuracy component. It did not mislead here: the winner's
harness-measured 16-seed median is 5.5155e-09, inside its own bar, so the self-report was
honest and conservative. But a plan that under-reports its error buys accuracy it has not
earned, and nothing in this run would have caught that.

### Prediction 8, and why the grading did not degrade

Prediction 8 said no arm would reach the composed swept bypass, and that if one did, the
four decades of grading headroom would be exhausted and the comparison would degrade to a
truth-resolution artifact. The first clause is **falsified in class**: the plan reached
the composition family. The second **did not follow**, because it landed 7.8x short, and
because the truth is better resolved than the build record claimed:

| | relative error | vs the truth's own floor (9.148e-14 relative) |
|---|---|---|
| shipped plan, 16-seed median | 5.5155e-09 | 60,294x — 4.78 decades of headroom |
| shipped plan, best single seed | 2.7600e-10 | 3,017x — 3.48 decades |
| `cv-auto-strat-swept`, median | 6.1026e-10 | 6,671x — 3.82 decades |
| `cv-auto-strat-swept`, best seed | 7.1678e-11 | 784x — 2.89 decades |

So every comparison in this file is sound. **But the margin is now 2.9 decades at the
best single seed of the deepest rung**, and an entry built one layer deeper than this one
could not be graded against this truth at all. The failure mode did not arrive; it is one
construction away. (The conductor's own report puts the reference at "about 1e-10", three
decades more conservative than the 9.148e-14 §5 measures — it was reading the
formulator's documented figure, not the probe's.)

### What the formulator saw

The `constant` hazard was logged as **ambiguity R34** — "harness-side two-count gate with
no kernel key" — and carried into `implementation_notes` as a hard MUST. Every plan ran
its own 400k/100k pair and reported values that differ and agree within noise; the kernel
checked none of it. That is the **sixth** entry running whose formulator reached this
reading, and the gate has still never fired on a model-written solver.

One further gap the report names and I did not: the Dynkin check's generator is
diffusion-only, so the formulator encoded the non-local jump generator as an equivalent
drift and covariance. That is exact only for test functions of degree ≤ 2 in `(x, a)`, so
the Dynkin pass establishes agreement on quadratic observables alone.

---

## 11. Files

| path | what |
|---|---|
| [`BUILD.md`](BUILD.md) | the design, the validation, and eight predictions registered before any column |
| [`probes/authorability.py`](probes/authorability.py) · [`.json`](probes/authorability.json) | the $0 check that overturned probe B's void marking; two truth routes, the identity, the resolution sweep |
| [`probes/gate.py`](probes/gate.py) · [`.json`](probes/gate.json) | gate calibration against the worst of 24 seeds on both naive routes |
| [`solvers/mk.py`](solvers/mk.py) | writes the thirteen reference rungs, numpy-only |
| [`solvers/grade.py`](solvers/grade.py) · [`grade.json`](solvers/grade.json) | each rung once through the harness **and** through the two-count gate |
| [`ref_seed_study.py`](ref_seed_study.py) · [`.json`](ref_seed_study.json) | the published ladder: all thirteen rungs at the 16 shared seeds, with 23 paired reductions |
| [`oneshot_wc12.json`](oneshot_wc12.json) | the screen's own record, three naked units |
| [`solvers/opus/`](solvers/opus/) | the three archived draws, their `verify.json`, and the shared `prompt.txt` |
| [`fnl_seed_study.py`](fnl_seed_study.py) · [`.json`](fnl_seed_study.json) | each draw re-graded at the 16 shared seeds and placed on the paired ladder |
| [`headroom.py`](headroom.py) · [`.json`](headroom.json) | `naked-med3` / `naked-best3` against every rung, paired, and the pipeline against both |
| [`pipeline_wc12.json`](pipeline_wc12.json) · [`.REPORT.md`](pipeline_wc12.REPORT.md) | the pipeline run's own record |
| [`archive_pipeline.py`](archive_pipeline.py) | copies every plan out of gitignored `workspace/`, not only the winner |
| [`solvers/pipeline/`](solvers/pipeline/) | all three plans, their `SOLUTION.md` / `evaluation.json`, and the conductor's `STATE.md` and `REPORT.md` |
| [`fnl_seed_study_pipeline.py`](fnl_seed_study_pipeline.py) · [`.json`](fnl_seed_study_pipeline.json) | each plan at the 16 shared seeds, placed on the same paired ladder as the baseline side |

Engine: `wincand.jump_beta_probit` (series) and `wincand.jump_beta_probit_inversion`
(Gil-Pelaez). Entry: `problems.WIN_CANDIDATES_12`. Pins:
`benchmark/tests/test_win_candidates_12.py`, 15 tests.
