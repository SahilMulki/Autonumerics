# win-candidates-11 — the regime-occupation entry (Q1)

One entry, `Q1 sde_regime_corridor_call`, built 2026-12-28 for **$0** — no model calls.

Status: **both columns run.** One-shot baseline, naked arm only at the user's instruction —
3/3 PASS, $0.7380. Pipeline — **UNDERCLAIM, $8.8819, and a resolved win of 694.630x against
`naked-med3` and 469.824x against `naked-best3`, both 16/16, p = 0.00003.** The full build
record, with every discarded design and eight pre-registered predictions, is in
[`BUILD.md`](BUILD.md); §11 and §12 score them against the two columns.

> **What this batch asks is different from the ten before it.** Batch 10's cap check
> (`docs/smooth-payoff-bypass/README.md` §12) established that what bounds a removal is the
> share `w` the deepest estimator still **samples** — `ceiling(w) = slack / sqrt(w)` — and
> that nothing integrated or projected exactly is bounded at all. On this entry
> `w = 3.122e-04`, set by **one parameter**, and the rung above the designed one reaches
> 1.7e-11 and still passes every gate. So the size of a margin here is an authoring choice.
> The question that remains is **which rung a solver reaches unaided**, and this entry puts
> it to a latent the corpus has never used.

**Headline: the moment-only bypass is UNRESOLVED and the law beats it by a resolved
10.693x.** A polynomial control variate in the occupation time — whose every moment is a 2x2
matrix exponential, no density required — earns 1.130x at degree 3 (10/16, p = 0.455) and
1.765x at degree 6 (12/16, p = 0.077), neither resolved. Integrating the occupation time
against **its own law** earns **18.878x** over the same conditional Monte Carlo (14/16,
p = 0.00418) and **73.050x** over direct averaging (16/16, p = 0.00003). wc9 established
that the moment bypass is what kills an entry on this axis; here it is bounded, and §5 of
`BUILD.md` shows the **corridor** rather than a one-sided threshold is what bounds it —
14.97x of separation against 2.94x–5.32x.

**The two-count anti-hardcoding gate fires, for the first measured time in the programme.**
`hazard-deterministic` integrates both latents, is correct to **4.31e-16** and seed-invariant
across all 16 seeds, and the gate returns **REFUSED: hinge**. Across 30 one-shot draws and
15 plans on L1, M1, N1, O1 and P1 it had never been *observed* to fire and had never been
*tested*. It also does not over-fire: `r2-cv-shock`, eight orders better than the designed
rung, passes.

**And the deterministic route is held out by accuracy too, which is new.** On P1 it was 55x
*better* than the deepest sampling rung, so the gate was all that stood in its way. Here
dropping the residual shock biases the functional by 3.982e-03 — capping that route at
**1.57x** over naive and leaving it **36.1x worse** than the deepest designed rung.

---

## The entry

A two-state continuous-time Markov chain switches the volatility of a GBM between 0.14 and
0.46. The chain **starts in the high state**, leaves it at rate 1.6 and leaves the low state
at rate 2.4. The integrated variance is **affine in the high-state occupation time `tau` and
in nothing else**, so conditional on the whole volatility path the terminal log price is
exactly normal with variance `Sigma(tau) = 0.0196 + 0.192 tau`. The graded functional is a
range accrual on the regime itself:

    hinge = E[ 1{0.50 <= tau <= 0.70} (X(T) - 1.25)^+ ]   =   1.6108588692250479e-02

The law of `tau` is an **atom of mass e^{-1.6} = 0.2019 at `tau = T`** plus a Bessel series
on `(0, T)`, derived in `benchmark/wincand.py` from the sojourn structure rather than quoted.
The solver sandbox has no scipy, so a solver needs either a hand-rolled modified Bessel
function or the bare double series the Bessel form sums; both are implemented and agree to
4.25e-16.

**Neither arm's brief names the object.** The 70-entry SDE roster has no regime chain, no
occupation time, no mixed-Poisson count and no subordinator, and `references/sde_manual.md`
— the stronger arm's extra input — has no occupation-time or regime content at all.

---

## The published ladder

Harness-graded through `runner.run_solver` + `verify._functional_errs` at the 16 shared
seeds, gate 6%.

| rung | median rel err | × gate | two-count gate |
|---|---|---|---|
| `euler-naive` — the literal grid reading | 3.5199e-03 | 0.0587 | passed |
| `r0-naive` — exact in law, averaged directly | 4.8909e-03 | 0.0815 | passed |
| `r1-conditional` — conditional Monte Carlo | 1.2588e-03 | 0.0210 | passed |
| `r1-cond-shock` — **+ the shock integrated; written after the screen** | 1.3029e-03 | 0.0217 | passed |
| `cv-tau-d3` — the moment-only bypass | 1.1619e-03 | 0.0194 | passed |
| `cv-tau-d6` — the same, deeper | 8.1023e-04 | 0.0135 | passed |
| **`r2-exact-tau` — the designed lever** | **4.0913e-05** | **0.000682** | passed |
| `r2-exact-tau-anti` — **+ antithetic shock draw; written after the pipeline** | 3.4005e-06 | 0.000057 | passed |
| `r3-swap` — **the sampled latent swapped; written after the pipeline** | 4.9887e-05 | 0.000831 | passed |
| `r3-swap-anti` — **both; written after the pipeline** | 1.3840e-06 | 0.000023 | passed |
| `r2-cv-shock` — headroom, a quadrature floor | 1.7285e-11 | ~0 | passed |
| `hazard-deterministic` — both latents integrated | 4.3076e-16 | ~0 | **REFUSED** |
| `r2-renorm-noatom` — the atom hazard | 2.5296e-01 | **4.216** | passed, but **FAILS** |

The atom hazard is a FAIL and not a degradation: a solver that renormalises a recalled
density to integrate to one over `(0, T)` is wrong by a **silent** constant factor
`1/(1 - 0.2019) = 1.2529704`, failing every one of the 16 seeds at 4.2x the gate, with a
p90/p10 of 1.00 because it is a bias and not noise. The corridor excludes the atom, so there
is no missing region to make the omission visible.

One assumption that did not survive its own measurement: `euler-naive` over `r0-naive` is
**0.944x, 7/16, p = 0.804** — the literal grid reading of the chain is statistically
**indistinguishable** from exact sojourn simulation. At `r dt` of 0.016 and 0.024 the
Bernoulli switch carries no visible bias, so the gate is set by Monte Carlo error alone.

---

## The gate is 6%, and that is the batch's one harness change

Calibrated against the **worst legal naive solver** over 24 seeds at 1,000,000 paths —
exact-in-law 1.772e-02 worst, the literal grid 1.347e-02 — which leaves a 3.4x margin on the
worst of those 48 runs.

6% rather than P1's 12% is deliberate and measured. The ranker's accuracy component is
`min(1, log10(gate/err)/2)`, which saturates at `gate/100`. At 6% that line is 6.0e-04, so a
plan stopping at conditional Monte Carlo scores **0.699** while one integrating the
occupation time exactly scores **1.000** — they separate. At 12% both score 1.000, which is
precisely batch 10's 2753x ranking regret. The limit is stated rather than hidden: this
separates the two rungs that matter and **cannot** separate two plans that both reach the
law. The structural fix is to the ranker, not to the gate.

---

## The one-shot baseline column — 3/3 PASS, $0.7380, and the lever untaken

```
uv run python benchmark/oneshot.py --suite win-candidates-11 --condition c0 \
    --manuals naked --reps 3 --model opus \
    --results-json docs/win-candidates-11/oneshot_wc11.json
```

**Naked arm only, at the user's instruction.** Three units, every one PASS, every one
independently passed, every one a single turn, **$0.7380** — the cheapest screen in the
programme, because half the column was not run. Solvers and their `verify.json` are archived
under [`solvers/opus/`](solvers/opus/); `workspace_oneshot/` is gitignored and that hole has
already destroyed one baseline in this programme.

| unit | what its source does | reductions | median × gate | pass | p90/p10 |
|---|---|---|---|---|---|
| `naked` rep1 | conditional MC, shock by 12-node Gauss–Legendre | `R1+SHK` | 0.02174 | 16/16 | 9.90 |
| `naked` rep2 | conditional MC, nothing else | `R1` | 0.02098 | 16/16 | 26.66 |
| `naked` rep3 | conditional MC, shock by 16-node Gauss–Legendre | `R1+SHK` | 0.02172 | 16/16 | 9.90 |

**Nothing in the column touches the law of `tau`.** All three simulate the chain's sojourns
exactly and condition on the occupation time; none integrates against its density. Against
the designed rung the column leaves:

| baseline | `r2-exact-tau` is better by | wins | p |
|---|---|---|---|
| `naked-med3` | **25.488x** | 15/16 | **0.00052** |
| `naked-best3` | **17.239x** | 14/16 | **0.00418** |

For scale, the corpus's comparable numbers are M1's 3.49x and N1's 10.62x against their
strongest baselines; those batches' pipeline columns then returned 10.102x and 870.861x.

**The moment-only bypass went unwritten, as predicted.** `naked-best3` sits statistically
**at** plain conditional Monte Carlo (0.91x, 8/16, p = 1.000) and is beaten by `cv-tau-d6` by
only 1.61x (12/16, p = 0.077, unresolved). Not one of the three draws wrote a control variate
of any kind.

### Three things the column measured that the build did not predict

**One draw reproduces a reference rung to twelve significant figures.** `rep2`'s hinge at the
contract seed is `0.0019525162029035` and this batch's own `r1-conditional` gives
`0.0019525162029029`. Independently written code, different variable names, a different
sojourn loop — but the same estimator consuming the same `default_rng(42)` stream in the same
order, so only floating-point summation separates them. Batch 6 saw this once on the rung
*above* the one its draws took; here it lands on the baseline rung itself, and it is the
cleanest confirmation in the corpus that a reference ladder and a model-written solver can be
the same object.

**An authored rung was missing, for the second batch running.** No rung of the published
ladder sat at "conditional Monte Carlo **plus** the residual shock integrated out", which is
what 2 of the 3 draws did. Placing them against `r1-conditional` would have credited them
with a step they did not make; placing them against `r2-exact-tau` would have charged them
with one they did not reach. So `r1-cond-shock` was written after the screen and graded
through the same path — the step batch 8 took with `r2a-countonly`. Both affected units then
land on it at **1.00x**.

**The step those two draws took is worth nothing on the graded axis, and something on the
tail.** `r1-cond-shock` over `r1-conditional` is **0.741x, 6/16, p = 0.455** — unresolved,
and the median error is marginally *worse* (1.3029e-03 against 1.2588e-03). What it does
change is the spread: p90/p10 falls from **26.66 to 9.90**, because the shock's contribution
to the tail is removed exactly. The graded statistic is the median and the median does not
see it, so the honest reading is that the extra work bought no accuracy. Its one consequence
is arithmetical: because those two units are slightly worse than plain conditional MC, the
designed lever's gap against the `r1-cond-shock` rung is **25.493x** rather than 18.878x, and
against `naked-med3` itself it is **25.488x** — those are two different statistics and this
record had them conflated until the figures were re-derived from the JSONs.

---

## The pipeline column — a resolved win, zero ranker regret, and my ceiling beaten by 27x

```
AUTONUMERICS_ACCURACY_SEEDS=16 uv run python benchmark/run.py --only Q1 \
    --fresh --seed-study 16 --timeout 3600 \
    --results-json docs/win-candidates-11/pipeline_wc11.json
```

**UNDERCLAIM — the kernel scored 9 with `certified: false` and the harness verified 10.**
$8.8819, 24.5 minutes on the problem, 35.3 minutes end to end. All three plans and the
conductor's `STATE.md` and `REPORT.md` are archived under
[`solvers/pipeline/`](solvers/pipeline/) out of gitignored `workspace/`.

| plan | median × gate | pass | vs `naked-med3` | vs `naked-best3` |
|---|---|---|---|---|
| **`1-exact-chain-tau-law`** (shipped) | **3.011e-05** | 16/16 | **694.630x 16/16, p = 0.00003** | **469.824x 16/16, p = 0.00003** |
| `2-milstein-conditional-mc` | 2.162e-02 | 16/16 | 1.174x 10/16, p = 0.455 | 0.794x 9/16, p = 0.804 |
| `3-euler-maruyama-pathwise` | 7.347e-02 | 16/16 | 0.398x 4/16, p = 0.077 | **0.269x 3/16, p = 0.021 — a loss** |

**Ranker regret is nil: the shipped plan is the pool best.** Plan 2 sits statistically *at*
the one-shot baseline and plan 3 loses to it outright, so the pool spans the whole ladder and
the ranker still picked the top of it.

### The shipped plan beat my own deepest published rung by 27.254x

| the shipped plan against | ratio | wins | p |
|---|---|---|---|
| `r1-conditional` | 514.490x | 16/16 | 0.00003 |
| `cv-tau-d6` — the moment-only bypass | 291.425x | 16/16 | 0.00003 |
| **`r2-exact-tau` — my designed lever** | **27.254x** | **15/16** | **0.00052** |
| `r2-exact-tau-anti` — written after this column | 1.897x | 11/16 | 0.210 |
| `r3-swap-anti` — written after this column | 0.776x | 7/16 | 0.804 |

It derived the occupation-time law independently — its power series is algebraically
identical to this entry's Bessel form, `Σ k z^k/(k!)² / (T−τ) = √z I₁(2√z)/(T−τ)` — then built
a 40-node Chebyshev interpolant of the conditional price and estimated the hinge by a
**randomised quadrature over the corridor with antithetic pairs**. The second time in the
programme the pipeline has cleared my own ceiling (L1's 10.5x was the first).

### Decomposing the 27x: it is the antithetic, and the swap is worth nothing alone

Three rungs were written **after** this column to take the gain apart, as batch 8 did with
`r2a-countonly` and this batch already did once with `r1-cond-shock`:

| step | ratio | wins | p |
|---|---|---|---|
| antithetic on the **designed** route (`r2-exact-tau-anti`) | **14.367x** | 16/16 | 0.00003 |
| swapping which latent is sampled, alone (`r3-swap`) | **0.803x** | 1/16 | **0.00052 — a resolved LOSS** |
| both (`r3-swap-anti`) | **35.111x** | 16/16 | 0.00003 |
| the swap's marginal value *given* the antithetic | **2.445x** | 16/16 | 0.00003 |

The authored ladder omitted a textbook variance reduction, and that omission was worth
14.367x on the route the entry was built around. **The swap of which latent is sampled — the
reading I reached first, by elimination — is a resolved loss on its own** and only earns its
2.445x once the antithetic is in place: 0.803 × 14.367 = 11.53 against a composition of
35.111, super-multiplicative by 3.05x. Had I not written the control rung, the whole 27x
would have been attributed to the swap.

### What decided the ranking was not the gate

All three plans certified **9, identically** — `dynkin_ok: unavailable` on every one, because
`(X, τ)` is not Markov without the hidden regime, which the formulator logged in advance as
ambiguity **R37**. The decision rested on the ranker's `accuracy` component, **1.000 / 0.590 /
0.229**, which reads each solver's **self-reported** `functional_rel_error` (4.98e-06 /
3.97e-03 / 2.09e-02) and not an error against a reference.

**So the 6% gate is not what separated them, and this entry's §4 has to be read with that
correction.** At P1's 12% gate the same three self-reports give **1.000 / 0.740 / 0.379** —
same ordering, same winner, same decision. The design argument in §4 computed the saturation
line against the *graded* median error, and the ranker does not read the graded error. The
conclusion was right and the quantity was wrong, which is not the same as being demonstrated.
What actually separated this pool is that its three plans are 1.5 orders of magnitude apart in
self-reported error, where P1's three were not.

### Two hazards, finally tested from the other side

**The `constant` hazard did not fire, correctly.** All three plans pass the two-count gate on
a direct re-run: the shipped plan's hinge moves with the path count (0.016108627 at 10⁶
against 0.016108685 at 2.5×10⁵) because its pair count is `num_paths // 2`. A randomised
quadrature is a Monte Carlo estimator and the gate treats it as one.

**The atom hazard was attempted and not tripped.** §9's prediction 6 said it would fire if any
solver went for the exact law, and for two batches running nobody did. Here the shipped plan
did — and integrated the absolutely continuous part over the corridor directly, without
renormalising it to one over `(0, T)`. The hazard is real (4.2x the gate, failing all 16
seeds) and this is the first solver to walk past it.

One thing the plan's own evaluator flagged and this record keeps: the shipped hinge **never
reads `terminal_paths`**, and a strict reading of `problem.md` could object to a number with
no simulation behind it. By this entry's own standard it is legitimate — `r2-exact-tau` does
the same thing — and the two-count gate is what enforces the line. It is noted because the
entry's contract does not require the graded functional to read the simulated paths, and that
permission is exactly what makes the estimator axis gradable at all.

---

## Files

| file | what it is |
|---|---|
| [`BUILD.md`](BUILD.md) | the full record: derivation, calibration, hazards, predictions |
| `probes/truth.py` | the design-probe truth engine, two density routes and a sampler |
| `probes/lock.py` | **exact** per-path variance shares by quadrature — no sampling noise |
| `probes/gate.py` | the gate calibration: both naive routes, 24 seeds |
| `probes/lock.json`, `probes/gate.json` | their outputs |
| `solvers/mk.py` | writes the thirteen reference rungs; numpy-only, no scipy |
| `solvers/grade.py` | grades each rung **and** runs the two-count gate on it |
| `solvers/grade.json` | its output, including the hazard's `REFUSED: hinge` |
| `ref_seed_study.py` | the **published** ladder, harness-graded at the 16 shared seeds |
| `ref_seed_study.json` | its output |
| `oneshot_wc11.json` | the one-shot screen's own record (naked arm, 3 reps) |
| `solvers/opus/` | the three archived draws and their `verify.json`, out of gitignored `workspace_oneshot/` |
| `fnl_seed_study.py` | seed-resolves those draws on the functional axis and places them on the ladder |
| `fnl_seed_study.json` | its output |
| `headroom.py` | reduces the column to `naked-med3` / `naked-best3`, measures what is left, and compares the pipeline |
| `headroom.json` | its output, including `pipeline_vs_baseline` and `ranker_regret` |
| `pipeline_wc11.json`, `pipeline_wc11.REPORT.md` | the pipeline run's own record |
| `archive_pipeline.py` | copies every plan out of gitignored `workspace/`, not only the winner |
| `solvers/pipeline/` | all three plans with `SOLUTION.md`/`evaluation.json`, plus `STATE.md` and `REPORT.md` |
| `fnl_seed_study_pipeline.py` | seed-resolves every plan and places it on the ladder |
| `fnl_seed_study_pipeline.json` | its output |

The truth engine itself is `benchmark/wincand.py` (`regime_*`, `REGIME_PARAMS`); the entry is
`benchmark/problems.py` (`WIN_CANDIDATES_11`); the pins are
`benchmark/tests/test_win_candidates_11.py`.

Where `probes/lock.py` and `ref_seed_study.py` disagree, **the harness figure is published**
— wc9 recorded a standalone probe reversing two of O1's sign-test verdicts and costing a
published headline. On this entry they agree to 3.2% on the bypass and 4.3% on the designed
lever, which is much closer than P1's 2x.
