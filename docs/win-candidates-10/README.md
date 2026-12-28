# win-candidates-10 — the multi-layer entry (P1)

One entry, `P1 sde_shock_cascade_call`, built 2026-12-27 to answer the last construction
family in `docs/why-the-pipeline-wins.md` §7 that had **never been proposed in any earlier
batch**: §7.4, *"an entry needing four or five independent reductions — each worth little
alone, multiplicative together"*, which had carried the line **"speculative; nothing
measured"** since the file was written.

Status: **both columns complete.** Baseline $2.0535 (6/6 PASS); pipeline $9.1947
(`VERIFIED_PASS`, score 10). Batch total **$11.2482**. The full build record, with every
discarded design and all eight predictions scored, is in [`BUILD.md`](BUILD.md).

> **The pipeline column's result is a ranking defect, not an estimator one, and the cause
> is my own gate.** Three plans, all three `VERIFIED_PASS` at 10. Two of them beat the
> strongest baseline — by **66.408x** and **4.844x**, each 16/16 at p = 0.00003. The ranker
> shipped the third, which **loses** to that baseline by 41.5x (0.024x, 0/16, p = 0.00003).
> Paired ranker regret: **2753.151x**, 16/16 — an order of magnitude past the previous
> record (G03's 185x). The mechanism is exact and measured: the accuracy component is
> `min(1, log10(gate/err)/2)`, so it **saturates at `gate/100`**; P1's gate of 0.12 puts
> that at 1.200e-03, the worst plan's hinge error was 1.189e-03 — **inside it by 1.0089x** —
> and all three scored an identical 1.000, hiding a 3,215x spread. At 0.10, or at the 0.08
> every sibling entry used, the component separates them and the best plan ships.
> See [`BUILD.md`](BUILD.md) §12.

**Headline: not one of the four layers is resolved on its own, and all four together are
65.773x at 16/16, p = 0.00003.** That is the purest statement of composition depth in the
corpus — the lattice alone 1.225x (9/16, p = 0.804), the Poisson alone 1.349x (10/16,
p = 0.455), the uniform shock alone **0.901x** (8/16, p = 1.000, literally nothing), the
normal alone 1.384x (11/16, p = 0.210).

**And the Opus column cost the entry two published claims.** `c0-manual/rep3` removed three
of the four layers and regressed out an **exponential control variate with exactly-known
moments**, beating my deepest published rung `r8-four` by **11.1x (15/16, p = 0.00052)**.
Three rungs written afterwards to measure what it did (§4.3 of `BUILD.md`) then showed that
**the layer swap it chose is free** (1.063x, p = 0.804) and that **the same control variate
is worth 2.529x alone and 106.650x after three removals** — so §5's *"the threshold means
the bypass cannot go further"* is **withdrawn**, and the deepest rung on the ladder is now
`r11-four-cv` at **642.209x past `r8-four`**. The §6 cap that said 15x was also wrong; it
is **~87x flat, ~1065x for this entry**, and the corrected derivation predicts the measured
65.773x to **2.3%**.

**§7.4's own premise is wrong, and in the entry's favour.** The layers are not
multiplicative: the product of their individual gains is **2.06** against a composition of
**65.8**, i.e. **32x more than multiplicative**. The gain is not shared along the ladder, it
is concentrated in *arriving at the residual floor* — the layers are **all-or-nothing**,
which is why the final step alone is worth 13.614x. That is a stronger claim than §7.4
asked for, and §9 below records why it is also the claim most at risk of going untested.

**The probe overstated every single-layer gain by about 2x and resolved three verdicts the
harness withdraws** (Poisson 2.55x → 1.349x, uniforms 2.52x → 0.901x, normal 1.66x →
1.384x), while *understating* the control-variate bypass (1.81x → 2.529x) and the
composition (57.70x → 65.773x). wc9's *"publish only harness-graded ladders"* lesson firing
a second time — applied this time **before** anything was published rather than after: the
registry text was written from the probe and corrected to the harness figures in the same
session.

## The entry

| | |
|---|---|
| id / slug | `P1` / `sde_shock_cascade_call` |
| suite | `win-candidates-10` |
| contract | `num_paths=1000000`, `dt=0.01`, `T=1.0`, `seed=42` |
| functional | `hinge = E[ 1{C(1) >= 1.20} (X(1)-K)^+ ]`, `K=1.15` |
| frozen truth | `6.9483668177723630e-01` |
| gate | `functional_tol = 0.12` |
| moments | closed form (`cascade_moments`) on `log X` and `C` — a pure control |

Five **independent mean-one multiplicative shocks** hit `X` at `t = 0.2, 0.4, 0.6, 0.8,
1.0`, and their accumulated log-sum `C` is also the trigger:

| shock | law | amplitude | rel. variance | exact technique |
|---|---|---|---|---|
| `lat` | 24-atom integer lattice, `w_j = 3 + (j^3 mod 29)` | 0.25 | 2.0048 | finite weighted sum |
| `poi` | Poisson count, λ = 2.6 | 0.50 | 1.9867 | series truncated against the payoff |
| `ih` | `U_1+U_2+U_3` | 2.40 | 1.9825 | exact piecewise-cubic density |
| `nrm` | standard normal | 1.05 | 2.0117 | exact normal integral with a cut |
| `res` | `U_4` | 0.49 | **0.0199** | the residual the deepest legal estimator samples |

Five different laws, so **each reduction is a different technique**, and any subset may be
taken in any order. Conditional on all five the terminal law is lognormal and the trigger
is known, so the conditional expectation is Black–Scholes exactly — that is R1, the one
lever `references/sde_manual.md` names.

**`log X` is the first state component on purpose.** `X` itself has kurtosis of order
1e15 here, so its sample variance would not converge at a million paths and the moment gate
would **fail correct solutions**. `log X` and `C` both have kurtosis 2.6 and a
sample-variance relative standard error of 1.3e-03, so the moment gates stay the closed-form
control they are everywhere else in this programme.

## Reference value

**`6.9483668177723630e-01`**, verified six independent ways ([`probes/truth.py`](probes/truth.py),
`BUILD.md` §3):

| check | result |
|---|---|
| route A over node counts 20 / 28 / 36 / 48 | **7e-15** relative |
| Poisson truncation `n_poi` = 30 / 36 / 44 / 56 | **identical to 1e-16** |
| route B (grid) successive-difference ratios | **4.06, 3.88, 4.26** (second order) |
| route B Richardson vs route A | **+6.3e-09** |
| 8,000,000-path exact-in-law Monte Carlo | **z = +0.070** |
| exact uniform density vs an independent FFT convolution | 1e-11 in the bulk |
| closed-form moments vs the same sample | 4e-04 on both components |

Route B needed **two** fixes before it would extrapolate, both recorded in `BUILD.md` §3
because an author will hit them again: snapping the atoms to the grid leaves an erratic
O(dx) term (fixed by requiring `dx | 0.25`, and `cascade_hinge_grid` now raises on a
spacing the atoms miss), and taking whole bins at the threshold leaves a second O(dx) term
whose **sign flips** as `dx` halves — ratios near −2, the signature of a threshold landing
at a different place inside its bin.

## The reference ladder, 16 shared seeds, harness-graded

[`ref_seed_study.py`](ref_seed_study.py) grades twelve rungs through `runner.run_solver`
and `verify._functional_errs` at `verify.seed_study_seeds()` — the same code path, metric
and seeds the columns will be resolved on, so the ladder and the columns are one
measurement. Where it disagrees with the standalone probe
([`probes/lock.py`](probes/lock.py)), **this is the authoritative one**.

| rung | median rel. err | × gate | p10 | p90 |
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
| `r9-three-nrm` † | 1.4254e-03 | 0.01188 | 6.8454e-04 | 2.3776e-03 |
| `r10-three-nrm-cv` † | 1.4152e-05 | 0.000118 | 2.3047e-06 | 1.9417e-05 |
| **`r11-four-cv`** † | **1.0839e-07** | **0.0000009** | 1.0784e-07 | 1.0902e-07 |

† written **after** the Opus screen, to match what `c0-manual/rep3` actually composed.

| reduction | gain | wins | p | verdict |
|---|---|---|---|---|
| condition on the five shocks (`r1` over `r0`) | 1.386x | 10/16 | 0.455 | unresolved |
| the lattice **alone** | 1.225x | 9/16 | 0.804 | unresolved |
| the Poisson **alone** | 1.349x | 10/16 | 0.455 | unresolved |
| the uniform shock **alone** | **0.901x** | 8/16 | 1.000 | nothing |
| the normal **alone** | 1.384x | 11/16 | 0.210 | unresolved |
| the polynomial control variate alone | 2.529x | 13/16 | **0.021** | resolved |
| two layers | 2.157x | 11/16 | 0.210 | unresolved |
| three layers | 4.831x | 14/16 | **0.004** | resolved |
| **all four layers** | **65.773x** | **16/16** | **0.00003** | **resolved** |
| the final step, three → four | 13.614x | 15/16 | 0.0005 | resolved |
| **the composition over the bypass** | **26.010x** | **16/16** | **0.00003** | **resolved** |

`hazard-quadrature` is the deliberate negative control: integrating all five shocks is
deterministic in the path count, so the two-count `constant` gate fails it while it is
correct. **Unlike O1, this entry does not penalise that route on accuracy** — the normal
shock smooths the threshold's kink out of the uniform variable, so a solver who integrates
everything gets a *more* accurate answer (1.73e-06 against `r8-four`'s 9.40e-05). The
hazard is more exposed here than on O1 and `BUILD.md` §8 states that rather than hiding it.

## The threshold is load-bearing — and the defence is partial

§7.10 established the obstruction that kills this family: **a polynomial control variate
needs only `E[e^{mC}]`, which factors over independent shocks, so it never needs the law of
their sum.** On O1's two discarded smooth designs it earned 10,041x and 244,299x.

The defence is a threshold placed where the conditional value is large. Moving the trigger
from `C >= 0` to `C >= 1.20` raises the payoff's jump at the barrier from 0.05 hinges to
**3.27** and costs **7%** on the baseline's error and 8% on the hinge
([`probes/gate.py`](probes/gate.py)).

**It is partial, and the harness says so.** The control variate alone earns **2.529x** —
*more than any of the four designed layers earns alone*, and the only single move on the
ladder the sign test resolves. A bypass that earns 2.5x and stops is a different thing from
one that earns 10,041x; only the second kills an entry.

**"It cannot go further" is WITHDRAWN.** This section first read *"what the threshold buys
is that it cannot go further: the composition beats it by 26.010x."* The composition does
beat the **bypass** by 26.010x (16/16); what the threshold does not do is stop the
**mechanism**. Composed with three removals the same control variate is worth **106.650x**
and `r11-four-cv` beats `r8-four` by **642.209x**. The threshold blunts a control variate in
the bypass position and nowhere else — invisible on the ladder as published, because
`cv-poly` was its only control-variate rung. See the Opus column below.

## A quantitative cap on §7.4 — corrected

With each layer carrying O(1) relative variance, the naive estimator's relative error is
`sqrt(prod(1+v_k)/N) * CV_payoff` and the deepest **removal** estimator's is
`sqrt(w/N) * CV_payoff` for the residual's relative variance `w`, so

    removal gain = sqrt( prod(1+v_k) / w ).

**That half is right and is now checked against the harness**: with the measured
`v = (2.0048, 1.9867, 1.9825, 2.0117)` and `w = 0.0199` it predicts **64.23x** against the
measured **65.773x** — **2.3% apart**.

**The ceiling first published here was wrong, too tight by about 6x.** This section
originally read *"caps at `r^n` subject to `r^{n+1} <= (gate/3) sqrt(N)` — about 15x at a
12% gate and a million paths, however many layers are used."* Substituting `gate/3` for
`gate/CV_payoff` understates the bound by 3.8x (0.04 against the measured 0.150), and the
exponent bookkeeping lost another factor. A correct naive solver must pass, so
`sqrt(prod(1+v_k)) <= gate * sqrt(N) / CV_payoff` = **150.3** here, giving

| ladder | ceiling |
|---|---|
| **flat** (`n` equal layers, one full layer left sampled) | **~87x**, approached as depth grows |
| **P1's** (four equal layers, a 2% residual left sampled) | **~1065x** |

P1's 65.773x sits comfortably inside its own 1065x, so the entry was never near its removal
ceiling — the opposite of what this section claimed, and the reason `r8-four` was not the
end of the ladder.

**Depth is capped; control variates are not.** The cap bounds *removals*, each of which
leaves a residual variance share. A control variate with exactly-known moments has no share
to leave: `r11-four-cv` sits **642.209x past `r8-four`** and **70,772x past
`r1-conditional`** — 66x past even the 1065x removal ceiling — with a seed spread of
**1.02**. It escapes the formula because it is no longer a Monte Carlo estimator in any
useful sense.

Raising the per-layer variance does not help either: measured at relative variance 3 instead
of 2 (probe figures), the four-layer gain was **58.7x against 60.7x** while the naive arm's
p90/p10 seed spread went from **8.9 to 35.7**. Past v ≈ 2 the extra variance buys nothing
and costs the gate.

This is the §7.4 analogue of §7.2's stratification cap `1/sqrt(1-share)`.

## Gate calibration

12%, calibrated against the **worst legal naive solver** the way wc7 established, 24 seeds
each at 1,000,000 paths: the exact-in-law direct average worst 2.4353e-02, Euler–Maruyama at
the graded 100 steps worst **3.1099e-02**. Worst of the 48 runs 3.11e-02, so the gate keeps
**3.9x** on the worst and **16x** on the median. A million paths rather than O1's 400,000
because the payoff pays on only **5.2%** of paths.

> **And that choice decided the pipeline column.** A loose gate costs nothing on the grading
> axis, which is why 12% looked free — but the ranker's accuracy component saturates at
> `gate/100`, so 0.12 put the saturation point at 1.200e-03, every plan cleared it, and the
> selection fell to a 0.001 tiebreaker. The gate is kept at 12% because both columns were
> measured against it; it is **not** the value to copy. See `BUILD.md` §12.

## The Opus column

```
uv run python benchmark/oneshot.py --suite win-candidates-10 --condition c0 \
    --manuals both --reps 3 --model opus \
    --results-json docs/win-candidates-10/oneshot_wc10.json
```

**6/6 PASS, $2.0535, 8.6 minutes, one turn each**, every unit score 10 and independently
passed — the most expensive screen in the programme (prior batches $1.46–$1.50), because
the solvers themselves are longer. Solvers and their `verify.json` archived under
[`solvers/opus/`](solvers/opus/); `workspace_oneshot/` is gitignored and that hole has
already destroyed one baseline here.

Seed-resolved on the hinge by [`fnl_seed_study.py`](fnl_seed_study.py) at the 16 shared
seeds — **6 units studied, 0 skipped**, each reproducing its contract-seed number first.
The moment axis resolves nothing (closed-form moments, every unit at 0.0–0.1% mean error
and 0.1–0.2% variance error against 2% / 6% gates), so the hinge is the whole measurement.

| unit | reductions, by SOURCE | graded | median × gate | spread | nearest rung | $ |
|---|---|---|---|---|---|---|
| `naked` rep1 | R1 | 0.0469 | 0.0695 | 11.9 | `r1-conditional` | 0.2836 |
| `naked` rep2 | R1 | 0.0563 | 0.0415 | 3.7 | `r2-lattice` | 0.2080 |
| `naked` rep3 | R1 | 0.0633 | 0.0639 | 17.0 | `r1-conditional` | 0.1735 |
| `manual` rep1 | R1 + NRM + lattice **stratified** | 0.00185 | 0.0309 | 8.0 | `r5-normal` | 0.5284 |
| `manual` rep2 | R1 + LAT + POI (merged lattice) | 0.00998 | 0.0201 | 4.9 | `r6-two` | 0.3088 |
| **`manual` rep3** | **R1 + LAT + POI + NRM + exponential CV** | **0.000108** | **0.0000485** | 4.0 | **`r10-three-nrm-cv`** | 0.5514 |

All three naked draws stopped at R1, plain conditional Monte Carlo on `C`. Three things in
the manual arm are worth reading:

**The single-seed trap at its worst in this corpus.** `c0-manual/rep1` graded **0.00185**
at the contract seed; its median over 16 seeds is **0.0309** — **17x apart**, and the
median places it at `r5-normal`, exactly where its source says it belongs. Read off the
contract seed alone it would have looked like the deepest draw in the arm. The
stratification it applies to the lattice bought nothing, which §7.2's cap predicts.

**The merged-lattice shortcut fired, as `BUILD.md` §8 predicted in advance.**
`c0-manual/rep2` builds the joint law of `m = Z1 + 2*Z2` on the shared 0.25 grid and so
takes the second discrete layer at the price of the first.

**`c0-manual/rep3` went past the author's deepest published rung** — 11.1x past `r8-four`
(15/16, p = 0.00052) — by composing three removals with an exponential control variate
whose moments it supplied in closed form through the uniform mgf. It lands statistically
*at* the rung written for it afterwards (1.41x better than `r10-three-nrm-cv`, 4/16,
p = 0.077), so the reconstruction is faithful.

### The three post-screen rungs, and the ceiling that was not one

Following batch 8's precedent (`r2a-countonly`), three rungs were written **after** the
screen so the ladder contains what the solvers actually did. $0, compute only.

| rung | median rel. err | × gate | max/min over 16 seeds |
|---|---|---|---|
| `r9-three-nrm` | 1.4254e-03 | 0.01188 | 3.5 |
| `r10-three-nrm-cv` | 1.4152e-05 | 0.000118 | 63.8 |
| **`r11-four-cv`** | **1.0839e-07** | **0.0000009** | **1.02** |

| reduction | gain | wins | p |
|---|---|---|---|
| **the layer SWAP** (`r9-three-nrm` over `r7-three`) | **1.063x** | 9/16 | **0.804 — free** |
| **the exponential CV after three removals** | **106.650x** | 15/16 | 0.0005 |
| `r10-three-nrm-cv` over `r8-four` | 8.327x | 14/16 | 0.004 |
| **`r11-four-cv` over `r8-four`** | **642.209x** | **16/16** | **0.00003** |

**The swap is free, so `rep3`'s advantage was its control variate and not its choice of
layers** — a distinction the ladder as published could not have drawn.

**The same mechanism is worth 2.529x alone and 106.650x after three removals: a 42x
amplification.** That is O1's regularisation finding in much stronger form, and it inverts
§5 — the threshold holds the *bypass* to 2.5x, but holding the bypass is not holding the
mechanism. Composed, the control variate is the single largest lever in the entry, larger
than all four layers together.

**`r11-four-cv` is a quadrature floor, not a Monte Carlo error.** Its spread over the 16
seeds is **max/min = 1.02**, where every genuine Monte Carlo rung spans 3.5x to 412x. A
control variate with exactly-known moments has no variance share to leave behind, so it
drives the sampling error below the quadrature error in `g` and the estimator becomes
effectively deterministic. It passes the two-count `constant` gate only because that
negligible residual is nonzero — **so the gate is now the only thing separating a legal
estimator from `hazard-quadrature`, and the legal one is 16x the more accurate of the
two.** That is a warning about this entry, recorded rather than hidden.

### Headroom, measured before the pipeline runs

[`headroom.py`](headroom.py) → [`headroom.json`](headroom.json), reducing each arm per-seed
the way `docs/win-candidates-all/paired_all.py` does:

| baseline | median × gate | to `r8-four` | to `r10-three-nrm-cv` | to `r11-four-cv` |
|---|---|---|---|---|
| `naked-med3` | 4.765e-02 | 69.23x (16/16) | 576.49x (16/16) | 44459.25x (16/16) |
| `naked-best3` | 1.911e-02 | 26.59x (15/16) | 221.41x (16/16) | 17075.76x (16/16) |
| `manual-med3` | 1.884e-02 | 32.51x (16/16) | 270.75x (16/16) | 20880.75x (16/16) |
| **`manual-best3`** | **4.848e-05** | **0.09x (1/16)** | **0.71x (4/16, p = 0.077)** | **54.84x (16/16)** |

Unlike O1, where `manual-best3` left only 1.03x, **54.84x survives the strongest
baseline** — but only because `r11-four-cv` exists. Against the ladder as published,
`manual-best3` had already beaten the top rung by 11x. The naked convention understates
the one-shot here by more than on any previous row: the naked median is **983x** worse than
`manual-best3`.

### Predictions, scored

| # | prediction | outcome |
|---|---|---|
| 1 | no single layer taken by more than 2 of 6 draws | **HOLDS, narrowly** — LAT 2, POI 2, NRM 2, **IH 0 of 6** |
| 2 | no draw reaches all four layers | **FALSIFIED by its stated direction** — `rep3` lands 16x past `r8-four`'s median, though by SOURCE no draw removed the idiosyncratic uniform |
| 3 | the manual arm reaches depth 1 or 2 and stops | **FALSIFIED** — `manual-best3` lands ~100x past `r7-three` |
| 4 | the `constant` hazard does not fire | **HOLDS** — 0 of 6 seed-invariant, fifth batch running |
| 5 | a control variate appears in ≥1 of 6 draws | **HOLDS** |
| 6 | 6/6 PASS | **HOLDS** |
| 7 | nothing beats `hazard-quadrature` while sampling | **FALSIFIED** — by `r11-four-cv`, 16x, though no model draw came within 28x |
| 8 | the pipeline reaches all four layers, 10x–60x vs the naked arm | **unrun** |

**The known weakness fired for the third batch running, in a new way.** `BUILD.md` §9
warned that the all-or-nothing claim rests on my own rungs unless a model-written solver
lands *between* `r7-three` and `r8-four`. None did — `rep3` jumped past both — so the
ladder's interior is still untested by anything but reference rungs, exactly as N1's and
O1's prediction 7 were.

## The pipeline column

Run 2026-12-27, `--only P1 --fresh --seed-study 16 --timeout 3600`, mixed Opus+Sonnet,
42.6 min of conductor time, **$9.1947** ($6.1608 Opus + $3.0339 Sonnet).
**`VERIFIED_PASS`, score 10, certified** — the kernel claimed 10 and the harness verified
it. Three plans, **all three** `VERIFIED_PASS` at 10, seed-resolved at the same 16 seeds as
the baseline column.

| plan | by source | median ×gate | nearest rung | spread |
|---|---|---|---|---|
| `1-exact-lognormal-full-conditional-cv` | exact transition; W and Z₄ integrated out, Z₁/Z₂ lattice summed exactly, polynomial CV on the residual | **1.398e-06** | `r11-four-cv` | 37.7 |
| `2-milstein-lattice-z4-conditional-cv` | Milstein M=4; same removals, tensor Hermite×poly CV | 1.019e-05 | `r11-four-cv` | **1.03** |
| `3-euler-maruyama-pathwise-cv` ← **SHIPPED** | Euler–Maruyama, **no conditional formula, no layer removed**, linear CV on the drivers | **2.451e-03** | `r8-four` | 14.0 |

Paired against all four baseline reductions, at the 16 shared seeds:

| plan | naked-med3 | naked-best3 | manual-med3 | **manual-best3** |
|---|---|---|---|---|
| plan 1 | 53836.993x ✔ | 20677.527x ✔ | 25285.099x ✔ | **66.408x ✔** 16/16 |
| plan 2 | 3927.209x ✔ | 1508.349x ✔ | 1844.454x ✔ | **4.844x ✔** 16/16 |
| **plan 3 (shipped)** | 19.555x ✔ | 7.510x ✔ | 9.184x ✔ | **0.024x ✘** 0/16, p = 0.00003 |

Three of four reductions are resolved wins for the shipped plan and the fourth is the
corpus's **first resolved loss** against `manual-best3` — M1's 0.545x and O1's 0.750x were
ties (p ≥ 0.45). Quoting the 19.555x naked figure alone would be the convenient reading and
not the honest one.

### The conductor diagnosed its own ranker and declined to override it

`solvers/pipeline/REPORT.md` records it in the conductor's words: the indices are *"identical
to three decimals"* (0.892 each), separated only by a residual-slope component at 0.298 vs
0.297, and *"the accuracy component is saturated. It reads 1.000 for all three, so it cannot
separate a hinge error of 5.2e-7 (plan 1) or 3.7e-7 (plan 2) from 1.19e-3 (plan 3). That gap
is about 3,000×, on the quantity the problem is scored on."* It then shipped the ranker's
choice anyway — *"per protocol the conductor does not re-rank by hand. Treat this as a ranker
finding"* — rather than quietly fixing it. The harness's own `harness_error` is also
identical across the three plans (0.01297), because that is the **moment** axis and the
plans differ only on the hinge.

### Two things the plans found that the entry did not predict

**The bypass is stronger than §5 was corrected to say — and a model found it this time.**
The shipped plan removes **no layers at all** and still beats `r1-conditional` by 18.579x
(16/16), `cv-poly` by 7.347x (16/16) and **`r7-three`, three composed exact-mean removals,
by 3.846x** (14/16, p = 0.00418 — resolved). A *linear* control variate in the driver
coordinates beats three composed layers. That falsifies the entry's all-or-nothing framing
for the third time and, for the first time, with a model-written solver rather than a rung
I wrote after the screen.

**The authored ceiling held, barely.** Plan 1 sits statistically **at** `r11-four-cv`
(1.211x the rung's way, 7/16, **p = 0.804**) and beats `r10-three-nrm-cv` by 93.388x. So
§4.3's post-screen rung is a real ceiling, matched but not passed — unlike L1, where the
pipeline beat my top rung by 10.5x.

### P1 broke a `verifylib` pin, and the pin was wrong

`test_the_milstein_cap_stays_off_every_live_spec` asserted that `zero_diffusion_derivative`
and `levy_area` *partition* on `noise_structure`. P1 declares `zero_diffusion_derivative`
with **`multiplicative`** noise and **both labels are correct**: the SDE is GBM,
`dX = mu X dt + sigma X dW`, but it is graded in **log coordinates**, where
`d(log X) = (mu - sigma^2/2) dt + sigma dW` has constant diffusion. P1 is the first
log/Lamperti-graded entry in the corpus whose original variable is multiplicative. The pin is
widened (`levy_area` still held to `{multiplicative}`; `additive` still required present) and
the invariant the test is named for — the cap fires **iff** `levy_area` — passed on P1
unchanged. The second `verifylib` failure, `test_spec_field_coverage`, is **pre-existing**
(130+ orphan fields corpus-wide) and is not fixed here, but P1 **does** add ~25 fields to its
census where batch 9 added none. Isolated by hiding `workspace/sde_shock_cascade_call/` and
re-running: the milstein test then passes and the coverage test still fails.

### Hazards

The `constant` hazard **did not fire, for the fifth entry running** — no plan is
seed-invariant, across 24 one-shot draws and 12 plans. The formulator logged it as ambiguity
**R42**, reading the two-count rule as carrying no `evaluation_thresholds` key, which is what
L1, M1, N1 and O1's formulators also concluded. On this entry it was the most tempting it has
been: `hazard-quadrature` is 16x *more* accurate than the deepest removal rung. Plan 1 beats
it by **19.364x** (16/16) while sampling.

Plan 2's seed spread of **1.03** is the bias-floor signature, here from Milstein
discretisation rather than quadrature. It clears the two-count gate because the residual
stays sampled, and still beats `manual-best3` by 4.844x.

## Files

| path | what |
|---|---|
| [`BUILD.md`](BUILD.md) | the full build record, thirteen sections |
| [`probes/truth.py`](probes/truth.py) | routes A/B/MC and the density check |
| [`probes/gate.py`](probes/gate.py) | gate calibration and the threshold scan |
| [`probes/lock.py`](probes/lock.py) | the standalone design probe (§4.2) |
| [`solvers/mk.py`](solvers/mk.py) | writes the twelve reference rungs |
| [`solvers/grade.py`](solvers/grade.py), [`grade.json`](solvers/grade.json) | one graded run of each rung |
| [`ref_seed_study.py`](ref_seed_study.py), [`.json`](ref_seed_study.json) | **the published ladder**, fifteen rungs |
| [`oneshot_wc10.json`](oneshot_wc10.json) | the Opus screen record |
| [`solvers/opus/`](solvers/opus/) | the six archived Opus solvers and their `verify.json` |
| [`fnl_seed_study.py`](fnl_seed_study.py), [`.json`](fnl_seed_study.json) | the baseline column, seed-resolved |
| [`headroom.py`](headroom.py), [`.json`](headroom.json) | the four baseline reductions against every rung |
| [`pipeline_wc10.json`](pipeline_wc10.json) | the pipeline column's record, `run.cost.usd` = 9.1947 |
| [`pipeline_wc10.REPORT.md`](pipeline_wc10.REPORT.md) | the harness's report for that run |
| [`archive_pipeline.py`](archive_pipeline.py) | copies the plans, `STATE.md` and `REPORT.md` out of gitignored `workspace/` |
| [`solvers/pipeline/`](solvers/pipeline/) | all three plans + the conductor's `STATE.md` and **`REPORT.md`** (its own ranker diagnosis) |
| [`fnl_seed_study_pipeline.py`](fnl_seed_study_pipeline.py), [`.json`](fnl_seed_study_pipeline.json) | the three plans, seed-resolved |

Engine in `benchmark/wincand.py`, registry in `benchmark/problems.py` (120 problems), suite
in `benchmark/setup.py`, 18 pins in `benchmark/tests/test_win_candidates_10.py`.
