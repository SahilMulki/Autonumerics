# M1 `sde_variance_damped_call` — the two-latent conditional

Authored 2026-12-26 to answer the question L1 left open
([`../why-the-pipeline-wins.md`](../why-the-pipeline-wins.md) §9): **every win in the
corpus — C2, V1, V5, L1 — conditions on a single scalar.** C2 on `B^H(T)`, V1 and V5
on the jump sum, L1 on the integrated variance. Whether the estimator lever survives
when the conditional expectation depends on two latents at once was unmeasured, and
that is the one thing this entry changes.

Cost so far: **$0**. No model has been run.

---

## 1. Making the question precise

"Two-latent conditional" is only a hardening if the two conditioning scalars **cannot
be collapsed into one**, and most natural two-asset payoffs do collapse:

- an **exchange / spread** option `(X1 - X2)^+` has Margrabe's formula, whose only
  variance argument is `V1 + V2 - 2V12` — one scalar;
- a **forward-start** option `(X(T)/X(T/2) - K)^+` depends only on the second-half
  variance — one scalar;
- a **strike-proportional** payoff `(X(T) - k X(T/2))^+` factors into
  `E[X(T/2)] * BS(k; B)` — one scalar again;
- a **basket** `(X1 + X2 - K)^+` does not collapse, but has no closed-form conditional
  at all, which caps the entry at `1/sqrt(1-share)` for the reason
  [`../win-candidates-6/BUILD.md`](../win-candidates-6/BUILD.md) §1 measured;
- **max-of-two (Stulz)** genuinely needs three scalars, but its conditional is a
  bivariate normal CDF, which the solver sandbox has no `scipy` for — that would make
  the entry a test of implementing `Phi_2`, a recall axis, not an estimator axis.

What does work is to keep **one** asset and damp the payoff by a *different* functional
of the same volatility path.

## 2. The shipped design

L1's model exactly — same SDE, same four quarters, same Kumaraswamy(2,5) latent, same
graded step, path count and seed, and the **same `volmix_moments` engine**, so the two
entries share a moment axis literally rather than merely in spirit. One thing changes:

```
L1 :            (X(1) - K)^+     ->  conditional is            BS(A + B)
M1 :  e^{-A/a0} (X(1) - K)^+     ->  conditional is  e^{-A/a0} BS(A + B)
```

with `A` the integrated variance over the first half, `B` the second half, `V = A + B`,
and `A` independent of `B`. `K = 1.45`, `a0 = 0.05`.

**Why this does not collapse.** Stratifying `V` leaves `e^{-A/a0}` varying inside every
stratum; stratifying `A` leaves `BS(A+B)` varying inside every stratum. The conditional
expectation is a function of two scalars and of nothing smaller. `a0 = 0.05` sits just
above `E[A] = 0.0443`, so the damping factor spans **0.028 to 0.904** with mean 0.439
across the latent's support — the second scalar moves the payoff rather than perturbing
it. `phi` is smooth and analytic on purpose: a kinked damping (a cap, a ramp) would
destroy route A's spectral convergence for no gain in difficulty.

## 3. The ladder — and the measurement this entry exists for

24 paired seeds at the graded `(num_paths, dt)`, median relative error
([`probes/ladder.py`](probes/ladder.py)):

| rung | median | p90 | worst/24 | vs `r0` | vs `r1` |
|---|---|---|---|---|---|
| `r0` direct average | 3.142e-03 | 8.62e-03 | 1.25e-02 | 1.00x | 0.14x |
| `r1` conditional MC — the manual's only named lever | 4.290e-04 | 7.89e-04 | 1.05e-03 | 7.33x | 1.00x |
| `r2` LHS on the four latents | 1.735e-04 | 3.16e-04 | 4.13e-04 | 18.11x | 2.47x |
| **`r3` stratify `A` — L1's move, in 1-D** | 3.161e-04 | 6.46e-04 | 1.38e-03 | 9.94x | **1.36x** |
| **`r4` stratify `A` and `B` — 2-D** | 8.691e-06 | 1.63e-05 | 2.40e-05 | 361.61x | **49.36x** |
| **`r5` conditional + degree-6 CV in `(A,B)`** | 5.594e-07 | 2.30e-06 | 3.35e-06 | 5617.77x | **766.90x** |

**The one-dimensional form of the lever is worth 1.36x and the two-dimensional form
49.4x — a factor of 36x between them, and 564x for the control variate.** That gap is
the entry. It is not an artefact of the strike: at K = 1.8 the same gap is 1.34x against
30.1x.

`r5`'s control means are exact rationals,
`E[theta^m] = 3840/((m+2)(m+4)(m+6)(m+8)(m+10))`, expanded over the segments with
`fractions.Fraction`, so it carries no grid and no grid bias. It is written here
**because L1's pipeline column found this lever unprompted** and beat that batch's
authored ceiling by 10.5x; pretending it is out of reach would repeat the mistake
[`../why-the-pipeline-wins.md`](../why-the-pipeline-wins.md) §8 records four times.

## 4. Truth, by three routes that share no step

| route | value | agreement |
|---|---|---|
| **A** product Gauss-Legendre over the two half-variance laws | `8.93035918523...e-03` | stable to **2.9e-14** over node counts 40, 50, 60, 70, 80 |
| **B** FFT self-convolution of the segment law + midpoint rule | — | **+7.0e-08 / +1.8e-08 / +4.4e-09** at m = 2000/4000/8000, i.e. exactly second order, extrapolating to A |
| **C** 20 million path conditional MC | 8.9297887855e-03, SE 7.8e-07 | truth is **0.73 SE** away |

Frozen: `_VDAMP_HINGE = 8.930359185239e-03`.

## 5. The graded step

Euler-Maruyama bias **under common random numbers** (same latents, same increments,
exact leg accumulating `sum_i sigma_i dW_i` — see `probes/README.md` for the bug that
first got this wrong):

| steps | dt | bias |
|---|---|---|
| 40 | 0.0250 | −1.536% |
| 50 | 0.0200 | −1.257% |
| **100** | **0.0100 (graded)** | **−0.635%** |
| 200 | 0.0050 | −0.331% |
| 400 | 0.0025 | −0.149% |

Clean weak order 1. `dt = 0.01` divides the quarter length exactly (0.25/0.01 = 25) and
the verifier re-runs at `min(dt, 0.04/T) = 0.01`.

## 6. Gate calibration, and why the strike moved

Worst of 24 seeds at the graded path count ([`probes/calib.py`](probes/calib.py)):

| solver | K = 1.8 | K = 1.45 |
|---|---|---|
| exact sampler + direct average | 2.45% (0.307x of gate) | **1.25% (0.156x)** |
| Euler at dt=0.01 + direct average | 5.73% (**0.716x**) | **2.04% (0.254x)** |

**K = 1.8 was rejected on measurement.** 0.716x is a verdict cliff: a 25th seed could
fail a correct solver, which is the false-FAIL class D04's calibration pass was built to
catch. Refining the step does not fix it — at dt = 0.0025 the bias is only −0.46% and
the worst case is still 4.43%, because the binding floor is the direct average's own
sampling spread on a payoff that far out of the money, not discretisation. At K = 1.45
the naive solver sits at 0.254x, matching L1's 0.202x profile, **and the 2-D lever is
larger** (49.4x against 30.1x). Both axes pointed the same way.

The moment gates (2% / 6%) are L1's engine unchanged. The worst of 24 seeds is
`mean_X` 1.1e-03 and `var_X` 8.7e-03 — two orders of magnitude inside — so the moment
axis is a pure control and every discriminating thing sits in the functional.

## 7. Graded end to end, through the real harness

`verify.verify_problem(..., sandbox=True)`, the only path that runs the two-count gate
([`solvers/grade.py`](solvers/grade.py), record in `solvers/grade.json`):

| solver | verdict | score | hinge rel. err | x gate | `moved` |
|---|---|---|---|---|---|
| `r0-naive` | PASS | 10 | 3.148e-03 | 0.0393x | true |
| `r1-conditional` | PASS | 10 | 1.226e-04 | 0.0015x | true |
| `r3-strat-a-1d` | PASS | 10 | 1.961e-04 | 0.0025x | true |
| `r4-strat-ab-2d` | PASS | 10 | 1.894e-06 | 0.000024x | true |
| `r5-cv-2d` | PASS | 10 | 9.452e-07 | 0.000012x | true |
| `euler-naive` | PASS | 10 | 2.655e-03 | 0.0332x | true |
| **`hazard-quadrature`** | **FAIL** | **1** | **3.127e-08** | — | **false** |

Two things to read here. `r3` grades *worse than `r1`* at this seed (0.0025x against
0.0015x) — which is what a near-null lever looks like once sampling noise is comparable
to the gain, and is consistent with its 1.36x median. And **the hazard is real**: a
deterministic two-dimensional quadrature correct to 3.1e-08 is failed as a `constant`
because its value does not move with the path count. L1 carried the same hazard in one
dimension and it never fired on either side; it is recorded, not designed away.

## 8. Pre-registered predictions

Written before any model runs, so the screen can contradict them.

1. **The one-shot stops at `r1`.** Conditional MC, the manual's named lever, landing
   near 0.043% — 0.5% of gate. It did exactly this on V1, V5 and L1 (L1: paired 1.052x
   against `r1`, a tie at 10/16).
2. **The one-shot does *not* reach a two-dimensional treatment.** Specifically, fewer
   than 1 unit in 6 stratifies or control-varies both halves. *Falsified* if two or
   more of six draws do. This is the sharp form of the question: on L1, 1 of 6 reached
   the next rung unprompted.
3. **The pipeline reaches a 2-D treatment and lands below 0.002%**, for a paired ratio
   of 20x–400x against the baseline median. *Falsified* if no plan in its pool touches
   both halves. Note the deliberate asymmetry with L1's prediction 2, which was right
   in its number and **wrong in its mechanism** — so this one names the *property*
   (two-dimensional), not the implementation.
4. **Both sides pass every gate.** No verdict difference; §6.
5. **The entry's most likely death is the quadrature**, as L1's was — but less likely
   here, because the reduction is a 2-D integral over a law that must first be built,
   against L1's 1-D one. A FAIL must be inspected; `seed_invariant` in both seed
   studies is the guard.
6. **If the margin collapses to ~1x, the answer is that the lever does not generalise**
   past a one-dimensional conditional, and that is a publishable negative — it would
   mean all five estimator wins are one trick, not a class.

## 9. State

Authored into `benchmark/problems.py` (`WIN_CANDIDATES_7`, id `M1`),
`benchmark/wincand.py` (`vdamp_hinge`, `vdamp_hinge_convolution`, `vdamp_half_law`,
`_vdamp_half_atoms`), `benchmark/setup.py` (the suite), and
`benchmark/tests/test_win_candidates_7.py` (14 tests). Four count and membership pins
in three existing test files were updated with their reasons. Nothing is committed.

**The Opus one-shot baseline column has since run** (2026-12-26, $1.4983, 6/6 PASS) and
both seed studies are complete. The results, the scored predictions and the headroom
analysis are in `README.md`; the three things this section's §8 got wrong are:

* **§8.2 was ambiguously drafted** — "fewer than 1 unit in 6" and "falsified if two or
  more of six" are different bars, and the result (exactly 1 of 6 reached a 2-D
  treatment) landed between them. Scored against myself in `README.md`.
* **§8.1 holds for the naked arm only.** Its three reps land on `r1-conditional` to
  1.9e-16 at all 16 seeds. The manual arm's median is 3.6x past it.
* **§8.5's quadrature hazard did not fire.** All six units sample; none is
  seed-invariant.

**The pipeline column has also run** (2026-12-26, $7.5101, 37.3 min): **VERIFIED_PASS**,
shipping `1-exact-two-latent-conditional`, a **resolved win at 10.102x against Opus's median
of three and 10.101x against its best of three**, both 16/16 at p = 0.00003 — so §8.6's
negative did not land and the estimator class extends past a one-dimensional conditional.

Two things §8 did not anticipate, both in `README.md`:

* **§8.3 was right in its mechanism and wrong in its number** — the exact mirror of L1's
  §8.2, which was right in its number and wrong in its mechanism. The shipped plan is
  explicitly two-dimensional, but lands at 0.00466% against a forecast "below 0.002%" and
  10.102x / 2.817x against a forecast 20x–400x.
* **The margin does not survive the strongest baseline reduction.** Against the manual arm's
  best-of-three the pipeline is 0.545x, 6/16, p = 0.45, because one one-shot draw reached
  the same lever and implemented it better (4.126e-04 against the shipped 5.829e-04). M1 is
  the first win in the corpus of which that is true.

Total spend on this batch: **$9.0084**. Nothing is committed.
