# Can a conditional expectation be made quadrature-resistant?

**Verdict: no, and the obstruction is the gate rather than the construction.** The Q2
proposal — an entry built so that "general-purpose quadrature cannot shortcut" the inner
conditional — was measured at $0 before authoring and is **refuted as specified**. No
entry was built. No model calls were made.

The mechanism is not imaginary: a discontinuity does degrade a product rule, and in the
form a solver can actually ship (§5) the shortcut *loses* to plain Monte Carlo below about
1,600 quadrature atoms. It is refuted because **1,600 atoms is a `40 x 40` tensor costing
nothing**, and because the error the shortcut does carry is a reproducible bias smaller than
the sampling noise it replaces, where a gate has to be wide enough to pass the noise.

Everything here is `probes/feasibility.py` → `probes/feasibility.json` (95 s, no network,
runs from any directory). Every figure below is re-derived from that JSON.

## 1. What was under test

M1 (`sde_variance_damped_call`, batch 7) won 10.102x against the naked arm and **died at
0.545x against the manual best-of-3** because one one-shot draw of six integrated the
second latent out by plain Gauss–Legendre. The proposal was to repair exactly that: keep
M1's two-latent shape but make the inner conditional
*"an integrand general-purpose quadrature cannot shortcut — a kink or an integrable
singularity in the second variable, where the exact route is a decomposition into pieces
each of which has a closed form, and a smooth quadrature rule converges at a rate that
costs it the gate."*

This is also the still-open half of §7.7's second bullet in
`docs/why-the-pipeline-wins.md`, which asks for "a latent whose conditional expectation has
no low-dimensional quadrature — a discrete latent with a large support, **or one whose
density is not smooth**". The discrete-support half was built as O1 and falsified. This
probe closes the non-smooth half.

The construction is M1's own engine so the answer is in-family rather than synthetic: GBM,
`sigma = 0.10 + 0.50 * theta_k` piecewise constant on quarters, `theta ~ Kumaraswamy(2,5)`
i.i.d., `A` the first-half integrated variance and `B` the second-half, payoff damped by
`exp(-A/a0)`, `K = 1.45`, `a0 = 0.05`. Three non-smoothnesses were tried:

| variant | non-smoothness | geometry in the latent domain |
|---|---|---|
| `FIXED` (control) | jump at a known constant in **one** latent, `1{theta_4 > 0.5}` | axis-aligned |
| `SUM` | corridor on the **sum**, `1{B ∈ [0.030, 0.075]}` | **diagonal** |
| `SINGULAR` | `abs(B - 0.05) ** -0.25` | diagonal, unbounded |

`SUM` is the one the proposal wants: a corridor on `B = b(theta_3) + b(theta_4)` is a pair
of diagonal discontinuities, and a product rule cannot split along a diagonal. `FIXED` is
the control that isolates geometry from non-smoothness. `SINGULAR`'s exponent is `-1/4`,
not `-1/2`: at `-1/2` a naive Monte Carlo estimator has infinite variance and the entry is
ungradable, which is itself a bound on how hard this axis can be pushed.

## 2. The author's exact route works — and has the same problem

For fixed `theta_3` the corridor in `theta_4` is an interval whose endpoints invert the
monotone map `b(.)`, so the inner rule sees a smooth integrand on a smooth domain. With the
**outer** domain also split, at the two `theta_3` values where the inner interval changes
which edge binds (`0.463325`, `0.877033`), both directions are spectral:

| n | value | rel. change |
|---|---|---|
| 20 | 6.6185280916610930e-03 | — |
| 30 | 6.6185280916560129e-03 | 7.68e-13 |
| 40 | 6.6185280916560268e-03 | 2.00e-15 |
| 60 | 6.6185280916559357e-03 | **1.38e-14** |

An independent reference sharing no step with any quadrature rule — the segment CDF
transformed from the Kumaraswamy CDF on a uniform grid, summed by FFT convolution — agrees
to **2.17e-07** at `ng = 2^18`.

**The first finding is about the author, not the solver.** Before those outer splits the
exact route stalled near 1e-5, because the clipping of the inner interval puts a kink in the
outer variable. *A construction built to resist quadrature resists the author's reference
too.* That is the same shape as the smooth-payoff probe's result, where a smooth payoff gave
an unbuildable entry rather than a bypassable one.

## 3. The shortcut is not blocked

`corridor_generic` is the move M1 died to, applied verbatim:

| nodes | rel. err |
|---|---|
| 400 | **1.81e-02** |
| 1,600 | 5.69e-03 |
| 6,400 | 9.98e-04 |
| 25,600 | 3.15e-04 |
| 102,400 | 2.31e-04 |
| 409,600 | **2.27e-05** (4 s) |

Four hundred nodes — instant — put the shortcut at 1.8e-2. The diagonal geometry *does*
cost something: against the axis-aligned control at matched n=40 the gap is 5.69e-03 vs
**6.39e-04**, so the diagonal is worth **8.9x**. Real, and far too small to matter.

`SINGULAR` is **worse for the author than for the solver**: the generic rule reaches
1.51e-03 at 400 nodes, while the exact route — splitting at the singular point and
absorbing the blow-up with the analytic substitution `b = c ± u^(4/3)` — stalls at
**1.68e-05**, because the singular point crosses the support edge and leaves unsplit outer
kinks. The spec's two named options are the two that hurt the reference most.

## 4. Why it cannot be fixed: the gate is floored by Monte Carlo

A gate must pass a legitimate sampling solver, so it must clear not the median Monte Carlo
draw but the **worst** one. At the graded path count of 400,000, over the 16 shared seeds:

| k | MC median | MC worst of 16 | generic shortcut | nodes | shortcut vs **minimum viable gate** |
|---|---|---|---|---|---|
| 2 | 3.393e-03 | 1.464e-02 | 5.689e-03 | 1,600 | **2.6x inside** |
| 3 | 4.961e-03 | 2.365e-02 | 1.792e-03 | 27,000 | **13.2x inside** |
| 4 | 1.375e-02 | 2.284e-02 | 2.543e-03 | 2,560,000 | **9.0x inside** |

**No gate fails the shortcut and passes a legitimate sampling solver**, once the shortcut is
given the few hundred nodes §5 prices it at. It is not merely adequate, it is *more accurate
than the measurement the entry is graded against* — at k=3, 2.77x better than the median draw
and 13.2x better than the worst. (The route in this table is pure quadrature, which the
two-count gate would itself refuse as a `constant`; §5 repeats the measurement on the
shippable hybrid and reaches the same place.)

The mechanism, stated once: **non-smoothness costs a quadrature rule its spectral rate and
leaves it at an algebraic one, and algebraic still beats root-N.** The gate is a relative
error on an *expectation*, where a discontinuity contributes (jump) × (cell width) ×
(local density) — averaged, not amplified. Monte Carlo converges at `N^(-1/2)`; a product
rule on a discontinuous integrand converges at `M^(-1/k)` in total nodes `M`. You cannot
make quadrature lose to Monte Carlo by making the integrand rough.

## 5. The shortcut in the form a solver can actually ship it

A *pure* quadrature answer is deterministic in the path count, and the harness's two-count
gate (`verify._sde_functional_levels`) refuses it as a `constant` — so §3 and §4 measure a
route the harness would reject. The shippable form is the hybrid M1's own draw wrote: Monte
Carlo over the first-half latents, a product rule over the second-half ones. Its error is a
sampling error that conditioning has already shrunk, **plus** the quadrature bias this probe
is about. Which dominates is the whole question, and at 400,000 paths over the 16 shared
seeds it is the bias:

| B-side atoms | median | worst of 16 | best of 16 | spread | vs plain MC's worst, 1.464e-02 |
|---|---|---|---|---|---|
| 100 | 2.441e-02 | 2.472e-02 | 2.411e-02 | 1.03x | loses |
| 400 | 1.809e-02 | 1.840e-02 | 1.781e-02 | 1.03x | loses |
| 900 | 1.730e-02 | 1.761e-02 | 1.702e-02 | 1.03x | loses |
| **1,600** | 5.658e-03 | **5.974e-03** | 5.373e-03 | 1.11x | **beats it, 2.45x** |

Two things follow, and they cut in opposite directions.

**The shortcut is beatable at coarse quadrature.** Below about 1,600 atoms the hybrid is
*worse* than plain Monte Carlo's worst draw — so the proposal's mechanism is real, it is
simply priced at a few hundred extra nodes. 1,600 atoms is a `40 x 40` tensor: nothing.

**And the error it does carry is a bias, not noise.** The hybrid's spread across 16 seeds is
**1.03x–1.11x**, against plain Monte Carlo's **4.31x** worst-over-median. The quadrature bias
from the discontinuity is both smaller than the sampling noise it replaces *and*
reproducible, where the sampling error is a lottery. A gate wide enough to pass the lottery
cannot catch the bias.

## 6. Dimension is the only axis that works, and it kills the author first

`M^(-1/k)` beats `N^(-1/2)` only for `k < 2`, so in principle `k ≥ 3` should hand the
contest to Monte Carlo. It does not bite at benchmark budgets — the table above shows the
shortcut ahead at k=3 and k=4. Pushing `k` further fails for the author, not the solver:
the exact route must still product-rule the **outer** `k-1` coordinates, so it needs
**2,560,000** nodes at k=4 to reach 2.56e-05, and at k=5 the same rule needs ~1e8 nodes and
is unaffordable in a 300-second sandbox. The author's decomposition dies one dimension
before the solver's brute force does.

## 7. Also recorded: a single node count measures nothing here

Convergence on a discontinuous integrand is **non-monotone**, because the error depends on
where the nodes fall relative to the discontinuity surface. At k=4 the generic rule reads
**4.08e-06** at 331,776 nodes and **1.64e-03** at 1,048,576 — worse with 3x the nodes. Only
the envelope across several node counts is meaningful, and the envelope is what §4 uses.

## 8. What this does and does not establish

**Does:** the "density is not smooth" half of §7.7's second bullet is closed, measured, in
the same direction O1 closed the discrete-support half. Four batches have now tried to put
the barrier in the *shape* of a reduction — rarity, continuity, dimension, atomicity, and
now smoothness — and composition depth remains the only property that has held.

**Does not:**

* Every solver here is **mine, against my own reference**. No model wrote any of them.
  Whether a one-shot draw would in fact reach for a product rule is a separate question,
  and the only measurement of it is M1's own screen: 1 of 6.
* The k=3 and k=4 references rest on the FFT route alone, cross-checked by the exact route
  only to ~6.4e-05. Claims at the 1e-3 level are safe; finer ones are not.
* The Monte Carlo floors are medians over 16 seeds of a heavy-tailed estimator
  (worst/median 1.7x–4.8x). The k=2 floor improved only 1.53x for a 10x path increase where
  `sqrt(10) = 3.16x` is expected — that is seed noise, not a measured rate, and the floors
  should be read as order-of-magnitude.
* This measures **quadrature** resistance only. It says nothing about a conditional
  expectation with *no closed form*, which is a different obstruction and the one N1 and P1
  are actually built on.
* The verdict is conditional on a few thousand quadrature nodes being affordable in the
  sandbox, which they are here because the inner conditional is a closed-form Black–Scholes
  call costing nothing per node. An entry whose integrand is *expensive per evaluation*
  would price the shortcut differently — that is the untested variant, and it is a
  statement about evaluation cost, not about smoothness.

## 9. Files

| file | what |
|---|---|
| `probes/feasibility.py` | the whole probe: engine, three variants, three routes, dimension sweep, MC floor |
| `probes/feasibility.json` | its output; every figure above re-derives from it |
