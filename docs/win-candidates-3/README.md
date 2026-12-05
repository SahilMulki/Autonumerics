# `win-candidates-3` — batch 2's Group A, authored and screened (2026-12-05)

Three stiff-drift SDE entries (`docs/sde-win-candidates-2.md` Group A, gitignored; §22–§23
hold the full record). Own suite so batch 2's recorded 2-entry screen denominator cannot move.

| id | slug | equation | truth |
|---|---|---|---|
| G01 | `sde_arrhenius_stiff` | `dX = -L(e^X - K)dt + s dW`, L=50 K=2 s=1 | Kolmogorov, spread 4.7e-10 |
| G02 | `sde_monostable_cubic_stiff` | `dX = -L(X^3 + X - K)dt + s dW`, L=12.5 K=2 s=1 | Kolmogorov, spread 6.3e-10 |
| G03 | `sde_localised_stiff_rational` | `dX = (c - L X/(eps+abs X))dt + s dW`, L=10 c=5 eps=0.2 s=0.3 | Kolmogorov, spread 2.3e-08 |

Scalar with additive noise, so `_kolmogorov_general` solves the backward equation to machine
precision: **the ground truth carries no Monte-Carlo error at all.**

## Branch table (verified through the real sandboxed verifier)

`reference-solvers/` holds the six solvers behind the three correct/wrong pairs.

| scheme | G01 | G02 | G03 | verdict |
|---|---|---|---|---|
| Euler–Maruyama | 620%, 571743% | DIVERGES | 1.55%, 32.6% | **FAIL** |
| tamed Euler | 2.54%, 1507% | 1.37%, 341% | — | **FAIL** |
| split-step, exact drift flow + full noise | 0.31%, **696%** | — | — | **FAIL** |
| drift-implicit, theta = 1 | 0.24%, **66.7%** | 0.38%, **50.0%** | 0.91%, **19.4%** | **FAIL** |
| semi-implicit, theta = 1/2 (trapezoidal) | 0.006%, 0.084% | 0.001%, 0.31% | 0.043%, 0.003% | PASS |
| exponential / OU-matched step | 0.67%, 0.30% | 1.04%, 0.85% | 2.10%, 0.046% | PASS |

(mean %, variance %). The **variance carries every verdict**; every failing scheme is accurate
on the mean, and on G03 Euler's mean beats the correct branch's — so `mean_tol` is deliberately
loose (2–4%) and `var_tol = 3%` decides.

## Screen result: 18 of 18 PASS, and why that is not a win for the baseline

Naked (no manual), Opus + Sonnet, 3 reps each. $2.02, 10.6 min.
`oneshot_wc3_screen_{opus,sonnet}.json`; all 18 submitted solvers in `solvers/`.

Not one of the seven measured failing schemes appeared. But **14 of 18 solvers refined the
forced step internally** (`h = dt/M`, with `M` picked expressly to make `a*h` small), which
removes the effect the entries are built on. 9 of 9 Opus units substepped; 4 Sonnet units are
honest passes at the forced step.

**The structural finding:** the graded `dt` bounds only the *outer* iteration, never the
integrator's internal resolution, and nothing on the moments route measures the effective step
— the two-path-count check varies `num_paths`, and the work-precision sweep records solve time
without gating on it. So **any entry whose discriminator is "scheme X is inaccurate at step h"
is unenforceable on the moments route.** Step-size traps belong on the **pathwise** route,
which hands over increments on a harness-owned grid and already runs a `dt`, `dt/2`, `dt/4`
ladder. This closes Group A as a design, independently of its mechanism being falsified in
`docs/rebaseline-manual-arm/`.
