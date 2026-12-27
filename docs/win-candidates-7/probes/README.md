# M1 design probes — all `$0`, no model calls

Run order, and what each settled.

| probe | what it settled |
|---|---|
| `design.py` | route A for the truth, and that it converges spectrally (2e-14 over node counts 30–80) because the damping factor is analytic in the latents |
| `ladder.py` | **the measurement the entry exists for**: `r3`, the one-dimensional form of L1's winning lever, earns 1.36x while `r4` (two-dimensional) earns 49.4x and `r5` (2-D control variate) 766.9x |
| `validate.py` | routes B and C — FFT self-convolution plus a midpoint rule (second order in the rebinning) and a 20M-path sample — and the Euler bias under **common random numbers** |
| `calib.py` | the gate, by measuring the worst legal naive solver over 24 seeds; this is what moved the strike from 1.8 to 1.45 |

Two notes a later reader needs.

**The strike moved because of `calib.py`, not taste.** At K = 1.8 a legal
Euler-plus-direct solver reached 5.73% of 24 seeds against an 8% gate (0.716x), and
refining the step did not fix it: at dt = 0.0025 the bias is only −0.46% and the worst
case is still 4.43%, because the binding floor is the direct average's own sampling
spread on a payoff that far out of the money. At K = 1.45 that solver's worst is 2.04%
(0.254x) **and** the 2-D lever is larger, 49.4x against 30.1x.

**`validate.py` carries a bug fix worth keeping.** Its first version paired the Euler
leg against `F exp(sigma W(T) - V/2)`, which is not the exact solution when `sigma`
varies along the path; the exact leg must accumulate `sum_i sigma_i dW_i` on the same
increments. Before the fix the "bias" was a mix of bias and a mismatched control.
