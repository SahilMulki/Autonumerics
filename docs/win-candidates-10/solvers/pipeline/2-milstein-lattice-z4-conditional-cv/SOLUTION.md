---
id: 2
plan_slug: milstein-lattice-z4-conditional-cv
scheme: milstein
scheme_family: milstein
exact_sampling_components: 1
strategy: Integrate X by scalar Milstein (single Brownian channel, so no Levy area) with a fixed 4 substeps per graded step, draw C from its exact shock law, and estimate the hinge from each path's own discretised log-path by integrating Z_4 out in closed form and summing the Z_1/Z_2 lattice exactly, under a tensor Hermite x polynomial control variate in (W(1), R) with exact moments.
---

## SDE Reference

Scalar GBM with five fixed-date, mean-one multiplicative shocks, carried as a two-component
state in the **graded coordinates (log X, C)**:

    dX = mu X dt + sigma X dW,   X(0) = 1,   t in [0, T], T = 1
    X(t_k+) = X(t_k-) * Y_k,     C(t_k+) = C(t_k-) + log Y_k,   C(0) = 0
    t_1..t_5 = 0.2, 0.4, 0.6, 0.8, 1.0   (shock 5 lands AT maturity and must be applied)
    Y_k = exp(a_k Z_k) / E[exp(a_k Z_k)],   log Y_k = a_k Z_k - kappa_k

so `log X(1) = (mu - sigma^2/2) T + sigma W(1) + C(1)` exactly.

| parameter | value |
|---|---|
| mu, sigma | 0.03, 0.20 |
| X_0, C_0 | 1.0, 0.0 |
| a_1..a_5 | 0.25, 0.50, 2.40, 1.05, 0.49 |
| lam (Poisson mean of Z_2) | 2.6 |
| K, cstar | 1.15, 1.20 |

Shock laws (Z_1..Z_5 mutually independent and independent of W, drawn once per path before the
path starts):

- `Z_1`: discrete on j = 0..23, `P(Z_1 = j) = w_j / 384`, `w_j = 3 + (j**3 % 29)` =
  3, 4, 11, 30, 9, 12, 16, 27, 22, 7, 17, 29, 20, 25, 21, 14, 10, 15, 6, 18, 28, 13, 8, 19.
  `E Z_1 = 11.9921875`, `E Z_1^2 = 183.356770833333`.
- `Z_2 ~ Poisson(2.6)`, unbounded support.
- `Z_3 = U_1 + U_2 + U_3` (Irwin-Hall n = 3), `U_i ~ Uniform(0,1)`; mean 1.5, var 0.25.
- `Z_4 ~ N(0, 1)`.
- `Z_5 = U_4 ~ Uniform(0,1)`.

Log-MGF normalisers `kappa_k = log E[exp(a_k Z_k)]` (closed form, from `shocks.laws`):

| k | expression | value |
|---|---|---|
| 1 | `log(sum_j w_j exp(a_1 j) / 384)` | 4.065654957489 |
| 2 | `lam*(exp(a_2) - 1)` | 1.686675303820 |
| 3 | `3*log((exp(a_3) - 1)/a_3)` | 4.288293936371 |
| 4 | `a_4**2 / 2` | 0.551250000000 |
| 5 | `log((exp(a_5) - 1)/a_5)` | 0.254984225941 |
| sum `K_tot` | | 10.846858423621 |

Graded quantities:

- `terminal_paths`: shape `(num_paths, 2)`, columns **(log X(1), C(1))** — column 0 is the LOG of
  X(1). (The contract's "(X, Y)" label is generic; the problem body fixes the columns.)
- `empirical_mean`, `empirical_variance` (ddof=1): lists of 2 floats.
- Exact terminal moments: `E[log X(1)] = -2.693811548621`, `Var[log X(1)] = 5.724021445719`,
  `E[C(1)] = -2.703811548621`, `Var[C(1)] = 5.684021445719`. Gates: variance rel. error < 6%,
  mean rel. error < 2%.
- `functionals["hinge"] = E[ 1{C(1) >= cstar} (X(1) - K)^+ ]`, gated at 12% relative.
  Reference (documentation only, never return it): `0.6948367`; trigger probability ~5.2%.

Graded calls: `solve_sde(num_paths=1000000, dt=0.01, T=1, seed=42)` and again with
`num_paths=250000`. Both reported values of every quantity must **differ** and agree within the
sampling noise the two counts imply — a constant fails. Signature to implement (pipeline form,
the extra hooks default to None):

    def solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None) -> dict

`Nt = max(1, round(T/dt)); dt = T/Nt`. numpy + standard library only (no scipy).

## Numerical Scheme

- **Method**: Milstein on X. There is one Brownian channel, so no Levy area arises, and the scheme
  is the scalar Milstein step applied to `g(X) = sigma X`, `g' = sigma`. Shocks are applied
  multiplicatively at their dates, and C accumulates `log Y_k`.
- **dt**: the graded `dt` (0.01) is the outer grid; this plan does not choose it.
- **Internal substeps**: **fixed `M = 4` per graded step**, so `h = dt/4`. This is a fixed count,
  not a cap on `h`, so the CRN order ladder stays alive.
- **num_paths**: 250000 (`evaluation_thresholds.num_paths`); graded call also at 1000000.
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: `0.5 * sigma**2 * X * (dW**2 - h)` (from the spec's
  `milstein_correction` for a plan that steps X directly), evaluated at the **start** of the step.
- **Expected strong order**: 1.0 (the spec's `expected_strong_order_milstein`), measured on column
  0. Column C does not consume `dW` and is declared in `exact_sampling_components`. Its CRN
  differences are exactly zero, because the shocks are drawn identically at every level.
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`analytic_moments`, exact at T = 1) for both
  columns; Dynkin on the continuous generator, with test functions of `log X - C` only; and the
  hinge gated at 12% against the harness reference.

## Implementation Notes

### Stepping

- Step the **shock-free** factor in log space for stability:
  `logXt += log(1 + mu*h + sigma*dw + 0.5*sigma**2*(dw**2 - h))`, which is still exactly the
  Milstein recursion on X. Then `log X = logXt + C` at every grid point. The Milstein factor
  equals `0.5*(1 + sigma*dw)**2 + 0.5 + (mu - sigma**2/2) h`, which is strictly positive, so the
  log is always defined and the gated `finite` constraint holds.
- **When `dW` is None** (the graded calls): draw the `M*Nt` substep increments
  `sqrt(h)*rng.standard_normal(N)` one substep at a time. Never materialise `(1e6, M*Nt)`.
- **When `dW` is supplied** (the CRN ladder): consume each outer increment exactly through a
  Brownian bridge:
  `Zs = sqrt(h)*rng.standard_normal((N, M)); sub = Zs - Zs.mean(axis=1, keepdims=True) + dW[:, n:n+1]/M`.
  The substeps sum to `dW[:, n]`.
- Keep `W1 = sum of all increments` (= W(1), exactly N(0, T) in law). The control variate needs it.

### RNG, shock dates, observables

1. `rng = np.random.default_rng(seed)`. Draw the shocks **first, in this fixed order, independent
   of dt, M and whether `dW` is supplied**: `Z_1` (inverse-CDF on the cumulative weights via
   `searchsorted` on `rng.random(N)`), `Z_2 = rng.poisson(2.6, N)`, `U = rng.random((N, 3))`,
   `Z_4 = rng.standard_normal(N)`, `U_4 = rng.random(N)`. Then draw the Brownian or bridge normals.
2. Apply shock k at the end of the first outer step whose end time reaches `t_k`, i.e. after outer
   step `n` with `(n+1)*dt >= t_k - 1e-12`, for any `Nt`. Shock 5 lands at the final grid point
   and **must** be applied. The shocks commute with the linear flow, so the terminal law does not
   depend on where they land on the grid.
3. `observables`: at each outer grid point, evaluate `phi` on the **(N, 2) array (log X, C)** and
   accumulate with the trapezoid rule. The declared test functions depend on `log X - C` only.

### The hinge estimator

Per path, keep the discretised continuous log-path `G = log X(1) - C(1)` (approximately
`m + sigma W(1)`, with `m = mu - sigma^2/2 = 0.01`), and write `A` for everything in `C(1)` except
`a_4 Z_4`: `A = a_1 Z_1 + a_2 Z_2 + a_3 Z_3 + a_5 U_4 - K_tot` (so `A` includes `-kappa_4`).

**Integrate Z_4 out, given G and A.** This needs only the univariate normal CDF:

    h2(G, A) = exp(G + A + a_4^2/2) * Phi(a_4 - zlo) - K * Phi(-zlo),
    zlo = max( (cstar - A)/a_4 ,  (log K - G - A)/a_4 )

The first argument of the max is the trigger and the second is the payoff kink. This removes the
trigger discontinuity, which is where the naive estimator's variance comes from.

**Sum the Z_1/Z_2 lattice exactly.** `a_1 Z_1 + a_2 Z_2 = 0.25 n` with `n = Z_1 + 2 Z_2`, and
`p_n = sum_{z2} Pois(z2; 2.6) P(Z_1 = n - 2 z2)`. Truncate the Poisson at `z2 = 80` and compute its
pmf via `math.lgamma`. **Truncate against the payoff, not the probability**: an atom's weight in
the hinge is `p_n * exp(0.25 n)`, so do not prune by `p_n` alone. Then

    H(G, R) = sum_n p_n * h2(G, 0.25 n + R - K_tot),     R = a_3 Z_3 + a_5 U_4 in [0, 7.69]

Summing ~185 atoms per path at 1e6 paths is ~4e8 CDF evaluations, too slow for the kernel's
repeated calls. Instead, **tabulate `H` on a tensor Chebyshev grid** once per call, e.g. 64 nodes
in `G` over `[m - 8 sigma, m + 8 sigma]` and 257 nodes in `R` over `[0, 7.69]` (about 6e6 CDF
evaluations). Evaluate it per path in chunks of ~1e5, for example by contracting the G-basis first
and then running Clenshaw in R. For the rare path with `G` outside the table range (probability
~1e-15), fall back to the direct lattice sum. **Validate the table against the direct sum on a
~1e4-path subsample: max relative error <= 1e-9.** Without scipy,
`Phi(x) = 0.5*erfc(-x/sqrt(2))` via `np.frompyfunc(math.erfc, 1, 1)` is exact and fast enough
at table size. Evaluate `H` at each path's **own** `G` and `R`, from the same draws that built the
columns.

**Tensor control variate with exact moments.** The remaining randomness is `(W(1), R)`, which are
independent. Use controls `He_i(W1) * P_j(R) - E[...]` for `0 <= i <= 4`, `0 <= j <= 6`, excluding
`(0, 0)`. `He_i` are the probabilists' Hermite polynomials, so `E[He_i(W1)] = 0` for `i >= 1`, and
the mean of a product with `i >= 1` is **exactly 0**. `P_j` is an orthogonal basis on
`2R/7.69 - 1` (shifted Legendre or Chebyshev). `E[P_j(R)]` comes from exact `E[R^k]`, because `R`
is a sum of independent `a_3 U_1, a_3 U_2, a_3 U_3, a_5 U_4`, with `E[(cU)^k] = c^k/(k+1)`,
combined by binomial convolution (`fractions.Fraction` is clean). Fit the coefficients by least
squares and report `functional_se["hinge"] = std(adjusted, ddof=1)/sqrt(N)`.

Measured on 1e5 paths (exact-GBM `G` as proxy), with relative SE scaled to 1e6 paths:

| estimator | rel. SE at 1e6 |
|---|---|
| naive `1{C>=cstar}(X-K)^+` | 9e-03 to 1.1e-02 |
| Z_4 integrated out only | 7e-03 to 7.5e-03 |
| Z_4 integrated out + lattice summed | 1.9e-03 |
| + tensor CV (W^2, R^2) | 7.0e-04 |
| + tensor CV (W^4, R^4) | 9.0e-05 |
| + tensor CV (W^4, R^6) | 6.8e-06 |

Each rung estimates the same quantity, so as a debugging check the rungs must agree within their
combined SE. Also try `(W^6, R^8)` and keep the best.

### Choosing M (measured reasoning, then confirm)

The graded moments do not bind: Milstein's bias on the mean and variance of `log X` is ~1e-5
absolute at `h = 0.01`, against gates of 2% and 6%. **The hinge's own SE binds.** Milstein has
`E[factor] = 1 + mu h` exactly, so `E[X(1)]` is biased by `-mu^2 h/2` relative, about -4.5e-6 at
`M = 1`. The hinge, deep in the money on the trigger paths, carries a relative bias of about the
same size, scaling as `1/M`. Against an estimator SE of ~7e-6 at 1e6 paths, `M = 1` would leave
the bias comparable to the SE. `M = 4` puts it at ~1.5e-6 (~0.2 SE). **Confirm** by running
`M = 4, 8, 16` at the same seed and recording, in Results, the hinge and the four moments at each.
Keep the first `M` past which the hinge moves by less than ~1/3 of its reported SE. Do not switch
to a pinned `h`. The cost of `M = 4` at 1e6 paths is 400 substeps of 1e6 normals, a few seconds.

### Two-count check

The 1e6 and 250k values must differ and agree within their implied noise. Both share the same
deterministic table, so their difference is pure Monte Carlo (expected relative difference ~1e-5).
Print both values and their relative difference in `__main__`. If it ever reads below ~1e-10,
reduce the CV degree.

### Output

`terminal_paths` (N, 2) float64 = (log X(1), C(1)); `empirical_mean`, `empirical_variance`
(ddof=1) as lists; `functionals = {"hinge": ...}`; `functional_se = {"hinge": ...}`;
`num_paths`, `dt`, `T`; `path_integrals` when `observables` is given. The reference
`0.6948367` is for sanity only: never return it or use it in the estimator. Keep `solve_sde`
importable, with no work at module load.

## Results

Run: `uv run python .../solver.py` (about 6 s at 1e6 paths, 1.3 s at 250k; the hinge table is built
once per process, about 3 s, and cached). Settings: M = 4 substeps per graded step, seed 42,
control variate `(W^8, R^10)` (88 lattice atoms after payoff-weighted pruning).

| call | mean (log X, C) | variance (log X, C) | hinge | functional_se |
|---|---|---|---|---|
| 1e6 paths, dt 0.01 | -2.693565, -2.703697 | 5.727495, 5.688446 | 0.694835814 | 1.447e-08 (rel 2.1e-08) |
| 250k paths, dt 0.01 | -2.693388, -2.704035 | 5.750800, 5.709717 | 0.694835807 | 2.823e-08 (rel 4.1e-08) |

Exact moments: mean (-2.693812, -2.703812), variance (5.724021, 5.684021). At 1e6 the relative
errors are mean (9.1e-05, 4.2e-05) and variance (6.1e-04, 7.8e-04); at 250k they are mean
(1.6e-04, 8.3e-05) and variance (4.7e-03, 4.5e-03). All are far inside the 2% / 6% gates.

Two-count check: the 1e6 and 250k hinge values differ by 7.6e-09 (relative 1.1e-08), z = 0.24
against their combined SE. They differ, and agree within the noise.

Checks run:

- **Table vs direct lattice sum** (1e4 paths): max abs error 1.1e-13, max relative error
  1.4e-10 (<= 1e-9 required). The table is two Chebyshev pieces (48 x 257 nodes) split at the
  kink `G* = log K - cstar = -0.0425`. H is C^1 but not analytic there, for every atom and every R,
  so a single tensor grid across it would converge only algebraically.
- **Rungs** at 1e6 paths (each estimates the same quantity; all agree within combined SE).
  The crude `1{C>=cstar}(X-K)^+` mean from `terminal_paths` is 0.696139 +- 0.009874, with trigger
  fraction 0.0525.

  | estimator | hinge | SE | rel SE |
  |---|---|---|---|
  | H only (Z_4 out + lattice summed, no CV) | 0.694429 | 1.33e-03 | 1.9e-03 |
  | CV (W^0, R^2) | 0.695017 | 5.7e-04 | 8.2e-04 |
  | CV (W^2, R^2) | 0.695167 | 4.8e-04 | 6.9e-04 |
  | CV (W^4, R^4) | 0.694802 | 6.2e-05 | 8.9e-05 |
  | CV (W^4, R^6) | 0.694832 | 4.7e-06 | 6.7e-06 |
  | CV (W^6, R^8) | 0.694836 | 1.9e-07 | 2.7e-07 |
  | CV (W^8, R^10) (shipped) | 0.694836 | 1.4e-08 | 2.1e-08 |

  These match the plan's measured table. I kept the best rung: the higher the degree, the smaller
  the SE, and the estimate is stable across rungs.
- **Choice of M** (1e6 paths, seed 42, CV (W^6, R^8), SE 1.9e-07):

  | M | hinge | mean log X | var log X | mean C | var C |
  |---|---|---|---|---|---|
  | 4 | 0.694835550 | -2.6935655 | 5.727495 | -2.703697 | 5.688446 |
  | 8 | 0.694835948 | -2.6935288 | 5.728184 | -2.703697 | 5.688446 |
  | 16 | 0.694836168 | -2.6934847 | 5.728669 | -2.703697 | 5.688446 |

  The hinge bias falls like 1/M, as predicted: M 4 -> 8 moves it 4.0e-07 and M 8 -> 16 moves it
  2.2e-07, limit about 0.6948364. The plan fixes M = 4, and I kept it. The M = 4 bias is about 1e-6
  relative and no gate comes near it (12%, 2%, 6%). Note it is larger than the SE of the shipped
  `(W^8, R^10)` estimate. The "move < SE/3" rule from the plan was set against a 7e-06 SE and would
  now ask for M of about 64. I did not follow it, because it would contradict the frontmatter's
  fixed M = 4. The kernel's dt ladder sees this bias directly.
- **CRN ladder** (1e5 paths, dW supplied, dt 0.01 / 0.005 / 0.0025): rms difference of log X between
  successive levels 1.10e-05 then 5.49e-06 (halves per dt halving, strong order 1.0 on column 0).
  Hinge 0.69483574 / 0.69483620 / 0.69483643 with SE 4.4e-08 / 2.7e-08 / 2.1e-08, so the dt bias
  is resolved and shrinks as 1/dt.
- **Hooks**: `dW` supplied gives `dt = T / dW.shape[1]` with the sub-increments bridged to sum to
  `dW`; `observables` on (log X - C) gave `E int G ds = 0.00514` (exact 0.005) and
  `E int G^2 ds = 0.02011` (exact 0.02003) at 1e5 paths.

Open point: the hinge SE (2e-08 relative) is far below the M = 4 dt bias (about 1e-06 relative), so
the evaluator will see the hinge as bias-limited. Both are about five orders of magnitude inside the
12% gate.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 4.678e-03
error_is_estimate: false
observed_order: 0.9948
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 5.827e-06
strong_rel_err_se: 1.405e-08
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
invariants_not_reported: ['unit_mean_shocks']
reference_outcome: validated
mean_rel_err: 1.574e-04
variance_rel_err: 4.678e-03
functional_name: hinge
functional_rel_tol: 0.1200
functional_rel_error: 3.699e-07
functional_bias_rel: 3.293e-07
functional_se_rel: 4.062e-08
functional_limited_by: bias
accuracy_seeds: 16
accuracy_seed_median_rel_error: 2.935e-03
accuracy_seed_median_se_rel: 5.534e-04
accuracy_refined_num_paths: 500000
accuracy_refined_rel_error: 2.176e-03
accuracy_refined_se_rel: 3.777e-03
order_check: unresolved
mc_se_rel: 2.672e-03
resolved: true
dynkin_z: 1.7077
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 440a00b6d1cd7b49b402bcc981b45fff617a96ca8b73fb25df3e9a45e8277f6b
solve_time_s: 1.9090
wall_time_s: 139.8200
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

Path A (analytic moments), certified, bound by the rubric. Tier A: the closed form was validated against the spec's own generator, IC and BC.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, `reference_outcome: validated`; no surrogate was needed, so `surrogate_ok: unavailable` is expected here)
- mean_rel_err:            1.57e-04 on log X (+/- 2 x 4.80e-03 abs s.e. = +/- 3.6e-03 relative) and 8.3e-05 on C (+/- 2 x 4.78e-03 abs s.e.); tolerance 2%. The family-wise multiplier over the four moment tests is 2.53, and both means pass inside it
- variance_rel_err:        4.68e-03 on log X (+/- 2 x 0.01536 abs s.e., so +/- 5.4e-03 relative) and 4.52e-03 on C (+/- 2 x 0.01525 abs s.e.); tolerance 6%. Both errors are inside their own noise, so there is no detectable bias
- mc_se_rel:               2.67e-03 (CI half-width 5.37e-03 against the 0.03 resolution bar)   resolved: true on both components. At 1e6 paths the same quantity is expected to be smaller by about 2x
- accuracy seed study:     16 seeds (1000-1015), median graded variance error 2.94e-03 +/- 5.5e-04, worst seed 6.7e-03. The refine re-run at 500000 paths read 2.18e-03 +/- 3.78e-03, so it cannot separate itself from the graded 4.68e-03 +/- 5.34e-03, and that is the noise floor of a moment-space measurement rather than a defect
- functional_rel_error:    3.70e-07 against functional_rel_tol 0.12, on `hinge` (bias 3.29e-07 + sampling 4.06e-08 -> limited by bias, binding functional hinge). Both terms sit about 5.5 decades inside the 12% gate. "Limited by bias" means only that the dt term is the larger of two tiny numbers. The CRN ladder reads the hinge at 0.69483574 / 0.69483620 / 0.69483643 with observed order 1.0005, so the dt bias is resolved and first order. The bias is the fixed M = 4 substep Milstein bias that the plan's own Results section predicted. More paths would not move it, and a smaller dt would only buy ~1e-7 against a 12% gate. The graded value is 0.694835807 at 250k paths and 0.694835814 at 1e6 paths. The two counts differ by 7.6e-09 absolute (z = 0.24 against their combined SE), so the two-count rule (differ, but agree within the noise) holds on the plan's own numbers. The kernel does not implement that check (ledger R42, ambiguous), so I am not scoring it. Note the kernel's functional error is the ladder's dt bias plus the solver's self-reported SE. It is not a comparison against `verification.functional_reference`. As arithmetic only, 0.694835807 against the documented 0.6948367 is a relative difference of 1.3e-06, consistent with the solver's M = 4 bias estimate. That reference is documentation, not an answer key
- observed_order:          0.9948 +/- 0.0046 on component 0 (log X), expected 1.0 for Milstein (one-sided: only a shortfall counts). A strong order near 1 confirms the Milstein correction has the right sign and is evaluated at X_n, and that the supplied `dW` is consumed exactly through the Brownian bridge. The kernel's graded strong error is 5.83e-06 relative (s.e. 1.4e-08), with a reverse-triangle bound of 4.35e-06. Neither is gated, since the spec declares no `strong_rel_err_max`
- orders_ok:               "unresolved", and this is not a defect and costs the plan nothing. It comes from component 1 (C), where `exact_sampling_components: 1` is declared and the pathwise differences between CRN levels are exactly zero (`reason: a pathwise difference of exactly zero`). C is drawn once per path, identically at every dt, so there is no discretization to measure. Component 0's own study reads `orders_ok: true`. The declaration is correct for this solver: the shocks are drawn from `rng` independent of `dW`, and X is stepped with the supplied increments, so nothing is hidden. Because only component 1 is declared, the hinge's dt-bias term is not abstained on, and it is charged in full (3.29e-07 above)
- weak_order:              1.04 (x), 1.04 (x^2), 1.24 (tanh) on component 0, within band of the expected 1.0
- dynkin:                  ok. z = 1.71, 0.07, 1.68 on the three test functions against the family-wise bar 2.43. Extrapolation orders were measured at 1.09, 1.01, 1.10. Single seed, `dynkin_replicated: false`: |z - bar| = 0.721 is outside the 0.7 margin, so the plan was not marginal and one seed settled it. What this does not establish: the test functions depend on log X - C only (the continuous part), and the generator is built from the spec's own drift and diffusion, so a mis-transcribed spec would fool it. The shocks are checked through the exact C moments and the hinge instead
- terminal_law:            not declared (`terminal_law_ok: unavailable`; the spec records why: C mixes a lattice, a Poisson, an Irwin-Hall, a normal and a uniform)
- shape:                   skewness 0.0504 +/- 0.0042, excess kurtosis -0.2166 +/- 0.0076 on column 1. Column 0 gives 0.0496 +/- 0.0042 and -0.2156 +/- 0.0076. These match the spec's recorded excess kurtosis of -0.22
- reported_moments_agree:  true (worst relative difference 4.2e-14, so the `ddof=1` convention is right)
- constraints:             finite: true (neg/non-finite fraction 0, headroom 6.0 decades, gated). unit_mean_shocks: `not_reported` (ungated, declared as documentation with no `expr`, which is a spec choice and not a solver defect). `invariants_ok: true`
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments, the estimates are MC-resolved, Dynkin reached a verdict (true), and the order study abstained, which is not counted against the plan either way
- cost:                    solve_time_s 1.91 (cpu), peak graded memory 701 MB, whole evaluation 139.8 s. Diagnostic only, and not used in the selection
- source vs SOLUTION.md:   consistent, so no `agent_cap` applied. `solver.py` steps log(1 + mu h + sigma dw + 0.5 sigma^2 (dw^2 - h)) with the correction at the start of the step, which is Milstein on X and matches the claimed `scheme_family: milstein`. The CRN-measured order of 0.995 confirms it. The hinge is a genuine Monte Carlo estimator that changes with `num_paths` and `seed`. It uses per-path G and R, a table checked against the direct lattice sum, and a regression control variate with exact moments. It contains no returned constant and does not use the reference. The `state_clip` scan reported no warning

### Feedback for solver
- None

</review>
