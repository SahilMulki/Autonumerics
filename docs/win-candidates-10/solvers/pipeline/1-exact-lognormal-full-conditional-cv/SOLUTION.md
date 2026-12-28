---
id: 1
plan_slug: exact-lognormal-full-conditional-cv
scheme: exact-transition
scheme_family: exact-transition
exact_sampling_components: 1
strategy: Step log X with its exact lognormal (GBM) transition on the given grid and draw C from its exact shock law; estimate the hinge by integrating out W and Z_4 in closed form and summing the Z_1/Z_2 lattice exactly, which leaves a smooth 1-D function of R = a_3 Z_3 + a_5 U_4 to be Monte Carlo averaged under an exact-moment polynomial control variate.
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

- **Method**: exact transition. The continuous leg is GBM, whose log is a Brownian motion with
  drift, so on every step `log X += (mu - sigma^2/2) h + sigma dW` with **no discretization error**.
  C has no diffusion; it is drawn from its exact law (the five shocks) and added at the shock dates.
- **dt**: the graded `dt` (0.01) is the outer grid; this plan does not choose it.
- **Internal substeps**: `M = 1`. The step is exact, so `M` changes nothing: refining it moves no
  moment and no functional at all (the pathwise result is identical up to roundoff). Splitting
  `h` would only add cost. When the kernel supplies `dW`, consume it column by column.
- **num_paths**: 250000 (`evaluation_thresholds.num_paths`); graded call also at 1000000.
- **seed**: 42
- **T**: 1.0
- **Milstein correction**: not applicable (zero in the log coordinates).
- **Expected strong order**: none. This is an exact transition, so the CRN ladder's pathwise
  differences on log X collapse to roundoff. The spec's `order_note` says this over-performance
  is not charged. C does not consume `dW`, so it is declared in `exact_sampling_components`.
- **Expected weak order**: none (exact; no dt bias in any graded quantity).
- **Reference for scoring**: analytic moments (`analytic_moments`, exact at T = 1) for both
  columns; Dynkin on the continuous generator, with test functions of `log X - C` only; and the
  hinge gated at 12% against the harness reference.

## Implementation Notes

### State, RNG and the grid

1. `rng = np.random.default_rng(seed)`. Draw the shocks **first, in this fixed order, independent
   of dt and of whether `dW` is supplied**: `Z_1` (inverse-CDF on the cumulative weights via
   `searchsorted` on `rng.random(N)`), `Z_2 = rng.poisson(2.6, N)`, `U = rng.random((N, 3))`,
   `Z_4 = rng.standard_normal(N)`, `U_4 = rng.random(N)`. Every CRN ladder level then sees the
   same shocks, so column C differs by exactly zero between levels.
2. Only after that, if `dW is None`, draw W increments **one step at a time**
   (`sqrt(h) * rng.standard_normal(N)` per step). Never materialise `(1e6, Nt)`.
3. Apply shock k at the end of the first step whose end time reaches `t_k`, i.e. after step `n`
   with `(n+1)*h >= t_k - 1e-12`. This must work for any `Nt` the ladder uses (dt/2, dt/4, ...).
   Shock 5 lands at the final grid point and **must** be applied. The shocks commute with the GBM
   flow, so where they land on the grid does not change the terminal law.
4. `observables`: at each grid point evaluate `phi` on the **(num_paths, 2) array (log X, C)**,
   column order as `terminal_paths`, and accumulate with the trapezoid rule. The declared test
   functions depend on `log X - C` only, which the shocks leave unchanged.
5. Constraint `finite` is a gate: both columns must be finite. They are, by construction.

### The hinge estimator (the graded quantity, and where this plan earns its accuracy)

Write `A` for everything in `C(1)` except `a_4 Z_4`:
`A = a_1 Z_1 + a_2 Z_2 + a_3 Z_3 + a_5 U_4 - K_tot` (note that `A` includes `-kappa_4`).
Then `C = A + a_4 Z_4` and `log X(1) = m + sigma W(1) + C`, with `m = mu - sigma^2/2 = 0.01`.

**Layer 1 and 2: integrate out W and Z_4.** Given `A`, `(log X(1), Z_4)` is bivariate normal, so

    h(A) = E[ 1{Z_4 >= z*} (X(1) - K)^+ | A ],    z* = (cstar - A)/a_4
         = integral_{z*}^{inf} BlackCall(F = exp(mu + A + a_4 z)) phi(z) dz,
    BlackCall(F) = F Phi(d1) - K Phi(d1 - sigma),  d1 = (log(F/K) + sigma^2/2)/sigma   (undiscounted)

or in closed form, with `s = sqrt(sigma^2 + a_4^2)`, `rho = a_4/s`, `d2 = (m + A - log K)/s`:

    h(A) = exp(mu + A + a_4^2/2) * Phi2(a_4 - z*, d2 + s; rho) - K * Phi2(-z*, d2; rho)

Both forms were checked against each other at A in {-3, -1, 0.5, 2, 4}, and they agree to every
printed digit (1.0504e-04, 7.6550e-02, 1.6239, 11.858, 96.481). numpy has no bivariate normal CDF,
so the quadrature form is the practical one: Gauss-Legendre with at least 96 nodes over
`z in [max(z*, -12), 14]` (return 0 when `z* >= 14`). Clip the lower limit: for large `A`, `z*`
goes far negative while the integrand's mass sits near `z ~ a_4`, so a window anchored at `z*`
would miss it.

**Layer 3: sum the Z_1/Z_2 lattice exactly.** `a_1 Z_1 + a_2 Z_2 = 0.25 n` with
`n = Z_1 + 2 Z_2`, so its law is a pmf on the integer `n`:
`p_n = sum_{z2} Pois(z2; 2.6) * P(Z_1 = n - 2 z2)`. Truncate the Poisson at `z2 = 80` and compute its
pmf through `math.lgamma` to avoid overflow. **Truncate against the payoff, not the probability.**
`h` grows like `exp(0.25 n)`, so an atom's weight in the hinge is `p_n * exp(0.25 n)`, which behaves
like a Poisson(2.6 e^0.5 = 4.29) tail. Do not drop atoms because `p_n` alone is small.

    G(R) = sum_n p_n * h(0.25 n + R - K_tot),     R = a_3 Z_3 + a_5 U_4  in [0, Rmax], Rmax = 7.69

`G` is a smooth, deterministic 1-D function. **Tabulate it once per call** at Chebyshev nodes on
`[0, Rmax]` (257 nodes with a degree-200 Chebyshev fit gave a max node residual of 2.4e-13), then
evaluate it at each path's own `R_i`. Use **the same `Z_3`, `U_4` draws that built column C**: the
estimator must be a simulation over the actual sampled paths. The table costs
257 x ~185 atoms x 96 nodes, about 4.6e6 normal-CDF evaluations. Without scipy, a vectorised
`Phi(x) = 0.5*erfc(-x/sqrt(2))` built as `np.frompyfunc(math.erfc, 1, 1)` is exact to machine
precision and fast enough at this size. A Hart/Cody rational form also works.

**Layer 4: exact-moment polynomial control variate in R.** All remaining variance comes from `R`,
and `G(R)` is smooth, so use controls `P_j(R) - E[P_j(R)]`, `j = 1..d`, with `E[R^k]` computed
**exactly**. `R` is a sum of independent `a_3 U_1, a_3 U_2, a_3 U_3, a_5 U_4`, with
`E[(cU)^k] = c^k/(k+1)`, so combine them by binomial convolution. Exact rational arithmetic via
`fractions.Fraction` is clean. Use an orthogonal basis on the scaled variable, e.g. shifted
Legendre or Chebyshev in `2R/Rmax - 1`, because raw powers of R up to degree 8 make the
least-squares fit ill-conditioned. Fit the coefficients by least squares on the sample, report
the mean of the residual-adjusted values, and report
`functional_se["hinge"] = std(adjusted, ddof=1)/sqrt(N)`.

Measured on 4e5 paths with relative SE scaled to 1e6 paths:

| estimator | rel. SE at 1e6 |
|---|---|
| naive `1{C>=cstar}(X-K)^+` | 1.1e-02 |
| layers 1-3 (W, Z_4, lattice integrated out) | 1.87e-03 |
| + CV degree 2 | 6.8e-04 |
| + CV degree 4 | 8.7e-05 |
| + CV degree 6 | 6.6e-06 |
| + CV degree 8 | 2.7e-07 |

Start at **d = 8**, then measure d = 6, 8, 10 and keep the best. The deterministic parts (table,
quadrature, lattice truncation) must sit well below the SE you end up with: aim for 1e-10
relative or better.

**Self-check, never the answer.** Integrating `G` against the density of `R` deterministically
(Irwin-Hall density, piecewise on [0,1], [1,2], [2,3], times uniform `U_4`) gave **0.69483668**,
which reproduces the spec's reference 0.6948367. Use that to validate the table and `h`, and
**return only the Monte Carlo estimate**.

**Two-count check.** The 1e6 and 250k values must differ and agree within their implied noise.
Both share the same deterministic table, so their difference is pure Monte Carlo. At degree 8
the expected relative difference is ~5e-7, which is clearly nonzero. Print both values and their
relative difference in `__main__`. If it ever comes out below ~1e-10, lower `d`: an estimate that
reads as a constant fails.

### Moments

The moments are recomputed by the harness from `terminal_paths`, so they get no variance
reduction. They are exact-law samples: at 1e6 paths the relative SE is ~0.1% on each mean and
~0.15% on each variance, against gates of 2% and 6%.

### Output

`terminal_paths` (N, 2) float64 = (log X(1), C(1)); `empirical_mean`, `empirical_variance`
(ddof=1) as lists; `functionals = {"hinge": ...}`; `functional_se = {"hinge": ...}`;
`num_paths`, `dt`, `T`; `path_integrals` when `observables` is given. Keep `solve_sde`
importable, with no work at module load.

## Results

Run: `uv run python .../solver.py` (graded arguments dt = 0.01, T = 1, seed = 42; 1.4 s for the 1e6 call).

| quantity | exact | N = 1,000,000 | N = 250,000 |
|---|---|---|---|
| mean log X(1) | -2.693811548621 | -2.693344 | -2.693922 |
| mean C(1) | -2.703811548621 | -2.703697 | -2.704035 |
| variance log X(1) | 5.724021445719 | 5.727718 | 5.751520 |
| variance C(1) | 5.684021445719 | 5.688446 | 5.709717 |
| hinge (reported) | ref. 0.6948367 | 0.6948364070 | 0.6948362546 |
| functional_se["hinge"] | | 1.833e-07 | 3.609e-07 |

- Mean rel. errors <= 0.02% (gate 2%); variance rel. errors <= 0.7% (gate 6%).
- Hinge: degree-8 exact-moment Chebyshev control variate on the conditioned estimator G(R);
  relative SE 2.6e-7 at 1e6 paths (naive pathwise estimator on the same paths: 0.70008 +/- 0.00968,
  i.e. 1.4% SE). Two-count relative difference 2.2e-7, nonzero and within the implied noise.
- Table validation (not returned): E[G(R)] from the Chebyshev table with exact polynomial moments =
  0.6948366818, reproducing the spec reference 0.6948367. Off-node Chebyshev error <= 1.5e-13
  absolute; quadrature doubled in nodes and halved in panel width changes G by 6e-16 relative.
- Hooks checked: explicit `dW` (Nt = 100 and Nt = 8, dt taken as T/Nt) and `observables`
  (`path_integrals` of log X - C has mean 0.00553 at 1000 paths vs exact 0.005).
- Implementation difference from the written plan: the z-quadrature was replaced by the equivalent
  change of variable u = A + a_4 z, so the Black call is tabulated once on a fixed u-grid and
  h(A) is a Gaussian convolution of it. This removes the per-(A, z) normal CDF cost and the
  lower-limit clipping issue; the estimator is mathematically the same.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 4.804e-03
error_is_estimate: false
observed_order_se: 5.120e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
design_order: 0.5000
scheme_family: exact-transition
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
invariants_not_reported: ['unit_mean_shocks']
reference_outcome: validated
mean_rel_err: 8.274e-05
variance_rel_err: 4.804e-03
functional_name: hinge
functional_rel_tol: 0.1200
functional_rel_error: 5.195e-07
functional_bias_rel: 0.0000
functional_se_rel: 5.195e-07
functional_limited_by: sampling
moment_bias_binding: mean
moment_bias_frac_tol: 5.786e-15
moment_bias_actionable: false
accuracy_seeds: 16
accuracy_seed_median_rel_error: 2.891e-03
accuracy_seed_median_se_rel: 5.522e-04
accuracy_refined_num_paths: 500000
accuracy_refined_rel_error: 2.176e-03
accuracy_refined_se_rel: 3.779e-03
order_check: unresolved
mc_se_rel: 2.673e-03
resolved: true
dynkin_z: 1.7075
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 691b67cead07098bb38d178e64562469f7c1cfd934339f5f8575b3674853bde5
solve_time_s: 0.5230
wall_time_s: 106.1900
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, `reference_outcome: validated`; the moment ODE route was not needed; `surrogate_ok` reads `unavailable` because Path A does not run it)
- mean_rel_err:            4.1e-05 (log X), 8.3e-05 (C), against a 2% gate. Standard error of each mean 4.8e-03 absolute, about 1.8e-03 relative; the errors are far inside the interval (family-wise multiplier 2.53 over 4 tests).
- variance_rel_err:        4.80e-03 (log X), 4.52e-03 (C), against a 6% gate. Standard error of each variance 1.54e-02 / 1.52e-02 absolute (2.7e-03 relative), at 250,000 paths.
- mc_se_rel:               2.67e-03   resolved: true (CI width 5.37e-03 relative on both components against a 0.03 bar, i.e. half the 6% gate, as §14 requires)
- functional_rel_error:    5.2e-07 against functional_rel_tol 0.12  (bias 0.0 + sampling 5.2e-07 -> limited by sampling, binding functional hinge). The ladder measured the bias, it did not abstain: `at_roundoff: true`, `d21 = 0.0`, so the exact log X step really does carry no dt error. The hinge reads 0.6948362546 at 250,000 paths against the spec's documentation value 0.6948367, a true relative difference of about 6e-07, consistent with the reported 5.2e-07 standard error. At the 1,000,000 call the solver reports 0.6948364070, so the two-count relative difference is 2.2e-07: nonzero, and about 0.4 combined standard errors, so it passes the two-count check as an estimate rather than a constant.
- observed_order:          not reported (+/- 5.1e-03 on the abstaining estimate), expected 0.5, order_band one-sided below the declared floor. `orders_ok: "unresolved"`, which is the estimator abstaining and not a defect. Component 0 (log X): both pathwise ladder differences sit at roundoff (1.4e-15 against a floor of 3e-12), i.e. the scheme integrates this problem exactly. Component 1 (C): abstained because it is declared in `exact_sampling_components` and draws its own randomness; its pathwise differences are exactly 0.0. The abstention costs the plan nothing by design, and no different scheme is wanted.
- weak_order:              indeterminate, at the noise floor (all three test functions have w0 = w1 = 0.0)
- dynkin:                  ok. z = 1.71, -0.07, 1.68 on the three test functions against the family-wise bar 2.43, on the continuous generator and the log X - C test functions. Not replicated: |z - bar| = 0.721 is just outside the 0.7 margin, so a single seed settled it and the plan was not marginal. The extrapolation order was assumed 1, because the finer residual differences were inside their own noise; that is a property of the exact step (the residual is flat in dt to 1e-15), not of this solver.
- terminal_law:            not declared (`verification.terminal_law` is null in the spec)
- shape:                   skewness 0.0504 +/- 0.0042 and excess kurtosis -0.2166 +/- 0.0075 (C); 0.0501 +/- 0.0042 and -0.2132 +/- 0.0076 (log X). The spec records an excess kurtosis of -0.22 on both columns, so the shape is right.
- constraints:             finite: pass (drift 0.0, headroom 6.0 decades, gate). unit_mean_shocks: `not_reported`, which is a non-gate declaration the kernel does not evaluate and is not a failure.
- reported_moments_agree:  true. The solver's own empirical_mean and empirical_variance agree with the kernel's recomputation to 2.6e-14, so `ddof=1` is used correctly.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments, the estimates are MC-resolved, and Dynkin reached a verdict (`dynkin_ok: true`). Tier A certification, `certified: true`, `agent_cap: null`. Quality index 0.892, 1.32 decades inside the tolerance.

Checks I made on the source before accepting the computed score, since the kernel cannot see them:
- `SOLUTION.md` and `solver.py` describe the same scheme. The code steps log X by its exact lognormal transition, adds the shocks at the first step whose end time reaches each `t_k` (shock 5 included, at the final grid point), and draws C from the exact shock laws. There is no Euler-Maruyama behind a Milstein label and no lookup table.
- The `exact_sampling_components: 1` declaration is correct and the test it implements is the right one. C is drawn from the plan's own RNG and consumes no increment. Component 0 does consume `dW[:, n]` when the kernel supplies it, so the near-zero order on log X is not a hidden defect: the ladder difference is roundoff because the step is exact, not because the supplied increments are ignored.
- The shocks are drawn before any W increment, in a fixed order that does not depend on `dt` or on `dW`, so every CRN level sees identical shocks. That is why the C ladder differences are exactly zero.
- The hinge is a real Monte Carlo estimate. It is built from the same simulated `Z_3` and `U_4` draws that built column C, it changes with `num_paths` and `seed`, and the answer is not returned as a constant. The deterministic parts (the Chebyshev table of G and the exact-moment polynomial control variate) are internal to the estimator, and the spec explicitly admits any variance-reduced estimator that meets those conditions. I did not need to cap.

One thing the numbers do not show, said so that nobody reads more into the 10 than it carries. `functional_rel_error` is the solver's own reported standard error plus a measured bias of zero, not a comparison against `functional_reference`. The independent check in this review (0.6948362546 against 0.6948367) is what supports it, and it agrees.

### Feedback for solver
- None

</review>
