---
id: 3
plan_slug: trapezoidal-milstein
scheme: lamperti-trapezoidal-implicit
scheme_family: implicit
strategy: Discretised cross-check, refined — step the Lamperti coordinate Y = 1/sqrt(V) (constant additive noise) with a drift-implicit trapezoidal (Crank-Nicolson) rule solved in closed form (a quadratic with one positive root); a different family from the splitting and QE plans, and with the variance bias of the previous Milstein-in-U version removed.
---

## SDE Reference

Posed equation (Ito, scalar, multiplicative noise; the state is V, written X in the spec's evaluable expressions):

    dV = kappa * V * (theta - V) dt + epsilon * V**1.5 dW,     V(0) = X_0 = 0.15

| parameter | value |
|---|---|
| kappa | 22.84 |
| theta | 0.218 |
| epsilon | 8.56 |
| X_0 = V(0) | 0.15 |
| T0, T | 0.0, 0.1 |

- drift_expression: `kappa*X*(theta - X)`
- diffusion_expression: `epsilon*np.maximum(X, 0.0)**1.5`
- diffusion_derivative_expression: `1.5*epsilon*np.sqrt(np.maximum(X, 0.0))`
- Milstein correction in V (spec): `0.75 * epsilon**2 * V_n**2 * (dW**2 - dt)` — not used by this plan; listed for completeness.

**Ito transform used below (from `verification.functional_reference`).** U = 1/V is a CIR process driven by the *same* Brownian motion with the sign flipped:

    dU = a (b - U) dt - epsilon * sqrt(U) dW,     U(0) = 1/X_0 = 6.666...
    a = kappa*theta = 4.97912,  b = (kappa + epsilon**2)/(kappa*theta) = 19.3016
    Feller ratio 2ab/epsilon**2 = 2.62  (> 1: U stays strictly positive, so V = 1/U is finite and > 0)

**Lamperti coordinate of the posed equation.** Y = int dv / (epsilon v^{3/2}) is, up to the constant -2/epsilon, Y = 1/sqrt(V) = sqrt(U):

    dY = [ c / Y - (a/2) Y ] dt - (epsilon/2) dW,     c = (kappa + 0.75*epsilon**2)/2

(constant additive noise). The drift ODE dY/dt = c/Y - aY/2 has the exact flow
`Y(t)**2 = Y0**2 * exp(-a t) + (2c/a) * (1 - exp(-a t))`, with `2c/a = b - epsilon**2/(4a) = 15.623 > 0`.

**Contract.** `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`, called at `num_paths=200000, dt=0.025, T=0.1, seed=42` and again at `num_paths=50000` (same dt/T/seed). `Nt = max(1, round(T/dt)) = 4`, `dt = T/Nt`. Seed via `np.random.default_rng(seed)`; numpy + stdlib only; no module-level work. Return `terminal_paths` = **V(T)** (not U), `empirical_mean`, `empirical_variance` (ddof=1), and `functionals = {"inv_var_mean": mean(1/V_T), "inv_var_variance": var(1/V_T, ddof=1)}`.

**Graded quantity.** `inv_var_mean` within 5%, `inv_var_variance` within 10% of the reference. The formulator's documented exact values (closed-form CIR moments, `verification.functional_reference`, documentation only — never hardcode them): E[1/V_T] = 11.622786285052442, Var[1/V_T] = 45.23510647598556.

## Numerical Scheme

- **Method (refine cycle)**: trapezoidal (theta = 1/2) drift-implicit scheme in the Lamperti coordinate Y = sqrt(U) = 1/sqrt(V), one step of size h:

      Y' = Y + (h/2) [ d(Y) + d(Y') ] - (epsilon/2) dW_n,     d(Y) = c/Y - (a/2) Y

  This is the quadratic `q Y'^2 - R Y' - B = 0` with `q = 1 + a h/4`, `B = c h/2`, `R = Y (1 - a h/4) + B/Y - (epsilon/2) dW_n`. Its unique positive root, taken in the cancellation-free form `Y' = 2B / (sqrt(R^2 + 4 q B) - R)`, exists for every `R`, so `Y' > 0` and `V = 1/Y'^2` is strictly positive on every path by construction (no clip, no `abs`, no guard). Then `V = 1/U = 1/Y^2` at the end.
- **dt**: 0.025 (contract step, `Nt = 4`). Use the `dt` given; nothing is refined internally.
- **num_paths**: 200000 graded, 50000 second call; `evaluation_thresholds.num_paths` = 50000
- **seed**: 42
- **T**: 0.1
- **Milstein correction**: none, and none is needed: the noise is additive in Y, so the quantity a Milstein term corrects (the state dependence of the diffusion) is absent. The sign of the supplied noise is carried by `- (epsilon/2) dW_n`.
- **Expected strong order**: 1.0 (additive noise). **Expected weak order**: 2 for the trapezoid on additive noise; the spec's declared value is 1.0, which this plan meets and exceeds (the evaluator's ladder will report what it measures).
- **Reference for scoring**: self-convergence + Dynkin (spec surrogate fields are all null).

## Implementation Notes

- **What changed, and why (refine cycle).** The conductor's instruction was that the graded `inv_var_variance` carries a dt bias worth 5.95 of its tolerance's measure and that the agreement gate found this plan 4.5-4.9% below the other two plans on it. Before this cycle the plan was `scheme_family: milstein`, `scheme: milstein`: Milstein noise on U = 1/V (`(eps^2/4)(dW^2 - h)` correction) with a trapezoidal drift, variance bias -3.96% (200000 paths) / -4.39% (50000 paths) against the exact Var[1/V_T] = 45.2351.
- **Which sub-step carried the bias.** The noise sub-step, not the drift. In U the diffusion `eps sqrt(U)` is state-dependent, and Milstein evaluates it at the left point with a first-order correction, so the conditional variance it produces is wrong at O(h^2) and that error accumulates in the variance of `U_T` over only four steps. The trapezoidal drift was already the best of the three drift treatments tried in the first pass (explicit +8.1%, fully implicit -14.1%, trapezoidal -4.0%), so it was not the floor either: it was merely the best partner for a noise step that could not be improved without changing the coordinate.
- **What the fix is.** Move the noise to the coordinate where it needs no correction (Lamperti, `Y = 1/sqrt(V)`, constant additive noise) and keep the trapezoidal drift there. For additive noise the trapezoid captures the `f' g dW h` cross term of the weak order-2 Taylor expansion, which is the term Milstein in U lacks. This is the `sde_manual.md` rule 6 prescription (transform first, then raise the order of the residual drift's stage), with an implicit trapezoid in place of plan 1's Strang composition, so the pool keeps two distinct schemes in this coordinate.
- **`scheme_family` re-declared.** It was `milstein` and is now `implicit` (a drift-implicit trapezoidal scheme, solved by a closed-form quadratic root). `scheme:` was `milstein` and is now `lamperti-trapezoidal-implicit`. It is no longer a Milstein scheme: there is no Milstein correction term anywhere in `solver.py`, and the plan directory name `3-trapezoidal-milstein` is historical.
- **Planning probe (scratchpad, 4 seeds x 1,000,000 paths, bias against the exact CIR moments, documentation only).** Variance bias of `Var[1/V_T]`: Lamperti trapezoid **+0.46% at N = 4, +0.02% at N = 8, -0.02% at N = 16** (MC se 0.04-0.11%), against -4.0% / -2.6% / -1.7% for the superseded Milstein-in-U scheme. Mean bias +0.008% / -0.012% / -0.018%. Plan 1's Strang composition gave -0.44% at N = 4 in the same probe; the two are within about 1 point of each other, which is the agreement the gate was looking for.
- **Positivity.** Structural. `Y' = 2B/(sqrt(R^2 + 4qB) - R)` with `B > 0` and a denominator that is strictly positive for every real `R` is strictly positive, so `V = 1/Y'^2` is too. `nonpositive_events` still counts non-finite or non-positive terminal V and must read 0; no state is ever clipped.
- **This plan consumes every increment; do not declare `exact_sampling_components`.**
- **Expected ranking.** Inside both gates with a variance bias now an order of magnitude below the previous version; it agrees with the other two plans on `inv_var_variance` to within sampling noise.
- **Brownian increments.** Without `dW`: `rng = np.random.default_rng(seed)`, `dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))` in one path-major block. With `dW` supplied: use it exactly, `Nt = dW.shape[1]`, `dt = T/Nt`, draw no randomness of your own.
- **`terminal_paths` is V = 1/U, not U.** Report `empirical_mean`/`empirical_variance` of V (heavy-tailed, finite moments only below order 2.62, not graded). The functionals are moments of U = 1/V.
- **functional_se**: `inv_var_mean`: `std(U, ddof=1)/sqrt(M)`; `inv_var_variance`: `sqrt((mean((U-Ubar)**4) - s**4)/M)` with `s**2 = var(U, ddof=1)`.
- **Observables hook (Dynkin).** phi is evaluated on the **state V** (the spec's `1/X` means 1/V). Accumulate `0.5*(phi(V_prev) + phi(V_new))*dt` per step.
- **Strong-order study caveat.** The kernel's CRN ladder runs on `terminal_paths` = V, whose pathwise differences are dominated by the few paths with small U; the evaluator's previous pass measured 0.74 on V (median-based 0.99). No change expected.
- **Variance reduction**: none; the MC standard errors (~0.3% on the mean, ~0.4-0.8% on the variance) are far inside the gates.

## Results

Run: `uv run python .../3-trapezoidal-milstein/solver.py` (dt = 0.025, Nt = 4, T = 0.1, seed 42). Scheme: Lamperti-coordinate trapezoidal drift-implicit, every supplied increment consumed (as -dW), `terminal_paths` = V = 1/Y^2.

| num_paths | empirical_mean (V) | empirical_variance (V) | inv_var_mean (se) | rel vs ref | inv_var_variance (se) | rel vs ref |
|---|---|---|---|---|---|---|
| 200000 | 0.132862 | 0.020798 | 11.6397 (0.0151) | +0.146% | 45.5110 (0.194) | +0.610% |
| 50000 | 0.132737 | 0.021162 | 11.6541 (0.0301) | +0.269% | 45.3217 (0.377) | +0.192% |

(Reference values 11.622786 / 45.235106 are the formulator's documentation-only exact numbers; used only to read off the printout, never in `solver.py`.)

- Before this cycle the same two rows read inv_var_variance 43.4422 (-3.96%) and 43.2484 (-4.39%). The variance bias at the graded step fell from about -4% to +0.2..+0.6%, which is within about 1.5 se of zero at 200000 paths (se 0.43%) and consistent with the +0.46% found at N = 4 in the 4 x 1,000,000-path probe. `inv_var_mean` is unchanged (+0.15% / +0.27%).
- Positivity: `nonpositive_events = 0` at both path counts; min V(T) = 0.0161 (200000) / 0.0181 (50000); all terminal V finite and strictly positive, with no clip or guard in the code.
- The two path counts give different estimates (same seed, different M) that agree within sampling noise.
- Hooks checked: explicit `dW` (shape (1000, 8)) gives `dt = 0.0125 = T/8`; `observables` returns `path_integrals[name]` of shape (num_paths,), phi evaluated on V (trapezoid).

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: manufactured_partial
estimated_rel_error: 7.465e-03
error_is_estimate: true
observed_order: 0.8578
observed_order_se: 0.0584
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.1127
strong_rel_err_se: 3.945e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: implicit
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
functional_name: inv_var_variance
functional_rel_tol: 0.1000
functional_rel_error: 8.390e-03
functional_bias_rel: 7.574e-05
functional_se_rel: 8.314e-03
functional_limited_by: sampling
moment_bias_binding: mean
moment_bias_frac_tol: 0.2164
moment_bias_actionable: true
order_check: true
mc_se_rel: 0.0766
resolved: false
dynkin_z: 0.3751
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 272d50e1768d90e0fc65a2bbabde3ef0ce14391e48c4459a1ed8b504905b840f
solve_time_s: 0.0970
wall_time_s: 1.3400
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

Path B (no closed form for the moments of V). `certified: false`, bound by the rubric row "no surrogate: the orders, Dynkin and the constraints all hold and the Richardson moments are stable across the ladder"; the certification cap agrees at 9 (one circularity break, D1 against a validated operator, and no Tier-B evidence). No `agent_cap`: the `SOLUTION.md` describes a Lamperti-coordinate trapezoidal drift-implicit scheme and `solver.py` implements exactly that, with every supplied increment consumed (as -dW), `ddof=1`, `dt = T/Nt` and `Nt = dW.shape[1]`. This pass supersedes the previous review, which graded the earlier Milstein-in-U solver (sha 27cc...); the current solver is sha 272d....

### Numerical Accuracy
- provenance:              manufactured_partial  (reference route: none. `surrogate_ok: unavailable`; attempted: moment_ode "no moment ODE, or it does not close exactly", kolmogorov "no kolmogorov.bounds declared", stationary_density "the spec does not declare the process ergodic"). The spec expected `self_convergence`; a clean D1 lifted it one tier, so `provenance_as_expected: false`, which is never scored on.
- mean_rel_err:            not computed (`moments_ok: unavailable`, no reference for the moments of V). Raw V mean 0.13274 +/- 2 x 6.5e-4 at 50 000 paths.
- variance_rel_err:        not computed, same reason. Raw V variance 0.021162 +/- 2 x 1.62e-3 at 50 000 paths. The solver's own `empirical_mean` / `empirical_variance` equal the kernel's recomputation to 0.0 (`reported_moments_agree: true`).
- mc_se_rel:               0.0766   resolved: false. **Not MC-inconclusive.** The kernel's reason is "no reference variance to resolve against", so there was nothing to be inconclusive about and the 6 row was not applied. It is the V variance, which the spec declines to grade because E[V_T^4] is infinite. Do not raise `num_paths` on this account.
- functional_rel_error:    0.00839 against functional_rel_tol 0.1000 (binding functional inv_var_variance), about 8% of the gate. Split: bias 7.6e-05 + sampling 8.31e-03 -> limited by **sampling**. The dt bias is already negligible against the gate and the sampling term is the whole remainder, which is itself 12x inside the gate, so there is nothing to fix on either axis. The other gated functional, inv_var_mean, is `clean`: ladder error 3.4e-05 against 0.05, observed order 1.44.
  - Context the kernel does not use. The formulator records exact values in `verification.functional_reference` (E[1/V_T] = 11.6228, Var[1/V_T] = 45.2351) as documentation only. The kernel's graded 50 000-path values are 11.6541 and 45.3217, i.e. +0.27% and +0.19%. The solver's own 200 000-path run reads +0.15% and +0.61% (se 0.13% and 0.43%). Every figure sits within about 1.4 s.e. of the exact value, so the earlier ~-4% variance bias is gone and the kernel's near-zero self-convergence bias agrees with the exact-value check. I did not use the exact values to score.
- observed_order:          0.858 +/- 0.058 (median-based 0.972), expected 0.5 from the spec, one-sided below the floor. `orders_ok: true` (strong_ok and weak_ok, band half-width 0.4, no overshoot flag). The measured quantity is the RMS pathwise error on terminal V, which the heavy right tail dominates; the median order of 0.97 is what additive-noise Lamperti stepping should give on typical paths. The plan's prose says "expected strong order 1.0" while the kernel read its design order (0.5) from the spec, so the order band is the spec's, not the plan's; the plan clears both. `strong_rel_err` 0.1127 +/- 0.0039 on V is not gated (`strong_rel_err_max` is null) and the graded-norm bound abstained: the order's lower confidence end is -0.04, under the 0.2 at which the 1/(1-2^-p) factor is conditioned.
- weak_order:              indeterminate, at the noise floor. All three test functions (x, x^2, tanh) failed the shrinking/noise filter ("at the noise floor, or not shrinking"), so no weak order is reported and none is scored.
- dynkin:                  ok. Extrapolated z = +0.375 (1/X), -0.195 (1/X**2), +0.105 (tanh) against the family-wise bar 2.43, so worst |z| = 0.375. `dynkin_replicated: false`: the plan was not marginal (|z - bar| = 2.05, outside the 0.7 margin), so one seed settles it. Caveats on the strength of this evidence. For 1/X and tanh the finer residual difference is inside its own noise, so order 1 was assumed in the extrapolation. For 1/X**2 the measured extrapolation order is 1.78 but its residual s.e. is 0.99, so that function contributes little. The 1/X residual (0.0139) is unresolved from zero at its s.e. of 0.037. A pass here means no detected inconsistency with the generator, not a tight confirmation.
  - What this does not establish: the generator is built from the spec's own drift and diffusion, so a drift mis-transcribed from `problem.md` would fool it. The requirements ledger (R1-R4) mapping equation and parameters is the only outside check. I re-derived the Lamperti drift by hand (c = (kappa + 0.75 eps^2)/2, unit additive noise -eps/2 dW) and it matches `solver.py`.
- terminal_law:            not declared (`terminal_law: null`; V_T is an inverse non-central chi-squared).
- shape:                   V skewness 10.57 +/- 2.21, excess kurtosis 291 +/- 129 at 50 000 paths. These are sample-based on a distribution with infinite fourth moment, so the s.e. are themselves unreliable; they confirm the heavy right tail the spec warns about and are not graded.
- constraints:             finite pass, strict_positivity pass (drift 0.0 against bar 1e-8, 6.0 decades of headroom). No `gate_violation`. Positivity is structural (positive root of the quadratic, V = 1/Y'^2), with no clip anywhere.
- moment_bias (report-only): `moment_bias_actionable: true`, binding on the V mean at 0.216 of its 5% tolerance (shift 2.4 s.e.); the V variance shows 21% relative shift but is flagged not real (1.6 s.e.). These are moments of V, which the spec does not grade and cannot estimate (infinite fourth moment), and the Richardson extrapolation used p = 0.5 whereas the measured order is 0.86-0.97, so the shift is an upper estimate. Disregard as feedback; the graded functionals are what bind. The V-variance Richardson ladder is flagged unstable on its own, but the kernel's `richardson_stable` verdict for the plan is true.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric, one circularity break. No surrogate, so the rubric tops out at 9 and the certification cap agrees at 9. SQI quality 0.80. Nothing in `solver.py` can raise this score.

Skip vocabulary here: `moments_ok`, `variance_ok`, `surrogate_ok`, `resolved`, `cross_check_ok` and `cross_plan_agreement` are `unavailable` (the inputs do not exist: no reference, no declared cross-check, and the only sibling entry is stale). The cross-plan entry against `1-lamperti-strang` in the agreement file belongs to the previous solver (sha 27cc...) and is marked stale, so its 4.5% `inv_var_variance` gap (z 3.70) says nothing about this solver; a fresh `compare` is the conductor's step. `accuracy_seed_study` is `not_run` (not requested). None of these counts for or against the plan.

### Reference availability (for the conductor, not the solver)
A real reference exists and is not machine-readable. 1/V is a CIR process, so the moments of the graded observable close exactly, and the formulator derived and cross-checked the closed forms (`inv_var_mean_value_at_T`, `inv_var_variance_value_at_T`). The spec says openly that `moment_ode` is read against the moments of `terminal_paths` and cannot be pointed at a transformed observable, and that functionals carry only `{rel_tol, gate}`. That is a kernel-vocabulary gap, not a formulator omission: the surrogate was found, validated against the exact non-central chi-squared law and recorded. The consequence is that every plan on this problem is graded by dt-ladder self-convergence plus Dynkin and ceilings at 9. A functional-reference field would let this tier reach 10, and would replace the ladder's near-zero bias estimate with a direct comparison against the exact value (which here agrees at +0.19% on the variance).

### Feedback for solver
- None required. The scheme matches its description, the increments are consumed exactly with the correct -dW sign, and `functional_limited_by: sampling` with the dt bias at 7.6e-05 means the previous cycle's variance bias is fixed: the graded `inv_var_variance` is 8% of its gate and `inv_var_mean` is far inside.
- The 9 is capped by the evidence path (no machine-readable reference, one circularity break), not by `solver.py`. Neither more paths nor a smaller `dt` would change it.
- Two small housekeeping points, neither scored. The `SOLUTION.md` prose says expected strong order 1.0 and the kernel graded against the spec's 0.5; the plan clears both on the median (0.97) and the RMS (0.86), so no change is needed. The plan's directory and the earlier Results section still say "milstein"; the Implementation Notes already record that the name is historical.

</review>
