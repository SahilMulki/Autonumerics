---
id: 3
plan_slug: euler-maruyama
scheme: euler-maruyama
scheme_family: euler-maruyama
strategy: Plain Euler-Maruyama on the continuous part at the given dt with continuous-time compound-Poisson jumps bucketed into their steps from a separate seeded stream; the unadorned discretised cross-check for the pool.
---

## SDE Reference

Scalar Ito jump-diffusion (Merton 1976), compensated drift:

    dX = (r - lam*kappa) X dt + sigma X dW + X dJ,      X(0) = X_0

- J: compound Poisson, intensity `lam`; at each jump X -> X * Y, Y = exp(Z), Z ~ N(mu_J, delta_J**2)
- kappa = E[Y] - 1 = exp(mu_J + delta_J**2/2) - 1 = -0.550109023493067
- continuous drift (code): `(r - lam*(np.exp(mu_J + 0.5*delta_J**2) - 1.0)) * X`, i.e. mu * X with mu = r - lam*kappa = 0.1050109023493067
- diffusion (code): `sigma * X`

| parameter | value |
|---|---|
| X_0 | 100.0 |
| r | 0.05 |
| sigma | 0.15 |
| lam | 0.1 |
| mu_J | -0.90 |
| delta_J | 0.45 |
| K | 100.0 |
| T | 0.25 (interval [0, 0.25]) |

Graded quantity: `functionals["call_price"] = e^{-rT} E[(X_T - K)^+]`, gate 1% relative.
Reference (Merton series, 60 terms): **4.3912456892**; tolerance 0.0439.

Exact moments (supporting evidence, exact closure): E[X_T] = X_0 e^{rT} = 101.25784515406345,
Var[X_T] = 147.9467175829664.

## Numerical Scheme

- **Method**: Euler-Maruyama for the continuous part; jumps applied multiplicatively at the end of the step containing each jump time

      X_{n+1}^- = X_n * (1 + mu*dt + sigma*dW_n)
      X_{n+1}   = X_{n+1}^- * prod_{jumps j with t_j in step n} exp(Z_j)

- **dt**: 0.01 (the contract step; Nt = max(1, round(T/dt)) = 25, then dt = T/Nt). Use the `dt` given; do not hardcode.
- **num_paths**: 400000 (graded); the harness also calls with 100000
- **seed**: 42
- **T**: 0.25
- **Milstein correction**: not applied (this is the EM plan)
- **Expected strong order**: 0.5
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (exact closure, also as `moment_ode`) for mean/variance; the price is gated by the martingale invariant on `e^{-rT}(X - K)^+` against the Merton-series value 4.3912456892. Dynkin uses only `X`, `X**2`.

## Implementation Notes

1. **Time-stepping is mandatory.** Step the diffusion at the given dt. Do not sample the terminal law and do not use a log-exact GBM step (one-shot or per step) — the brief forbids exact sampling. X is stepped with the supplied increments, so declare no `exact_sampling_components`.

2. **dW hook.** Signature `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.
   If `dW` is given, use it exactly with `Nt = dW.shape[1]`, `dt = T/Nt`, and draw no Brownian randomness of your own. If `dW is None`, draw `dW = sqrt(dt) * np.random.default_rng(seed).standard_normal((num_paths, Nt))` as one block. Accumulate `observables` path integrals by the trapezoid rule (template in sde_manual.md).

3. **Jumps must be CRN-coupled across the dt ladder.** Draw them in continuous time from a **separate** stream that does not depend on Nt or on whether dW was supplied, e.g. `rng_j = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])` (or `default_rng([seed, 1])`):
   - `n_jumps = rng_j.poisson(lam*T, size=num_paths)`
   - `M = n_jumps.max()` (0 is possible; handle it); `times = rng_j.uniform(0, T, size=(num_paths, M))`, `Z = rng_j.normal(mu_J, delta_J, size=(num_paths, M))`; mask out entries `j >= n_jumps[i]`
   - bucket: `k = np.minimum((times / dt).astype(int), Nt - 1)`; build a per-step log-jump accumulator `logJ` (num_paths, Nt) with `np.add.at` (masked entries contribute 0) and multiply by `np.exp(logJ[:, n])` after step n. Shapes depend only on num_paths and the seed, never on Nt.
   Per-step Bernoulli/Poisson draws would give every ladder level different jumps and fail the order study on a correct scheme.

4. **Estimator.** Plain Monte Carlo: `P = e^{-rT}(X_T - K)^+`, `call_price = mean(P)`, `functional_se["call_price"] = std(P, ddof=1)/sqrt(num_paths)` (~0.009, 0.2% at 4e5 paths; ~0.017 at 1e5). This plan deliberately carries no variance reduction: it is the baseline the pool's other estimators are measured against, and the spec's own EM cross-check at this dt (4.39805 +- 0.00868) says it should pass the 1% gate, with less margin than a variance-reduced plan.

5. **Positivity.** The EM factor `1 + mu*dt + sigma*dW` goes negative only for a normal draw below about -66 s.d. at dt = 0.01; jumps multiply by exp(Z) > 0. No guard is needed, but a `positivity` gate is declared, so do not clip silently — if a negative ever appears it is a bug.

6. **Return dict**: `terminal_paths` (shape (num_paths,)), `empirical_mean`, `empirical_variance` (ddof=1), `functionals={"call_price": ...}`, `functional_se={"call_price": ...}`, `num_paths`, `dt`, `T`, and `path_integrals` when observables were passed.

7. **Two path counts.** Called again with num_paths=100000, same seed: do not cache or return a constant. The two estimates differ and must agree within sampling noise.

8. **Compensator check.** E[X_T] for this scheme is `X_0 * (1 + mu*dt)**Nt * exp(lam*kappa*T)` (within ~1e-5 relative of X_0 e^{rT}). The martingale gate on e^{-rT} X catches a missing or wrong-signed compensator (it moves E[X_T] by ~1.4%, ~25 s.e.).

9. Numpy + stdlib only; no work at import; seed only through `np.random.default_rng`.

## Results

Implemented in `solver.py`: Euler-Maruyama on the continuous part using the supplied (or block-drawn) `dW`; jumps drawn in continuous time from a separate stream `default_rng([seed, 1])` (Poisson count, uniform times, normal log-sizes; shapes depend only on `num_paths` and `seed`), bucketed into steps and applied multiplicatively at the end of the step. `dW` and `observables` hooks verified.

Run at dt = 0.01, T = 0.25, seed = 42:

| num_paths | empirical_mean (exact 101.257845) | empirical_variance (exact 147.946718) | call_price (ref 4.391246) | functional_se |
|---|---|---|---|---|
| 400000 | 101.273492 | 147.138375 | 4.392745 | 0.008699 |
| 100000 | 101.304899 | 146.990437 | 4.406518 | 0.017438 |

- Mean rel. err 1.5e-4, variance rel. err 5.5e-3 (400k); call_price rel. err 3.4e-4 (400k), 3.5e-3 (100k), both inside the 1% gate.
- The two path counts give different prices that agree within sampling noise.
- Minimum terminal X is 4.38 (positive; no clipping used).
- CRN smoke check (dt = 0.01 vs 0.0025 on one shared Brownian path, same jumps): relative rms pathwise difference 7.0e-4.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 5.464e-03
error_is_estimate: false
observed_order: 0.4933
observed_order_se: 4.919e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 1.537e-03
strong_rel_err_se: 3.862e-06
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 1.695e-03
invariant_worst_headroom: 0.7708
reference_outcome: validated
mean_rel_err: 1.545e-04
variance_rel_err: 5.464e-03
functional_name: call_price
functional_rel_tol: 0.0100
functional_rel_error: 2.130e-03
functional_bias_rel: 1.500e-04
functional_se_rel: 1.980e-03
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 0.0111
moment_bias_actionable: false
order_check: true
mc_se_rel: 6.775e-03
resolved: true
dynkin_z: 0.9292
dynkin_bar: 2.2776
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 2a682c5ba1ee67594c78240273514fedf7b920bb7ea8df503ac16eb4290edd74
solve_time_s: 0.4020
wall_time_s: 9.9400
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, validated against the spec's own generator; `moment_ode` not needed. Certified, Tier A, bound_by rubric)
- mean_rel_err:            1.545e-04 +/- 2.0 x 1.918e-02 absolute (se_mean, on a mean of 101.273 vs exact 101.258), tol 5e-02
- variance_rel_err:        5.464e-03 +/- 2.0 x 0.997 absolute (se_variance, on 147.138 vs exact 147.947), tol 1e-01
- mc_se_rel:               6.775e-03   resolved: true (variance CI width 1.35e-02 relative, against a bar of 5e-02, 400000 paths)
- functional_rel_error:    2.130e-03 against functional_rel_tol 1.0e-02  (bias 1.50e-04 + sampling 1.98e-03 -> limited by sampling, binding functional call_price). Reported price 4.39274 +/- 0.00870 (se) against the Merton-series reference 4.39125; the gated martingale on the discounted payoff drifted 1.50e-03 against a bar of 6.13e-02
- observed_order:          0.4933 +/- 0.0049 (expected 0.5, one-sided below the declared floor; median-based 0.476). Consistent with the 0.5 floor, at the clean EM strong order. Implied strong rel. error at the graded dt: 1.54e-03 +/- 3.9e-06 (graded bound 1.94e-03, gate not declared)
- weak_order:              indeterminate -- the two usable test functions read 0.56 (X) and 0.67 (X^2) with the tanh probe at the noise floor. Reported, not scored
- dynkin:                  ok, z = 0.929 against family-wise bar 2.278 (single seed). `dynkin_replicated: false`: |z - bar| = 1.348 is outside the 0.7 margin, so this plan was not marginal and one seed settled it. Test functions are X and X**2 only (the spec's polynomial-only choice)
- terminal_law:            not declared (spec `terminal_law` is null, a Poisson mixture of lognormals)
- shape:                   skewness -3.043 +/- 0.013, excess kurtosis 16.36 +/- 0.092 (strongly left-skewed and heavy-tailed, as the rare -0.9 log-jumps imply)
- constraints:             martingale on e^{-rT}X: true; martingale on e^{-rT}(X-K)^+ (the absolute price gate): true, drift 1.50e-03 against bar 6.13e-02, 1.61 decades of headroom; positivity: true; finite: true; estimator_stability (non-gate): true, drift 1.70e-03 against 1e-02 (the tightest, 0.77 decades). All 7 declared entries evaluated, none not_reported
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric -- every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved

Skips: `surrogate_ok`, `cross_check_ok`, `terminal_law_ok`, `cross_moment_ok` and `cross_plan_agreement` read `unavailable`. That is expected and costs nothing. Path A has the closed form as its reference, and the spec declares no cross-check, no terminal law and no second component. `provenance_as_expected: true`. The accuracy seed study was not requested (`accuracy_seeds` 0).

Where the error sits: the dt bias on the graded price is 1.5e-04 (0.015%) and the sampling term is 1.98e-03, so only sampling matters. The moment-space dt bias on the variance is 1.1e-03 relative, which is 1.1% of its tolerance and flagged not actionable. Neither term is near its gate. The price error of 0.21% is inside the 1% gate with 4.7x headroom.

Why the order reads at the floor: strong order 0.4933 +/- 0.0049 is a clean Euler-Maruyama reading, so the Brownian increments are being consumed. The jumps are coupled across the ladder, because the CRN ladder would otherwise read an O(1) strong error. That is the failure the spec's note 2 warns about. The scheme declaration is honest: `scheme_family: euler-maruyama`, no `exact_sampling_components`, and the solver steps the supplied `dW`.

Solver-source check: `solver.py` implements what `SOLUTION.md` describes (EM on the continuous part, jumps drawn in continuous time from a separate `default_rng([seed, 1])` stream whose shapes depend only on `num_paths` and `seed`, bucketed into steps). No state clip, no smuggled constant, no terminal-law sampling. The kernel's reported moments agree with the recomputation exactly (worst relative difference 0.0). No `agent_cap` was applied.

### Feedback for solver
- None. The score is 10 and the plan is certified.
- For information only, nothing to act on: this is the pool's deliberately unadorned baseline, and its price sampling term (1.98e-03 relative) is the dominant error. A variance-reduced sibling would narrow that term. The plan itself describes this as intended.
- A limit of this run's evidence, which the solver cannot fix: Dynkin here uses only X and X**2, so by the spec's own note it cannot separate this process from a moment-matched GBM. That case is excluded by the gated absolute price martingale, which this plan passes with 1.61 decades of headroom.

</review>
