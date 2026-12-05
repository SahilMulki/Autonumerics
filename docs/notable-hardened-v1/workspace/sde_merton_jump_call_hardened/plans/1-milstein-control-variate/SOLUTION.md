---
id: 1
plan_slug: milstein-control-variate
scheme: milstein
scheme_family: milstein
strategy: Scalar Milstein on the continuous part at the given dt, continuous-time compound-Poisson jumps bucketed into their steps from a separate seeded stream, and the call price reported with a control variate on the discounted terminal state (whose mean is known exactly for the discrete scheme).
---

## SDE Reference

Scalar Ito jump-diffusion (Merton 1976), compensated drift:

    dX = (r - lam*kappa) X dt + sigma X dW + X dJ,      X(0) = X_0

- J: compound Poisson, intensity `lam`; at each jump X -> X * Y, Y = exp(Z), Z ~ N(mu_J, delta_J**2)
- kappa = E[Y] - 1 = exp(mu_J + delta_J**2/2) - 1 = -0.550109023493067
- continuous drift (code): `(r - lam*(np.exp(mu_J + 0.5*delta_J**2) - 1.0)) * X`, i.e. mu * X with mu = r - lam*kappa = 0.1050109023493067
- diffusion (code): `sigma * X`, dg/dX = `sigma`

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

- **Method**: Milstein (scalar, multiplicative noise) for the continuous part; jumps applied multiplicatively at the end of the step that contains each jump time
- **dt**: 0.01 (the contract step; Nt = max(1, round(T/dt)) = 25, then dt = T/Nt). Use the `dt` given; do not hardcode.
- **num_paths**: 400000 (graded); the harness also calls with 100000
- **seed**: 42
- **T**: 0.25
- **Milstein correction**: `0.5 * sigma**2 * X_n * (dW**2 - dt)` — diffusion part only; the jump is multiplicative and needs no correction. Step:

      X_{n+1}^- = X_n * (1 + mu*dt + sigma*dW_n + 0.5*sigma**2*(dW_n**2 - dt))
      X_{n+1}   = X_{n+1}^- * prod_{jumps j with t_j in step n} exp(Z_j)

- **Expected strong order**: 1.0 (spec `expected_strong_order_milstein`)
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (exact closure, also as `moment_ode`) for mean/variance; the price is gated by the martingale invariant on `e^{-rT}(X - K)^+` against the Merton-series value 4.3912456892. Dynkin uses only `X`, `X**2`.

## Implementation Notes

1. **Time-stepping is mandatory.** Step the diffusion at the given dt. Do not sample the terminal law, do not use a one-shot (or per-step) log-exact GBM step — the brief forbids exact sampling, and this plan is graded as a Milstein scheme. Hence no `exact_sampling_components`: X is stepped with the supplied increments.

2. **dW hook.** Signature `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.
   If `dW` is given, use it exactly with `Nt = dW.shape[1]`, `dt = T/Nt`, and draw no Brownian randomness of your own. If `dW is None`, draw `dW = sqrt(dt) * np.random.default_rng(seed).standard_normal((num_paths, Nt))` as one block. Accumulate `observables` path integrals by the trapezoid rule (template in sde_manual.md).

3. **Jumps must be CRN-coupled across the dt ladder.** Draw them in continuous time from a **separate** stream that does not depend on Nt or on whether dW was supplied, e.g. `rng_j = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])` (or `default_rng([seed, 1])`):
   - `n_jumps = rng_j.poisson(lam*T, size=num_paths)`
   - `M = n_jumps.max()` (0 is possible; handle it); `times = rng_j.uniform(0, T, size=(num_paths, M))`, `Z = rng_j.normal(mu_J, delta_J, size=(num_paths, M))`; mask out entries `j >= n_jumps[i]`
   - bucket: `k = np.minimum((times / dt).astype(int), Nt - 1)`; build a per-step log-jump accumulator `logJ` of shape (num_paths, Nt) with `np.add.at` (masked entries contribute 0), and multiply by `np.exp(logJ[:, n])` after step n. Shapes depend only on num_paths and the seed, never on Nt.
   Per-step Bernoulli/Poisson draws would give every ladder level different jumps and fail the order study on a correct scheme. E[#jumps per path] = 0.025, so the max count is small; memory is not an issue.

4. **Control variate (the variance-reduction axis of this plan).** Payoff `P = e^{-rT}(X_T - K)^+`; control `C = X_T`. Use the **discrete-scheme exact mean** of the control, not the continuous one, so the control introduces no bias of its own:

       E[C] = X_0 * (1 + mu*dt)**Nt * exp(lam*kappa*T)

   (the Milstein factor has mean `1 + mu*dt` because E[dW^2 - dt] = 0; the continuous-time compound Poisson gives E[prod Y] = exp(lam*T*kappa)). It differs from X_0 e^{rT} by ~1e-5 relative, so either would pass, but the discrete one is the correct choice. Estimator:
   `beta = cov(P, C)/var(C)`, `call_price = mean(P) - beta*(mean(C) - E[C])`, and report
   `functional_se["call_price"] = std(P - beta*C, ddof=1)/sqrt(num_paths)`. Expect a variance reduction factor of several (the call is strongly correlated with X_T near the money); the raw MC s.e. at 4e5 paths is ~0.009 (0.2%).
   The `terminal_paths` returned are the **raw** paths — the kernel's price gate computes the plain mean of the discounted payoff from them — and the CV-adjusted value goes in `functionals`. Both must sit inside 1%; they will differ by about one raw s.e.

5. **Positivity is structural.** The Milstein factor `1 + mu*dt + sigma*dW + 0.5*sigma^2*(dW^2 - dt)` is a quadratic in dW with negative discriminant `sigma^2*(-1 - 2*mu*dt + sigma^2*dt) < 0`, so it is strictly positive for every dW; jumps multiply by exp(Z) > 0. No guard needed.

6. **Return dict**: `terminal_paths` (shape (num_paths,)), `empirical_mean`, `empirical_variance` (ddof=1), `functionals={"call_price": ...}`, `functional_se={"call_price": ...}`, `num_paths`, `dt`, `T`, and `path_integrals` when observables were passed.

7. **Two path counts.** Called again with num_paths=100000, same seed: do not cache or return a constant. With the block draw, the 1e5 run uses the first 1e5 rows of the same normals; the two estimates differ and agree within sampling noise, which is what is checked.

8. **Weak bias expectation.** At Nt = 25 the dt-bias of the call price is far below the 1% gate (the spec's own EM cross-check at this dt gave 4.39805 +- 0.00868); this plan's accuracy is sampling-limited, which is why the control variate is the lever. The payoff kink at K = X_0 makes CRN differences of the functional noisier than of smooth phi; the strong-order measurement is pathwise and unaffected.

9. Numpy + stdlib only; no work at import; seed only through `np.random.default_rng`.

## Results

`solver.py` run at `num_paths=400000, dt=0.01, T=0.25, seed=42` (Nt = 25, Milstein on the continuous part,
continuous-time jumps from a separate `SeedSequence(seed).spawn(1)` stream bucketed into steps, control
variate on X_T with the discrete-scheme mean):

| quantity | value | reference |
|---|---|---|
| empirical_mean | 101.270828 | 101.257845 (exact) |
| empirical_variance (ddof=1) | 146.943006 | 147.946718 (exact) |
| call_price (control variate) | 4.383051 +- 0.006466 | 4.3912456892 (tol 0.0439) |
| call_price (raw mean of discounted payoff) | 4.387404 +- 0.008688 | 4.3912456892 |

At `num_paths=100000`, same seed: call_price 4.392024 +- 0.012956 (differs from the 4e5 run and agrees within
sampling noise). The control variate cut the standard error from 0.00869 to 0.00647 (variance ratio about 1.8x).
The `dW` hook (Nt taken from `dW.shape[1]`, dt = T/Nt) and the `observables` hook (`path_integrals` shape
`(num_paths,)`) both ran cleanly. No `exact_sampling_components` declared: X is stepped with the supplied increments.

## Evaluation

Kernel path A (analytic moments), run at 400000 paths, dt = 0.01, T = 0.25, seed 42. Full output: `evaluation.json`.

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 6.784e-03
error_is_estimate: false
observed_order: 0.9970
observed_order_se: 1.155e-03
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 6.450e-05
strong_rel_err_se: 1.647e-07
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 3.842e-03
invariant_worst_headroom: 0.6960
reference_outcome: validated
mean_rel_err: 1.282e-04
variance_rel_err: 6.784e-03
functional_name: call_price
functional_rel_tol: 0.0100
functional_rel_error: 1.691e-03
functional_bias_rel: 2.153e-04
functional_se_rel: 1.475e-03
functional_limited_by: sampling
moment_bias_binding: variance
moment_bias_frac_tol: 8.614e-03
moment_bias_actionable: false
order_check: true
mc_se_rel: 6.792e-03
resolved: true
dynkin_z: 0.6978
dynkin_bar: 2.2776
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 7b8641dac647371d290ab326d80ac6348a6d44baed7d9960e8e51ce783f240db
solve_time_s: 0.2850
wall_time_s: 9.2800
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, `reference_outcome: validated`; the `moment_ode` surrogate was not needed, `surrogate_ok: unavailable`)
- mean_rel_err:            1.28e-04 +/- 2.0 x 1.92e-02 absolute s.e. (empirical 101.2708 vs exact 101.2578; tolerance 5%)
- variance_rel_err:        6.78e-03 +/- 2.0 x 0.998 absolute s.e. (empirical 146.943 vs exact 147.947; tolerance 10%)
- mc_se_rel:               6.79e-03   resolved: true (CI width 1.35e-02 against a bar of 5.0e-02)
- functional_rel_error:    1.69e-03 against functional_rel_tol 1.0e-02  (bias 2.15e-04 + sampling 1.475e-03 -> limited by sampling, binding functional call_price). The reported CV price is 4.38305 +/- 0.00647 against the Merton-series 4.39125, which is 0.19% low and 1.3 s.e. low
- observed_order:          0.9970 +/- 0.0012 strong (expected 1.0, one-sided below the declared floor; median-based reading 0.9944)
- weak_order:              0.9995 (E[X] 0.9998, E[X^2] 0.9993). The tanh test function was at the noise floor and excluded, which is correct and not a finding
- dynkin:                  ok, z = 0.70 (X) and 0.56 (X^2) against a family-wise bar of 2.28, one seed. Not marginal (|z - bar| = 1.58 is outside the 0.7 margin), so no replication was needed
- terminal_law:            not declared (the Poisson mixture of lognormals is not an implemented law)
- shape:                   skewness -3.065 +/- 0.012, excess kurtosis 16.45 +/- 0.088 (strongly left-skewed and heavy-tailed, as the rare large downward jump implies)
- constraints:             martingale on e^{-rT}X: pass; martingale on the discounted payoff (the absolute price gate against 4.3912456892): pass, drift 3.84e-03 against bar 6.13e-02, 1.20 decades of headroom; positivity: pass; finite: pass; estimator_stability (non-gate): pass, worst headroom 0.696 decades
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments and the estimates are MC-resolved. Tier A, no cap

Skips: none of `not_run`, `not_reported` or `unresolved` applied. `surrogate_ok`, `cross_check_ok` and `cross_plan_agreement` are `unavailable`, which is expected. The analytic route was sufficient, no cross-check statement is declared, and no sibling plan was run.

### Reading the result
- The Milstein claim holds. The CRN ladder reads strong order 0.9970 +/- 0.0012 on a design order of 1.0, with clean factor-of-two pathwise differences (ratio 2.00 and 2.00). The plan consumes the supplied `dW` exactly, takes `Nt = dW.shape[1]` and draws its jumps from a separate stream whose shapes depend only on `num_paths`. That jump coupling is why the ladder is clean, and it is the part this problem is most likely to break. No `exact_sampling_components` is declared, correctly, since X is stepped with the supplied increments, and `undeclared_exact_sampling` did not fire.
- The strong error at the graded step is 6.4e-05 relative, bounded at 8.2e-05 by the one-sided reverse-triangle bound. It is not gated on this spec (`strong_rel_err_max` is null), so this is context.
- The functional is sampling-limited. The dt bias on call_price is 2.2e-04 relative, about 2% of the 1% gate, and the sampling term is 1.48e-03. More paths or stronger variance reduction would only tighten a term that already has 5.9x headroom, so this plan has no accuracy action left.
- The control variate is working and honest. Its mean is the discrete-scheme mean `(1 + mu*dt)^Nt * exp(lam*kappa*T)`, so it adds no bias, and the returned `terminal_paths` are the raw ones, so the kernel's price gate sees the plain estimator. The raw price from those paths is 4.3874 +/- 0.0087, which is also inside the gate.
- Dynkin is polynomial-only here (X and X^2) by the spec's design. It cannot tell this process from the moment-matched GBM imposter (price 5.389, +23%), and the jump term does not enter the generator it checks. What separates the imposter is the gated martingale on the discounted payoff, which this plan passes with 1.20 decades of headroom. Say what 10 does and does not establish: the jump law (intensity, log-size mean and s.d.) is verified only through that one price gate and the second moment, not through a generator check. A mis-transcribed `mu_J` or `delta_J` would show in the price before it showed in Dynkin.
- Both spec-level caveats on this problem (R14/R27, the two-count consistency test, and R22, the moment-formula wording) are harness-side and not enforced by the kernel. The plan's run at 100000 paths (4.3920 +/- 0.0130) differs from the 400000 run and agrees within sampling noise, so it satisfies them by construction.

### Feedback for solver
- None. No cap was applied: `SOLUTION.md` describes Milstein with a diffusion-only correction and `solver.py` implements exactly that (correction `0.5*SIGMA**2*(dw**2 - dt)` multiplied onto X_n, jumps applied after the step), and there is no lookup or exact-law shortcut.

</review>
