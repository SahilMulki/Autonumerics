---
id: 1
plan_slug: logit-strang-heun
scheme: strang-logit-heun
scheme_family: strang-splitting
strategy: Transform to the logit coordinate Y = log(I/(N-I)) (noise becomes additive, boundaries go to +-infinity), then Strang-split the exact logistic drift flow around a stochastic-Heun step of the bounded Ito-correction drift plus additive noise.
---

## SDE Reference

Scalar Ito SDE on (0, N):

    dI = I [ (beta N - mu - gamma) - beta I ] dt + sigma I (N - I) dW,   I(0) = 90

| parameter | value |
|---|---|
| N | 100 |
| beta | 0.5 |
| mu | 20 |
| gamma | 25 |
| sigma | 0.03 |
| I(0) = X_0 | 90 |
| T | 0.5 |

Derived: a = beta N - mu - gamma = 5, so f(I) = I (5 - 0.5 I); g(I) = 0.03 I (100 - I); g'(I) = 0.03 (100 - 2I).
Deterministic equilibrium I* = 10. Graded call: `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)`.

## Numerical Scheme

- **Method**: Lamperti/logit transform, then Strang splitting (exact drift flow, half step / Heun noise step / exact drift flow, half step).
- **dt**: 0.02 (use the `dt` given; Nt = max(1, round(T/dt)) = 25, dt = T/Nt)
- **num_paths**: 200000
- **seed**: 42
- **T**: 0.5
- **Milstein correction**: not needed — the noise is additive in Y (g_Y = sigma N = 3, g_Y' = 0), so Milstein coincides with Euler/Heun in this coordinate.
- **Expected strong order**: 1.0 (additive noise in Y, smooth back-map I = N/(1+e^{-Y}); the spec's floor for this family is the 0.5 default, which is one-sided)
- **Expected weak order**: 1.0 nominal; measured on the non-hardened twin of this problem the mean bias at dt = 0.02 was already at its floor (~+0.05%), i.e. effectively second order in dt.
- **Reference for scoring**: Kolmogorov solve (`verification.kolmogorov`: bounds [-25, 125], payoffs x and x**2, Nx 6001, Nt 4000). No closed-form moments.

### The transformed equation

With Y = log(I/(N - I)), I = N / (1 + exp(-Y)), Ito's formula gives

    dY = [ a + (a - beta N) e^Y ] dt + 0.5 sigma^2 N^2 tanh(Y/2) dt + sigma N dW
       = [ 5 - 45 e^Y ] dt + 4.5 tanh(Y/2) dt + 3 dW

(the first bracket is the logistic drift N(a - beta I)/(N - I) written in Y; 2I - N = N tanh(Y/2)).

Split it as

- **A (stiff, exact flow)**: dY/dt = 5 - 45 e^Y. With u = e^{-Y} = (N - I)/I this is du/dt = -5u + 45, so
  the exact flow over time h is

      u(h) = 9 + (u0 - 9) e^{-5h},      Y(h) = -log(u(h))

  (this is the closed-form logistic solution of dI = I(5 - 0.5 I) dt, written in the logit coordinate;
  u stays > 0 for any u0 > 0, so the flow is unconditionally well defined and handles the stiff
  transient from I = 90 — |f'| = 85, dt |f'| = 1.7 — with no stability limit).
- **B (non-stiff, additive noise)**: dY = 4.5 tanh(Y/2) dt + 3 dW, with bounded, globally Lipschitz drift
  b(Y) = 4.5 tanh(Y/2). Advance one full step with stochastic Heun (additive noise, so Heun is
  consistent with Ito):

      Ytil  = Y + b(Y) dt + 3 dW_n
      Y_new = Y + 0.5 (b(Y) + b(Ytil)) dt + 3 dW_n

One step: Y <- A(dt/2); Y <- B(dt, dW_n); Y <- A(dt/2). Initial Y0 = log(90/10) = log 9.
Terminal map: I_T = N / (1 + exp(-Y_T)), evaluated stably (e.g. `N * 0.5 * (1 + tanh(Y/2))`, or
`N * expit(Y)` written with numpy), so I_T lies in [0, N] by construction — no clipping anywhere.

## Implementation Notes

- **Consume the supplied increments.** Signature `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.
  When `dW` (shape `(num_paths, Nt)`, already scaled by sqrt(dt)) is given, take Nt from its shape, set
  dt = T/Nt, use `dW[:, n]` as the one Brownian increment of step n, and draw no randomness of your own.
  Every Brownian increment enters through sub-step B only — this is a pure discretised stepper; no
  component is sampled from a law, so `exact_sampling_components` is deliberately **not** declared.
- When `dW` is None: `rng = np.random.default_rng(seed)`, `dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))`.
- **Observables** (Dynkin check; spec test functions X, X**2, exp(-X/10)): accumulate the trapezoid path
  integral of phi(I) using I at the step endpoints (I = N expit(Y)), and return them under
  `path_integrals`. The phi's are functions of the original state I, not of Y.
- **Domain**: the spec's harness constraints are finite and in [0, 100]. The logit map sends the boundaries
  to +-infinity, so the state cannot leave; do **not** clip (the evaluator scans for clipping and it biases
  the moments). Guard only against overflow in exp: compute u0 = exp(-Y) — Y is O(10) at most here, but
  clamp the exponent argument at ~700 if you want belt-and-braces, and document it.
- **Hazards from the spec**: the stiff initial transient 90 -> 10 (handled exactly by A); the large noise near
  I* = 10 (~5% of exact terminal mass below I = 0.5 — the logit coordinate represents this tail without
  any boundary artefact). Terminal law is right-skewed (skew ~1.67), already resolved at 2e5 paths.
- Return `terminal_paths` (shape (num_paths,), in I, not Y), `empirical_mean`, `empirical_variance` (ddof=1),
  plus `num_paths`, `dt`, `T`. numpy + stdlib only; no work at import.
- Self-check the solver at dt = 0.02, 0.01, 0.005 on a shared Brownian path; the mean and variance should
  barely move between levels (bias already at its floor per the measurement above). Graded gates: mean
  rel. err < 5%, variance rel. err < 10%.

## Results

Graded call `solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)`:

- Empirical mean: 6.625505
- Empirical variance: 39.509713
- Terminal range: [0.003296, 53.07] (inside (0, 100), no clipping)

Reference (formulator's Kolmogorov surrogate, documentation only): mean 6.60172, variance 39.7989. Observed relative differences 0.36% (mean; MC s.e. about 0.2%) and 0.73% (variance), inside the 5% / 10% gates.

CRN self-check on one Brownian path (200000 paths):

| dt | mean | variance |
|---|---|---|
| 0.02 | 6.60070 | 39.5722 |
| 0.01 | 6.60262 | 39.7402 |
| 0.005 | 6.60329 | 39.7843 |

Both hooks (`dW`, `observables`) confirmed working.

## Evaluation

<metrics>
kind: sde
score: 10
certified: true
provenance: surrogate
estimated_rel_error: 7.266e-03
error_is_estimate: true
observed_order: 0.9993
observed_order_se: 0.0157
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0398
strong_rel_err_se: 4.124e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: strang-splitting
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 1.731e-03
invariant_worst_headroom: 0.7618
mean_rel_err: 3.603e-03
variance_rel_err: 7.266e-03
moment_bias_binding: variance
moment_bias_frac_tol: 0.0862
moment_bias_actionable: false
order_check: true
mc_se_rel: 5.030e-03
resolved: true
dynkin_z: 0.3826
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: e46dd19aa509971332c129566754dd75203acd79608a14cb66d3dedac6f30dd6
solve_time_s: 0.4080
wall_time_s: 21.5400
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              surrogate  (reference route: kolmogorov; moment_ode attempted and does not close; truncation shift 9.9e-7 mean / 5.2e-7 variance, guard passed)
- mean_rel_err:            3.60e-03 +/- 2.0 x 2.13e-03 (se_mean 0.01406 on mean 6.6255 against reference 6.60172), tol 5e-2
- variance_rel_err:        7.27e-03 +/- 2.0 x 4.99e-03 (se_var 0.1988 on variance 39.510 against reference 39.7989), tol 1e-1
- mc_se_rel:               5.03e-03   resolved: true (CI width 9.99e-03 against bar 5e-02, 200000 paths)
- functional_rel_error:    not applicable, the spec declares no gated functional (functionals_ok unavailable; no bias/sampling split to report)
- observed_order:          0.999 +/- 0.016 (median-based 1.015; expected_strong_order 0.5 from the spec, one-sided band; the plan's own 1.0 matches). Flagged strong_order_above_band, not a failure: the order is above the floor, which is not a mark against a plan
- weak_order:              indeterminate, at the noise floor (all three weak probes x, x2, tanh not shrinking above noise)
- dynkin:                  ok. Single seed, z = 0.38 (X**2 worst) against family-wise bar 2.43; not replicated because |z - bar| = 2.05 is outside the 0.7 margin, so this plan was not marginal. Extrapolation orders measured 1.96 / 1.93 / 0.89 on X / X**2 / exp(-X/10); four-level ladder
- terminal_law:            not declared (spec has no closed-form terminal law)
- shape:                   skewness 1.625 +/- 0.009, excess kurtosis 3.061 +/- 0.052 (spec's own estimates ~1.67 / ~3.3)
- constraints:             finite pass (drift 0), support [0, 100] pass (drift 0, headroom 6.0), estimator_stability pass (0.0017 against bar 0.01, headroom 0.76 decades)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric, a surrogate reference passed its trust guard and the moments match it (Tier A'; D1 counted as a circularity break)

Additional readings, none of which moved the score:
- Graded-step bias: the ladder reads the variance at dt = 0.02 about 0.86% below its Richardson limit (39.228 against 39.569 on the CRN ladder, 3.4 se, flagged real) which is 8.6% of the 10% tolerance, so `moment_bias_actionable: false`. The mean bias is 0.09% (1.8 se, not real). The 0.73% error against the reference is mostly this variance bias plus sampling.
- Strong error at dt0: 3.98% +/- 0.04% relative (one-sided graded bound 5.46%), no `strong_rel_err_max` declared so it is not gated.
- Reported `empirical_mean` / `empirical_variance` agree with the kernel's recomputation exactly (ddof=1 correct).
- No state clip: the kernel's clip scan raised no warning. The logit map keeps the state in [0, N] by construction. Terminal range [0.0033, 53.07], `neg_fraction` 0.
- What Dynkin does not establish: the generator is built from the spec's own drift and diffusion, so a mis-transcribed drift would fool it. Here the plan's A-flow constants (u* = 9, e^{-5h}) and the Ito correction 4.5 tanh(Y/2) re-derive from the spec's a = 5, beta N = 50, sigma N = 3, and the moments independently match the Kolmogorov surrogate, so the equation is corroborated by a separate route.
- Cross-plan agreement unavailable (single plan in the pool). That is not a pass and not a failure.
- `SOLUTION.md` matches `solver.py` (logit coordinate, exact logistic half-flows, stochastic Heun on the additive-noise remainder). `exact_sampling_components` is correctly undeclared, since every increment is consumed through sub-step B and the CRN ladder reads order 1.0. No cap applied.

### Feedback for solver
- None

</review>
