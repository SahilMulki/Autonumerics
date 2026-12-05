---
id: 2
plan_slug: weak-order2-taylor-antithetic
scheme: simplified-order-2-weak-taylor
scheme_family: milstein
strategy: Simplified order-2.0 weak Ito-Taylor step (Milstein plus the dt*dW and dt^2 terms, double integral approximated by dW*dt/2) on the continuous part at the given dt, continuous-time jumps bucketed into steps from a separate seeded stream, and antithetic pairs on the graded call.
---

## SDE Reference

Scalar Ito jump-diffusion (Merton 1976), compensated drift:

    dX = (r - lam*kappa) X dt + sigma X dW + X dJ,      X(0) = X_0

- J: compound Poisson, intensity `lam`; at each jump X -> X * Y, Y = exp(Z), Z ~ N(mu_J, delta_J**2)
- kappa = E[Y] - 1 = exp(mu_J + delta_J**2/2) - 1 = -0.550109023493067
- continuous drift (code): `(r - lam*(np.exp(mu_J + 0.5*delta_J**2) - 1.0)) * X`, i.e. a(X) = mu * X with mu = r - lam*kappa = 0.1050109023493067
- diffusion (code): `sigma * X`, b'(X) = `sigma`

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

- **Method**: simplified order-2.0 weak Ito-Taylor scheme (Kloeden-Platen 14.2) for the continuous part, with the double integral dZ replaced by dW*dt/2 so that only the supplied increments are consumed. For a = mu*X, b = sigma*X (a'' = b'' = 0) the general step

      X+ = X + a dt + b dW + 1/2 b b' (dW^2 - dt) + 1/2 (a'b + a b') dW dt + 1/2 a a' dt^2

  reduces to

      X_{n+1}^- = X_n * (1 + mu*dt + sigma*dW_n + 0.5*sigma**2*(dW_n**2 - dt) + mu*sigma*dW_n*dt + 0.5*mu**2*dt**2)
      X_{n+1}   = X_{n+1}^- * prod_{jumps j with t_j in step n} exp(Z_j)

  It is the Milstein step plus two higher-order terms, so it is graded in the Milstein family (strong order 1.0) while lifting the weak order of the diffusion part to 2.
- **dt**: 0.01 (the contract step; Nt = max(1, round(T/dt)) = 25, then dt = T/Nt). Use the `dt` given; do not hardcode.
- **num_paths**: 400000 (graded); the harness also calls with 100000
- **seed**: 42
- **T**: 0.25
- **Milstein correction**: `0.5 * sigma**2 * X_n * (dW**2 - dt)` (contained in the step above); jumps need no correction
- **Expected strong order**: 1.0 (spec `expected_strong_order_milstein`; the dZ ~ dW dt/2 substitution keeps it at 1.0, not 1.5)
- **Expected weak order**: 2.0 for the diffusion part (the spec's declared `expected_weak_order` is 1.0, which this meets; the jump part adds no discretisation error because the jump map commutes with the linear flow)
- **Reference for scoring**: analytic moments (exact closure, also as `moment_ode`) for mean/variance; the price is gated by the martingale invariant on `e^{-rT}(X - K)^+` against the Merton-series value 4.3912456892. Dynkin uses only `X`, `X**2`.

## Implementation Notes

1. **Time-stepping is mandatory.** Step the diffusion at the given dt with the formula above. Do not sample the terminal law and do not use a log-exact GBM step (one-shot or per step) — the brief forbids exact sampling. X is stepped with the supplied increments, so declare no `exact_sampling_components`.

2. **dW hook.** Signature `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None)`.
   If `dW` is given, use it exactly with `Nt = dW.shape[1]`, `dt = T/Nt`, draw no Brownian randomness of your own, and **do not antithetise** (the evaluator's paths are the paths). If `dW is None`, draw `G = np.random.default_rng(seed).standard_normal((num_paths//2 + num_paths%2, Nt))` in one block and set `dW = sqrt(dt) * concatenate([G, -G])[:num_paths]` (antithetic pairs; rows i and i+half are partners). Accumulate `observables` path integrals by the trapezoid rule (template in sde_manual.md).

3. **Jumps must be CRN-coupled across the dt ladder.** Draw them in continuous time from a **separate** stream that does not depend on Nt or on whether dW was supplied, e.g. `rng_j = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])` (or `default_rng([seed, 1])`):
   - `n_jumps = rng_j.poisson(lam*T, size=num_paths)`
   - `M = n_jumps.max()` (0 is possible; handle it); `times = rng_j.uniform(0, T, size=(num_paths, M))`, `Z = rng_j.normal(mu_J, delta_J, size=(num_paths, M))`; mask out entries `j >= n_jumps[i]`
   - bucket: `k = np.minimum((times / dt).astype(int), Nt - 1)`; build a per-step log-jump accumulator `logJ` (num_paths, Nt) with `np.add.at` (masked entries contribute 0) and multiply by `np.exp(logJ[:, n])` after step n.
   The jumps are drawn **independently** for every path (not antithetised) and identically in both branches; shapes depend only on num_paths and the seed, never on Nt. Per-step Bernoulli/Poisson draws would give every ladder level different jumps and fail the order study on a correct scheme.

4. **Antithetic estimator (variance-reduction axis of this plan).** In the no-dW branch, compute the discounted payoff `P_i = e^{-rT}(X_T,i - K)^+`, form pair averages `Pbar_k = (P_k + P_{k+half})/2`, report `call_price = mean(P)` and `functional_se["call_price"] = std(Pbar, ddof=1)/sqrt(num_pairs)` — the pair-average s.e., not the iid formula, which would overstate the error (or understate it, were the pairs ever positively correlated). Expect a modest reduction: the call is monotone in the Brownian sum, so pairs are negatively correlated, but the large rare jumps are shared-independent noise that antithetic Brownian draws do not touch. In the dW branch report the plain iid s.e.
   `terminal_paths` returns all num_paths paths (the antithetic set). The kernel's moment and price checks treat them as iid, which only makes its confidence intervals conservative.

5. **Positivity is structural.** The step factor is a quadratic in dW with discriminant `sigma^2*(sigma^2*dt - 1) < 0`, so it is strictly positive for every dW; jumps multiply by exp(Z) > 0. No guard needed.

6. **Return dict**: `terminal_paths` (shape (num_paths,)), `empirical_mean`, `empirical_variance` (ddof=1), `functionals={"call_price": ...}`, `functional_se={"call_price": ...}`, `num_paths`, `dt`, `T`, and `path_integrals` when observables were passed.

7. **Two path counts.** Called again with num_paths=100000, same seed: do not cache or return a constant. The 1e5 run draws a 5e4-row block from the same seed; its estimate differs from the 4e5 one and must agree within sampling noise.

8. **Discrete mean (for self-checking).** E[X_T] for this scheme is `X_0 * (1 + mu*dt + 0.5*mu**2*dt**2)**Nt * exp(lam*kappa*T)`, within ~1e-7 relative of X_0 e^{rT}. A run whose mean sits more than ~3 s.e. from it has a bug in the step or the compensator. The dt-bias of the call price is well below the 1% gate already for first-order schemes at Nt = 25; the payoff kink at K = X_0 is what limits the weak-order gain, so do not expect the order-2 behaviour to show on the call itself at MC resolution.

9. Numpy + stdlib only; no work at import; seed only through `np.random.default_rng`.

## Results

Run: `solve_sde(num_paths, dt=0.01, T=0.25, seed=42)` (Nt = 25), antithetic pairs, jumps from `default_rng([seed, 1])`.

| num_paths | empirical_mean (exact 101.257845) | empirical_variance (exact 147.946718) | call_price (ref 4.3912456892) | functional_se |
|---|---|---|---|---|
| 400000 | 101.272718 | 147.310243 | 4.396928 (+0.129%) | 0.005485 |
| 100000 | 101.279882 | 146.379050 | 4.383637 (-0.173%) | 0.010914 |

- Both call prices are inside the 1% gate (0.0439) and differ from each other by 0.0133, within the sampling noise the two counts imply (~1.2 s.e. of the difference).
- Antithetic s.e. at 4e5 paths is 0.005485 against 0.008721 for the iid formula on the same paths (about 37% lower), as expected for a modest reduction.
- `dW` hook: given an explicit `(1000, 25)` array, `dt` returns 0.01 and no Brownian randomness is drawn. Observables hook: `path_integrals["x"]` has shape `(1000,)`.
- Jump CRN check: total log-jump per path is bit-identical between Nt = 25 and Nt = 50 (max difference 0.0).

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 4.302e-03
error_is_estimate: false
observed_order: 0.9730
observed_order_se: 5.100e-03
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 9.180e-06
strong_rel_err_se: 2.595e-08
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 5.682e-03
invariant_worst_headroom: 0.7847
reference_outcome: validated
mean_rel_err: 1.469e-04
variance_rel_err: 4.302e-03
functional_name: call_price
functional_rel_tol: 0.0100
functional_rel_error: 1.247e-03
functional_bias_rel: 1.519e-08
functional_se_rel: 1.247e-03
functional_limited_by: sampling
order_check: true
mc_se_rel: 6.758e-03
resolved: true
dynkin_z: 0.8988
dynkin_bar: 2.2776
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 9df3cdbc05df178305366ac86fa5f5460ac9dcdcbc15f06219bd871f78022eb0
solve_time_s: 0.4460
wall_time_s: 10.8800
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

Certified, Path A, bound by the rubric (every checked moment within tolerance of the exact moments, MC-resolved, Dynkin clean, order check clean). Source matches the plan: `solver.py` implements the simplified order-2.0 weak Ito-Taylor step it describes (`c0 + c1*w + c2*w^2` is the stated factor), consumes the supplied `dW` exactly, draws jumps from a separate stream whose shapes do not depend on `Nt`, and returns the functional from the same terminal paths. No cap applied.

### Numerical Accuracy
- provenance:              analytic  (route: analytic_moments, reference_outcome validated; the spec's moment_ode carries the same numbers, and `surrogate_ok` is `unavailable` only because Path A does not need a surrogate)
- mean_rel_err:            1.47e-04 +/- 2.0 x 1.9e-02 absolute (se_mean 0.01919 on 101.2727 vs exact 101.25785; tolerance 5%). Pass.
- variance_rel_err:        4.30e-03 +/- 2.0 x 0.996 absolute (se_variance 0.9956 on 147.310 vs exact 147.947; tolerance 10%). Pass.
- mc_se_rel:               6.76e-03   resolved: true (CI half-width 1.35% against a 5% bar, at 400000 paths)
- functional_rel_error:    1.25e-03 against functional_rel_tol 1.0e-02  (bias 1.5e-08 + sampling 1.25e-03 -> limited by sampling, binding functional call_price). Kernel call_price at 400000 paths is 4.39693 against the Merton-series 4.39125 (+0.13%), well inside the 0.0439 gate; the solver's own antithetic s.e. (0.00549) agrees with the kernel's `functional_se_rel`. The 1e5-path ladder value is 4.40363. The dt bias is nil here (1.5e-08), so more paths is the only lever left, and the plan is already 8x inside its gate.
- observed_order:          0.973 +/- 0.0051 (expected 1.0 strong, one-sided below the declared floor). Pathwise ladder is clean: s0 = 4.56e-04, s1 = 2.32e-04, median-based order 0.936. Strong rel. error at dt0 is 9.18e-06 +/- 2.6e-08, with the reverse-triangle bound 1.20e-05; no `strong_rel_err_max` is declared, so this is reported and not gated. Jumps are CRN-coupled, so the order study measures the diffusion scheme as intended.
- weak_order:              indeterminate (at the noise floor). All three test functions (x, x^2, tanh) read as noise-floor or not shrinking, so `weak_ok` holds by the `None` forgiveness. The plan's weak-order-2 claim is therefore not demonstrated by the kernel. This costs nothing: the spec declares weak order 1, and the graded moments carry essentially no dt bias (mean 6.4e-08, variance 6.6e-07 of the value, both below 1e-5 of their tolerance).
- dynkin:                  ok, z = 0.899 / 0.895 on X and X^2 against a family-wise bar of 2.28. One seed only: `dynkin_replicated: false`, because |z - bar| = 1.379 is outside the 0.7 margin, so the verdict was not marginal and one seed settled it. The extrapolation order was assumed 1, because the residual differences change sign and the finer one is inside its own noise; that is a property of an essentially bias-free linear problem, not of the solver. What it does not establish: the generator is the spec's declared effective one, exact on span{1, x, x^2} only, so Dynkin here cannot separate this process from a moment-matched GBM. The gated price invariant does that (below).
- terminal_law:            not declared (the Poisson mixture of lognormals is not an implemented law)
- shape:                   skewness -3.034 +/- 0.012, excess kurtosis 16.27 +/- 0.087 (heavy left tail from the rare large downward jumps; context only, nothing is gated on it)
- constraints:             martingale (gate): pass, drift 5.68e-03 against bar 6.14e-02, headroom 1.03 decades; this is the gated price invariant on e^{-rT}(X-K)^+ against 4.3912456892 and it is what excludes the moment-matched imposter (5.389). positivity (gate): pass; finite (gate): pass; estimator_stability (non-gate): pass, drift 1.64e-03 against 1.0e-02, which is the worst headroom at 0.78 decades. `invariants_ok` true.
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric -- every checked moment is within tolerance of the exact moments, and the estimates are MC-resolved

Skips, named: `surrogate_ok` unavailable (Path A, not needed), `cross_plan_agreement` unavailable (no sibling comparison produced), `cross_check_ok` unavailable (the spec declares no ordering between functionals), `terminal_law_ok` unavailable (none declared), `stability_ok` unavailable (not a stability problem), `accuracy_seed_study` not run (`accuracy_seeds` is 0). None of these counts for or against the plan.

Two notes on the antithetic estimator, neither a defect. The kernel treats `terminal_paths` as iid, so its moment confidence intervals are conservative for the antithetic set. The solver's pair-average `functional_se` is the honest one and matches the kernel's functional sampling term.

### Feedback for solver
- None

</review>
