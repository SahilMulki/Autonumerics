---
id: 3
plan_slug: drift-implicit-euler
scheme: drift-implicit (backward) Euler-Maruyama in X
scheme_family: implicit
strategy: Step X directly with Euler-Maruyama whose drift is taken implicitly, solving the spec's per-step cubic for its unique positive root, as the plain strong-order-0.5 discretised baseline that preserves positivity by construction.
---

## SDE Reference

Scalar Ito SDE on X > 0 (Ait-Sahalia short-rate model):

    dX = ( a_m1 / X - a_0 + a_1 X - a_2 X^2 ) dt + sigma X^(3/2) dW,     X(0) = X_0

| parameter | value |
|---|---|
| a_m1 | 2.0 |
| a_0 | 3.0 |
| a_1 | 4.0 |
| a_2 | 7.0 |
| sigma | sqrt(2) = 1.4142135623730951 |
| X_0 | 1.0 |
| T | 0.1 (T0 = 0) |

- drift f(X) = a_m1/X - a_0 + a_1*X - a_2*X**2
- diffusion g(X) = sigma*X**1.5
- noise: scalar, multiplicative; stiff (superlinear drift and diffusion, singular repelling drift at 0)

## Numerical Scheme

- **Method**: drift-implicit Euler-Maruyama in the original coordinate:

      c_n     = X_n + g(X_n) dW_n
      X_{n+1} - dt * f(X_{n+1}) = c_n

  i.e. per path the cubic (spec implementation_notes)

      a_2 dt X^3 + (1 - a_1 dt) X^2 + (a_0 dt - c_n) X - a_m1 dt = 0
      (= 7 dt X^3 + (1 - 4 dt) X^2 + (3 dt - c_n) X - 2 dt = 0 at these parameters)

- **dt**: 0.02 (the contract step; `Nt = max(1, round(T/dt))` = 5, then `dt = T/Nt`)
- **num_paths**: 200000
- **seed**: 42 (`np.random.default_rng(seed)`)
- **T**: 0.1
- **Milstein correction**: not applied (this is the Euler-Maruyama baseline)
- **Expected strong order**: 0.5 (spec `expected_strong_order`; scratch CRN study read 0.58, 0.61 over dt = 0.02 -> 0.01 -> 0.005 — pre-asymptotic, above the floor)
- **Expected weak order**: 1.0
- **Reference for scoring**: Kolmogorov solve (`verification.kolmogorov`, backward Kolmogorov surrogate on [0.05, 10], Nx = 8001, Nt = 4000). The formulator's values are mean 0.7488676, variance 0.0493644. Provenance will be `surrogate`.

## Implementation Notes

**Why the implicit step always has one positive root.** Let psi(x) = x - dt*f(x)
= x - dt*a_m1/x + dt*a_0 - dt*a_1*x + dt*a_2*x^2. Then
psi'(x) = 1 - a_1 dt + dt*a_m1/x^2 + 2 dt*a_2*x > 0 whenever a_1 dt < 1 (here 0.08, smaller on
every finer CRN level), psi -> -inf as x -> 0+ and psi -> +inf as x -> inf. So **for every real
c_n — including negative c_n when a large negative dW_n overwhelms X_n — there is exactly one
root in (0, inf).** (Descartes' rule on the cubic agrees: coefficient signs (+, +, ±, -) have
exactly one sign change.) Positivity and finiteness hold for every increment, with no clipping.

- Solve vectorised with **safeguarded Newton** on psi(x) = c_n: initial guess x = X_n, per-path
  bracket [lo, hi] (start e.g. [1e-12, 1e3]; update lo where psi(x) < c_n, hi where psi(x) > c_n),
  bisection fallback wherever the Newton iterate leaves the bracket or is non-finite. psi'(x) is
  >= 1 - a_1 dt > 0. Converge to relative change ~1e-13, cap at ~80 iterations, never leave a
  path unconverged silently. Avoid closed-form Cardano roots (ill-conditioned).
- The explicit noise term uses X_n > 0 (guaranteed by the previous step), so `X_n**1.5` is real.
- **Do not use explicit Euler-Maruyama.** A scratch explicit run at dt = 0.02, 400k paths sent
  37 paths to X <= 0 / NaN and inflated the variance 30%, failing the gated positivity constraint.
- Expected accuracy (scratch run at dt = 0.02, 400k paths): mean +2.0%, variance -0.04% against
  the Kolmogorov reference, inside the 5% / 10% gates. The mean bias is the first-order dt bias
  of an X-coordinate step; the contract fixes dt = 0.02, so do not hardcode a finer step.
- This plan's strong order is 0.5 by design. A measured order near 0 would mean the supplied
  `dW` is not being consumed; one near 1 would mean a correction term crept in.

**Contract and hooks** (from problem.md and the project manual):

- Signature `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None) -> dict`.
  Graded once at `solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)`.
- If `dW` is None: `Nt = max(1, round(T/dt))`, `dt = T/Nt`,
  `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))` with `rng = np.random.default_rng(seed)`.
  If `dW` is supplied: use it exactly, take `Nt = dW.shape[1]`, `dt = T/Nt`, draw no randomness.
- `observables`: accumulate `int_0^T phi(X_s) ds` per path by the trapezoid rule, return as
  `path_integrals`. Dynkin test functions are X, X**2, tanh(X).
- Return `terminal_paths` (shape `(num_paths,)`), `empirical_mean`, `empirical_variance`
  (`ddof=1`), plus `num_paths`, `dt`, `T`.
- numpy + standard library only; no work at import time outside `if __name__ == "__main__"`.

**Constraints the harness gates** (spec `verification.constraints`): every terminal X finite and
X > 0 strictly. Assert both in the `__main__` self-check.

**Sampling noise at the graded size.** At 200k paths the relative standard error is about 0.09%
on the mean and about 0.9% on the variance.

**Known evaluator gap** (spec `verification.kolmogorov.note`): the kernel's 1.5x truncation
guard widens the lower bound below 0 and returns `truncation_shift: [nan, nan]` while reporting
`surrogate_ok: true`. That is the documented gap, not a solver defect.

## Results

Run: `solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)` (Nt = 5).

- Empirical mean: 0.763564 (Kolmogorov reference 0.7488676, relative error +1.96%, inside the 5% gate)
- Empirical variance: 0.049104 (reference 0.0493644, relative error -0.53%, inside the 10% gate)
- All terminal states finite and strictly positive (min X = 0.1482).
- `dW` and `observables` hooks confirmed working (dW of 10 steps gives dt = 0.01; path integral shape (1000,)).

Implementation: safeguarded Newton with a bisection fallback on psi(x) = x - dt f(x) = c_n, bracketed in [1e-12, max(1e3, 2|c|+1)], tolerance 1e-13 relative, raising if 100 iterations do not converge.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: surrogate
estimated_rel_error: 0.0196
error_is_estimate: true
observed_order: 0.5120
observed_order_se: 0.0127
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.1084
strong_rel_err_se: 7.765e-04
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: implicit
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 7.730e-04
invariant_worst_headroom: 1.1118
mean_rel_err: 0.0196
variance_rel_err: 5.270e-03
moment_bias_binding: mean
moment_bias_frac_tol: 0.3978
moment_bias_actionable: true
order_check: true
mc_se_rel: 4.668e-03
resolved: true
dynkin_z: 0.4736
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 6a054903bd06c980464a41ca388c4aa42fbac74f6022dbd06f990697370d3975
solve_time_s: 0.9860
wall_time_s: 10.4300
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              surrogate  (reference route: kolmogorov; moment_ode attempted and did not close)
- mean_rel_err:            0.0196 +/- 2.0 x 4.96e-04 (se, absolute; reference 0.74887, empirical 0.76356); gate 0.05
- variance_rel_err:        5.27e-03 +/- 2.0 x 2.29e-04 (se, absolute; reference 0.049364, empirical 0.049104); gate 0.10
- mc_se_rel:               4.67e-03   resolved: true (CI width 0.0093 vs bar 0.05)
- functional_rel_error:    not applicable (spec declares no gated functional)
- observed_order:          0.512 +/- 0.013 (expected 0.5, one-sided below the declared floor); median-based 0.556
- weak_order:              0.904 (x), 0.898 (x^2), 0.917 (tanh), expected 1.0, in band
- dynkin:                  ok; z = 0.47 against family-wise bar 2.43 (X, X^2, tanh: 0.09, 0.09, 0.47), extrapolation orders 0.91-0.96 measured. Not replicated because the plan was not marginal (|z - bar| = 1.96, outside the 0.7 margin)
- terminal_law:            not declared
- shape:                   skewness 1.179 +/- 0.012, excess kurtosis 2.357 +/- 0.086
- constraints:             finite ok, positivity ok (gated, headroom 6 decades each), estimator_stability ok (drift 7.7e-04 vs bar 0.01)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: a surrogate reference passed its trust guard and the moments match it (Tier A')

Skips: cross_plan_agreement is `unavailable` (stored comparisons are stale because sibling solvers changed; the stale entries with plans 1 and 2 had agreed). functionals_ok and cross_check_ok are `unavailable` because none is declared. The 10 is not capped.

Reference caveat: the kernel's truncation guard returned `truncation_shift [nan, nan]` while reporting surrogate_ok true. It widened the declared bounds to [-2.44, 12.49], which crosses the singular drift at 0, so the 1.5x guard did not really run on this problem. The spec's `kolmogorov.note` records this as a known kernel gap. The truncation insensitivity rests on the formulator's own b = 10, 15, 20 study (variance moves 4.6e-6 relative), plus an independent Heun-in-Z cross-check that agrees within one standard error. That is a reference-trust gap for the kernel and formulator, not a solver defect.

Bias split: the mean's discretisation bias is real. The Richardson-extrapolated mean is 0.7483 against the graded 0.7631, a shift of 1.99% (33 standard errors), which is 0.40 of the mean tolerance. It is first-order in dt (weak order about 0.9) and is the binding moment. The variance bias is 0.12 of its tolerance and within noise. Both are inside the gates.

### Feedback for solver
- None required. The solver is correct and consumes the supplied `dW` (strong order 0.512 +/- 0.013 against the declared 0.5), keeps every state strictly positive with no clipping, and `reported_moments_agree` holds exactly.
- Optional, not scored: the mean carries a +1.96% first-order dt bias, about 40% of its 5% gate. The `moment_bias_actionable` flag is true, so if a tighter margin were wanted at this fixed contract dt, a Z = X^(-1/2) additive-noise transform with a Heun-type step carries less bias. The spec's cross-check reads mean 0.74914 at dt = 2.5e-4, so a finer dt alone also works. The contract fixes dt = 0.02, so this is a note and not a request.
