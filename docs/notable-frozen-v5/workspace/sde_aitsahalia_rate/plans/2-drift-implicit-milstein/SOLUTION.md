---
id: 2
plan_slug: drift-implicit-milstein
scheme: drift-implicit (backward) Milstein in X
scheme_family: milstein
strategy: Step X directly with a Milstein scheme whose drift is taken implicitly, so each step solves a monotone equation with exactly one positive root for every Brownian increment, giving strong order 1 with positivity preserved by construction.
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
- diffusion derivative g'(X) = 1.5*sigma*X**0.5
- Milstein correction (spec `milstein_correction`):
  0.5*g(X_n)*g'(X_n)*(dW**2 - dt) = 0.75*sigma**2*X_n**2*(dW**2 - dt) = 1.5*X_n**2*(dW**2 - dt) at sigma = sqrt(2)
- noise: scalar, multiplicative; `milstein_eligible: true`; stiff (superlinear drift and diffusion, singular repelling drift at 0)

## Numerical Scheme

- **Method**: drift-implicit Milstein in the original coordinate:

      c_n     = X_n + g(X_n) dW_n + 0.75 sigma^2 X_n^2 (dW_n^2 - dt)
      X_{n+1} - dt * f(X_{n+1}) = c_n

  i.e. per path the cubic (spec implementation_notes, general form)

      a_2 dt X^3 + (1 - a_1 dt) X^2 + (a_0 dt - c_n) X - a_m1 dt = 0
      (= 7 dt X^3 + (1 - 4 dt) X^2 + (3 dt - c_n) X - 2 dt = 0 at these parameters)

- **dt**: 0.02 (the contract step; `Nt = max(1, round(T/dt))` = 5, then `dt = T/Nt`)
- **num_paths**: 200000
- **seed**: 42 (`np.random.default_rng(seed)`)
- **T**: 0.1
- **Milstein correction**: `0.75 * sigma**2 * X_n**2 * (dW_n**2 - dt)`, evaluated at **X_n** (the previous step), not at X_{n+1}
- **Expected strong order**: 1.0 (spec `expected_strong_order_milstein`; scratch CRN study read 1.02, 1.08 over dt = 0.02 -> 0.01 -> 0.005)
- **Expected weak order**: 1.0
- **Reference for scoring**: Kolmogorov solve (`verification.kolmogorov`, backward Kolmogorov surrogate on [0.05, 10], Nx = 8001, Nt = 4000). The formulator's values are mean 0.7488676, variance 0.0493644. Provenance will be `surrogate`.

## Implementation Notes

**Why the implicit step always has one positive root.** Let psi(x) = x - dt*f(x)
= x - dt*a_m1/x + dt*a_0 - dt*a_1*x + dt*a_2*x^2. Then
psi'(x) = 1 - a_1 dt + dt*a_m1/x^2 + 2 dt*a_2*x > 0 whenever a_1 dt < 1 (here 0.08, and smaller
on every finer CRN level), psi -> -inf as x -> 0+ and psi -> +inf as x -> inf. So **for every
real c_n — including the negative values an aggressive explicit part produces — there is exactly
one root in (0, inf).** (Descartes' rule on the cubic gives the same: coefficient signs
(+, +, ±, -) have exactly one sign change.) Positivity and finiteness hold for every increment,
with no clipping or flooring.

- Solve vectorised with **safeguarded Newton** on psi(x) = c_n: initial guess x = X_n, keep a
  per-path bracket [lo, hi] (e.g. start [1e-12, 1e3]; update lo where psi(x) < c_n, hi where
  psi(x) > c_n), fall back to bisection where the Newton iterate leaves the bracket or is not
  finite. Derivative psi'(x) above is >= 1 - a_1 dt > 0. Converge to relative change ~1e-13,
  cap at ~80 iterations, and never leave a path unconverged silently. Do not use a closed-form
  Cardano root — it is ill-conditioned for c_n far from X_n.
- The explicit part uses X_n > 0 (guaranteed by the previous step), so `X_n**1.5` and
  `X_n**0.5` are real; the spec's `np.maximum(X, 0.0)` guard in the diffusion expression is
  harmless but never active.
- **Do not use explicit Milstein or explicit Euler-Maruyama.** At dt = 0.02 a step from
  X around 3 lands below 0 with probability ~3% (spec implementation_notes); a scratch explicit
  EM run sent 37 of 400k paths to X <= 0 / NaN and inflated the variance 30%, failing the gated
  positivity constraint.
- Expected accuracy (scratch run at dt = 0.02, 400k paths): mean +1.9%, variance +0.6% against
  the Kolmogorov reference — both inside their 5% / 10% gates. The mean bias is first-order dt
  bias of the X-coordinate step; if the evaluator reports the mean as binding, the honest fix is
  the scheme, not hardcoding a smaller dt (the contract fixes dt = 0.02).

**Contract and hooks** (from problem.md and the project manual):

- Signature `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None) -> dict`.
  Graded once at `solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)`.
- If `dW` is None: `Nt = max(1, round(T/dt))`, `dt = T/Nt`,
  `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt))` with `rng = np.random.default_rng(seed)`.
  If `dW` is supplied: use it exactly, take `Nt = dW.shape[1]`, `dt = T/Nt`, draw no randomness.
  The Milstein term uses `dW_n**2 - dt` with that same `dt`.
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

Run: `solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)` (Nt = 5), drift-implicit Milstein with safeguarded Newton/bisection.

- Empirical mean: 0.762629 (reference 0.7488676, relative error +1.84%)
- Empirical variance: 0.049392 (reference 0.0493644, relative error +0.06%)
- All terminal states finite and strictly positive (asserted); `dW` and `observables` hooks confirmed working.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: surrogate
estimated_rel_error: 1.84e-02
error_is_estimate: true
observed_order: 0.924
observed_order_se: 1.21e-02
order_floor: 1.0
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 2.95e-02
strong_rel_err_se: 2.09e-04
strong_rel_err_component: 0
design_order: 1.0
scheme_family: milstein
invariants_ok: true
constraints_ok: true
invariant_max_drift: 7.12e-04
invariant_worst_headroom: 1.15
d1_outcome: clean
operator_validated: true
mean_rel_err: 1.84e-02
variance_rel_err: 5.68e-04
moment_bias_binding: mean
moment_bias_frac_tol: 0.365
moment_bias_actionable: true
mc_se_rel: 6.56e-03
resolved: true
dynkin_z: 0.423
dynkin_bar: 2.428
ci_mult: 2.0
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 9b2bd50bb3f88cb491b72a75b9ec59a8fbecd07a85736f76acef442f5cad5024
solve_time_s: 0.681
wall_time_s: 9.99
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**

### Numerical Accuracy
- provenance:              surrogate  (kolmogorov; moment ODE attempted and did not close; Tier A', trust guard passed, expected provenance reached)
- mean_rel_err:            1.84e-02 +/- 2.0 x 4.97e-04 (SE of the mean); tolerance 5e-02; reference 0.748868, empirical 0.762629
- variance_rel_err:        5.68e-04 +/- 2.0 x 3.24e-04 (SE of the variance); tolerance 1e-01; reference 0.049364, empirical 0.049392
- mc_se_rel:               6.56e-03 (CI width rel 1.31e-02 against bar 5e-02)   resolved: true
- functional_rel_error:    not applicable, the spec declares no gated functional (functionals_ok: unavailable)
- observed_order:          0.924 +/- 0.012 (expected strong order 1.0, one-sided below the declared floor); median-based 0.902
- weak_order:              0.961 (x), 1.011 (x^2), 0.925 (tanh); all within band
- dynkin:                  ok; worst z = 0.423 against family-wise bar 2.428 (X: 0.42, X^2: 0.28, tanh: 0.42); extrapolation order measured 0.91-0.94. Not replicated, because |z - bar| = 2.0 is outside the 0.7 margin, so this plan was not marginal
- terminal_law:            not declared
- shape:                   skewness 1.801 +/- 0.031, excess kurtosis 6.615 +/- 0.407
- constraints:             positivity true, finite true, estimator_stability true (drift 7.1e-04 against bar 1e-02, 1.15 decades of headroom)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric: a surrogate reference passed its trust guard and the moments match it

Other checks: reported_moments_agree true (ddof=1 confirmed, rel diff 0). Richardson stable. cross_plan_agreement unavailable (stale comparisons, because solver.py changed since). strong_rel_err 2.95e-02 comes from self-convergence at dt0, and no `strong_rel_err_max` is gated.

The Kolmogorov surrogate returned `truncation_shift: [nan, nan]` while reporting `surrogate_ok: true`. This is the documented evaluator gap from the spec, not a solver defect.

### Feedback for solver
- None. The plan certified at 10 and nothing blocks it.
- Informational only, no action needed: the mean carries a real first-order dt bias. The graded-step mean is 0.7625 against a Richardson-extrapolated 0.7488 (bias 1.82%, which is 36% of the 5% tolerance, shift 95 SE). The variance bias is 1.5% of its tolerance and is not real. Observed strong order 0.92 is slightly under the design order of 1.0 and inside the band. This is expected from the X-coordinate step. If the mean tolerance ever tightens, the lever is a coordinate change that makes the noise additive, followed by a split, and not more paths.

</review>
