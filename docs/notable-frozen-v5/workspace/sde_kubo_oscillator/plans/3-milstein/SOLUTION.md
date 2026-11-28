---
id: 3
plan_slug: milstein
scheme: stratonovich-midpoint-cayley
scheme_family: implicit
strategy: Stratonovich midpoint (Cayley) rotation step X_{n+1} = (I - hJ/2)^-1 (I + hJ/2) X_n with h = a*dt + sigma*dW_n; conserves |X| exactly, strong order 1.0.
---

## SDE Reference

Posed in Stratonovich form, one Brownian channel, state X = (X1, X2) = (X, Y):

    dX1 = -a X2 dt - sigma X2 o dW
    dX2 =  a X1 dt + sigma X1 o dW,        X(0) = (X_0, Y_0) = (1, 0)

Ito-equivalent form (Stratonovich-to-Ito drift correction `0.5*(dg/dX) g = -0.5*sigma**2*X`):

    dX1 = (-a X2 - 0.5 sigma^2 X1) dt - sigma X2 dW
    dX2 = ( a X1 - 0.5 sigma^2 X2) dt + sigma X1 dW

| parameter | value |
|---|---|
| a | 1.0 |
| sigma | 1.0 |
| X_0 | 1.0 |
| Y_0 | 0.0 |
| T0, T | 0.0, 1.0 |

- Ito drift (what this scheme uses): `f(X) = [-a*X2 - 0.5*sigma**2*X1, a*X1 - 0.5*sigma**2*X2]`
- Diffusion column: `g(X) = [-sigma*X2, sigma*X1]`
- Diffusion Jacobian: `dg/dX = sigma*J = [[0, -sigma], [sigma, 0]]`, so `(dg/dX) g = -sigma**2 * X`
- Exact flow: rotation of X(0) by `theta_t = a*t + sigma*W_t`; `|X(t)| = 1` on every path.

## Numerical Scheme

- **Method**: Stratonovich midpoint (Cayley) rotation. Per step, `h = a*dt + sigma*dWn`, and
  `X_{n+1} = (I - h J/2)^-1 (I + h J/2) X_n`, i.e. the rotation by `2*atan(h/2)` with
  `cos = (1 - h^2/4)/(1 + h^2/4)`, `sin = h/(1 + h^2/4)`. One noise channel, so no Levy area.
- **dt**: 0.04 (Nt = 25); with `dW` supplied take `Nt = dW.shape[1]`, `dt = T/Nt`.
- **num_paths**: whatever is handed in (50000 moment runs, 2000 graded). **seed**: 42. **T**: 1.0.
- **Expected strong order**: 1.0 (angle error per step is `h^3/12`, odd in dW, so it accumulates as sqrt(N) dt^1.5 = dt).

## Implementation Notes

- **What changed, and why.** The previous plan was Ito Milstein (`scheme_family: milstein`). The
  conductor measured its graded variance bias at 0.9033 of tolerance. The sub-step carrying it is
  the Ito drift/correction update `X + f dt + g dW - 0.5 s^2 X (dW^2 - dt)`, which is not a rotation:
  |X|^2 grows by ~ sigma^4 dW^4/4 + a^2 dt^2 per step (E|X_T|^2 = 1.073), inflating the variance
  at O(dt). A first-order bias in the moments cannot be raised away inside Milstein, so the step
  itself was replaced by the Cayley midpoint rotation, which preserves |X| exactly. Frontmatter
  `scheme_family` is now `implicit` (was `milstein`), since the midpoint step is an implicit
  (closed-form-solved) Stratonovich scheme.
- Stratonovich coefficients are used as written; no Ito drift conversion.
- Uses the supplied `dW` only; no `exact_sampling_components` (every component is stepped with it).
- No renormalisation or clipping; |X| = 1 holds by construction of the rotation.
- Observables hook returns trapezoid `path_integrals`; `terminal_paths` shape `(num_paths, 2)`.

## Results

Run: `solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)` (Nt = 25), Cayley midpoint.

- empirical_mean     = [0.335395, 0.515565]  (exact 0.327710, 0.510378)
- empirical_variance = [0.358565, 0.263150]  (exact 0.364447, 0.267674)
- E|X_T|^2 = 1.0000 (exact conservation)
- `dW` and `observables` hooks verified.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 0.0234
error_is_estimate: false
observed_order: 0.9628
observed_order_se: 0.0111
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0175
strong_rel_err_se: 1.296e-04
strong_rel_err_tol: 0.2000
strong_rel_err_component: 0
design_order: 1.0000
scheme_family: implicit
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
reference_outcome: validated
mean_rel_err: 0.0234
variance_rel_err: 0.0169
moment_bias_binding: mean
moment_bias_frac_tol: 0.0722
moment_bias_actionable: false
order_check: true
mc_se_rel: 6.970e-03
resolved: true
dynkin_z: 1.5483
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 10c19b66b1c4d6c3d45330890170652c7114f8baae4427da6901ad70a7bab786
solve_time_s: 0.1190
wall_time_s: 5.6200
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

### Numerical Accuracy
- provenance:              analytic  (analytic_moments, reference_outcome validated)
- mean_rel_err:            0.0234 (worst, X) +/- 2.0 x 0.00268 abs se (tol 0.05; Y: 0.0102 +/- 2.0 x 0.00229 abs)
- variance_rel_err:        0.0169 (worst, Y) +/- 2.0 x 0.00183 abs se (tol 0.10; X: 0.0161 +/- 2.0 x 0.00181 abs)
- mc_se_rel:               6.97e-03   resolved: true (CI width rel 0.0099 / 0.0137 against bar 0.05)
- functional_rel_error:    no functional declared
- moment bias:             worst dt bias is the mean at 7.2% of its tolerance (graded 0.5183 vs extrapolated 0.5164); variance bias 7.2% of tolerance; not actionable
- observed_order:          0.963 +/- 0.0111 (expected 1.0, one-sided below the declared floor); median-based 0.879. Within the 0.4 band, strong_ok true
- strong_rel_err:          0.0175 +/- 0.00013 against gate 0.20, a self-convergence estimate (not the harness's pathwise measurement)
- weak_order:              1.097 (within band)
- dynkin:                  ok, z = 1.55 against bar 2.43; not marginal (1 seed, dynkin_replicated false)
- terminal_law:            not declared (wrapped normal)
- shape:                   skewness X -0.699 +/- 0.0074, Y -1.162 +/- 0.0088; excess kurtosis X -0.721 +/- 0.014, Y 0.429 +/- 0.028
- constraints:             finite ok; martingale E|X_T|^2 drift 0.0 against bar 0.10 (headroom 6 decades)
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                strong_gate_not_measured -- the spec declares a pathwise strong-error gate (strong_rel_err_max 0.2) and the kernel's strong error (0.0175) is a self-convergence estimate calibrated for ranking only, so the gate could not be evaluated. certified: false for that reason alone; all gates the kernel could evaluate are clean

### Feedback for solver
- Nothing is broken. The Cayley rotation step consumes the supplied `dW` with `Nt = dW.shape[1]`, `dt = T/Nt`, uses the Stratonovich coefficients as written (no Ito misreading), and every check the kernel can run passes: moments (X mean error 2.3% against 5%, worst variance error 1.7% against 10%, both MC-resolved), strong order 0.963 +/- 0.011 against the claimed 1.0, Dynkin z = 1.55 against 2.43, reported moments identical to the kernel's recomputation to 1e-14, and amplitude conserved exactly (martingale drift 0.0).
- The score of 9, not 10, is a ceiling the solver cannot lift. The pathwise strong gate (0.20) is graded by the harness against its own exact solution; the kernel's 0.0175 is a self-convergence estimate and cannot stand in for it. That estimate sits an order of magnitude inside the gate, and the spec's own measurement for Cayley midpoint is 0.018 / 0.015, consistent with it.
- Naming note only: the plan directory is called `milstein` and the scheme is a Stratonovich midpoint step. `SOLUTION.md` and `solver.py` agree on the scheme (`implicit`), so no cap applies. The `observables` hook returns trapezoid path integrals and the declared invariants hold.
- The mean error is the thinnest margin (2.3% of 5%), but it is MC noise of 2.0 x 0.0027 abs plus a dt bias worth 7% of tolerance, so no change to the scheme is indicated.

</review>
