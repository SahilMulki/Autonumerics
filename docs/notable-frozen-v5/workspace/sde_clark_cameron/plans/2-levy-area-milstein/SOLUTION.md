---
id: 2
plan_slug: levy-area-milstein
scheme: milstein
scheme_family: milstein
levy_area_treatment: sub-increments
strategy: Textbook two-noise Milstein (strong order 1) on U with the iterated integral I_(2,1) assembled per step from dW_sub and the order-1.5 drift-diffusion term omitted; S integrated exactly on the supplied path.
---

## SDE Reference

Two-dimensional Ito system, two **independent** Brownian motions W1, W2:

```
dS(t) = mu dt + dW2(t),     S(0) = S_0
dU(t) = S(t) dW1(t),        U(0) = U_0
```

| Parameter | Value |
|---|---|
| `S_0` | 1.0 |
| `U_0` | 0.0 |
| `mu`  | 1.0 |
| `T0`, `T` | 0.0, 1.0 |

- State order: `(S, U)`; `terminal_paths[:, 0] = S`, `terminal_paths[:, 1] = U` (the contract's `(X, Y)`).
- Drift `[mu, 0]`. Diffusion matrix, rows `(S, U)`, columns `(W1, W2)`: `[[0, 1], [S, 0]]`.
- **Channel convention:** `dW[..., 0] = W1` (drives U), `dW[..., 1] = W2` (drives S); likewise
  `dW_sub[..., 0]` and `dW_sub[..., 1]`.
- Exact moments at `T = 1`: `E[S] = 2`, `Var(S) = 1`, `E[U] = 0`, `Var(U) = 17/6 = 2.8333`,
  `Cov(S, U) = 0`. General `t`: `E[S] = S_0 + mu t`, `Var(S) = t`, `E[U] = U_0`,
  `Var(U) = S_0^2 t + S_0 mu t^2 + mu^2 t^3/3 + t^2/2`. U is a Gaussian variance mixture (excess
  kurtosis about 1.36), not Gaussian.

## Numerical Scheme

- **Method**: two-noise Milstein (Kloeden–Platen strong order 1.0 scheme) with the Levy area
  taken from the supplied sub-increments.
- **dt**: 0.04 (`Nt = 25`). This is the harness's graded step; do not change it.
- **num_paths**: 10400 (kernel moment evaluation); the harness calls with 1000.
- **seed**: 42
- **T**: 1.0
- **Update, per step n** (all on the step-level grid `t_n = n dt`):

  ```
  S_{n+1} = S_n + mu*dt + dW2_n                                   (exact)
  U_{n+1} = U_n + S_n*dW1_n + I21_n
  ```

  with the iterated integral assembled from the k sub-increments of step n
  (`k = dW_sub.shape[2]`, never hard-coded to 256):

  ```
  a = dW_sub[:, n, :, 0]            # W1 sub-increments, shape (num_paths, k)
  b = dW_sub[:, n, :, 1]            # W2 sub-increments
  W2_left = cumsum(b, axis=1) - b   # W2(s_j) - W2(t_n) at the LEFT end of each sub-step
  I21_n = sum(W2_left * a, axis=1)  # ~ int (W2(s) - W2(t_n)) dW1(s)  (left-point / Ito)
  ```

- **Milstein correction** (from `problem_spec.json`): the only non-zero operator term is
  `L^{W2} G[U, W1] = G[S, W2] * dG[U, W1]/dS = 1`, so the correction on the U row is
  `I_(2,1) = 0.5*dW1*dW2 - A_12`, where `A_12` is the Levy area of `(W1, W2)` over the step and is
  **not** a function of the step increments. The S row has constant diffusion and carries no
  correction. The drift-diffusion term `mu*I_(0,1)` belongs to the order-1.5 scheme and is
  omitted, as in the standard order-1 Milstein.
- **Expected strong order**: 1.0
- **Expected weak order**: 1.0
- **Reference for scoring**: analytic moments (`analytic_moments`, validated against the closed
  moment ODE in `verification.moment_ode`), Dynkin on `U^2`, `S*U`, `tanh(U)`; the pathwise
  relative strong error from the CRN ladder is the ranking signal.

### Predicted accuracy

With `I_(2,1)` taken on the same sub-grid the reference uses, the remaining error per step is
the omitted `mu*I_(0,1)`, mean zero with variance `mu^2 dt^3/3`. Summed over `1/dt` steps: RMS
`mu*dt/sqrt(3) = 0.0231`, i.e. **about 1.4% relative** to `sqrt(E[U_T^2]) = 1.683`. The spec
records 1.36% measured for this scheme at 40000 paths: inside the 2% gate, with a margin of
about 1.5x.

## Implementation Notes

- **Advance once per step of `dW`.** Build only `I_(2,1)` from `dW_sub`. Assembling the
  drift-diffusion integral exactly as well makes the U update Euler on the sub-grid; the
  terminal states then agree to rounding at `dt`, `dt/2` and `dt/4`, and the harness
  **excludes** the run as having bypassed the step.
- **Left-point sum.** `W2_left` must be the exclusive cumulative sum (`cumsum - b`), not the
  inclusive one; the inclusive form adds `sum(a*b)`, a zero-mean term of size `O(dt/sqrt(k))`
  per step that does not appear in the reference.
- **S is integrated exactly** by `S_{n+1} = S_n + mu*dt + dW2_n`. That consumes the supplied
  `dW2`; it is exact *integration*, not exact *sampling*, so no `exact_sampling_components` is
  declared. The kernel abstains on component 0 at roundoff automatically.
- **Why no exact-transition or conditional-Monte-Carlo leg.** `verification.terminal_law` gives
  `S_T ~ Normal(S_0 + mu T, T)`, and U is conditionally Gaussian given the W2 path. Both would be
  the right move on a distribution-graded problem; here the grade is **path by path** against a
  reference driven by the same Brownian path, so drawing S from fresh randomness or integrating U
  out replaces the path the reference was built on and fails the gate however exact the law. The
  exact transition of S *along the supplied path* is the update above.
- **Memory.** At 10400 paths `dW_sub` is 1.065 GB. Never form `cumsum` or `sum` over the whole
  array, never call `dW_sub.sum(axis=2)` to rebuild `dW` (it is supplied), and never copy it.
  Work one step at a time on the slice `dW_sub[:, n]`; the per-step temporaries are
  `num_paths * k` floats (about 21 MB).
- **Fallbacks.**
  - `dW` given, `dW_sub is None` (the kernel withholds it above its 1.0 GiB cap): use the
    conditional-mean area `I21_n = 0.5*dW1_n*dW2_n`. The scheme then drops to strong order 0.5;
    that is expected and the kernel records why under `sub_increments`.
  - `dW is None` (standalone run): draw `dW_sub` of shape `(num_paths, Nt, k, 2)` with
    `np.random.default_rng(seed)` and `sqrt(dt/k)` scaling (pick a moderate `k`, e.g. 64, to keep
    memory sane), and set `dW = dW_sub.sum(axis=2)`.
  - When `dW` is given, take `Nt = dW.shape[1]`, `dt = T / Nt`, and draw **no** randomness.
    Otherwise `Nt = max(1, round(T / dt))`, `dt = T / Nt`.
- **Signature.** `solve_sde(num_paths, dt, T, seed=42, dW=None, dW_sub=None, observables=None)`.
  The trailing `observables` keyword is optional and keeps the harness's call valid; it powers the
  Dynkin check: for each `phi` in `observables`, accumulate `0.5*(phi(X_n) + phi(X_{n+1}))*dt`
  per path on the step-level states (`X` of shape `(num_paths, 2)`) and return them under
  `path_integrals`.
- **Return**: `terminal_paths` shape `(num_paths, 2)` in `(S, U)` order; `empirical_mean` and
  `empirical_variance` (`ddof=1`) as lists of two floats; also `num_paths`, `dt`, `T`.
- numpy and the standard library only; no work at import time.
- **Channel order is an ambiguity (R16).** `problem.md` does not state which last-axis index is
  W1; the spec fixes `0 = W1`, `1 = W2`. Moments and Dynkin cannot detect a swap, only the
  pathwise harness can, so follow the spec's convention exactly.
- **Known kernel limit.** The kernel does not certify against `strong_rel_err_max = 0.02`; it
  reports the strong error as a ranking signal and scores a correct plan **9, uncertified**. A 9
  here is the expected ceiling, not a defect.

## Results

`solver.py` run standalone (num_paths=10400, dt=0.04, T=1, seed=42; Levy area from k=64 self-drawn sub-increments):

- Empirical mean: S = 2.002414, U = 0.005564 (exact 2, 0)
- Empirical variance: S = 0.987734, U = 2.808912 (exact 1, 2.8333; U rel. 0.9%, was 2.749631 / 3.0% before the change below)
- Hooks confirmed: explicit `dW` without `dW_sub` (conditional-mean area fallback), explicit `dW` + `dW_sub`, and `observables` path integrals all run.

### Change this cycle (variance bias, 0.21 of tolerance)

The U-variance bias comes from the omitted order-1.5 term `mu*I_(0,1) = mu*int (s-t_n) dW1`, whose variance `mu^2 dt^3/3` per step is missing from Var(U). Added its step-level conditional mean `0.5*mu*dt*dW1_n` to the U update (no new randomness; not the sub-grid Euler update, so the step-bypass exclusion does not apply). Residual variance is `dt^3/12` per step, 4x smaller than before. `scheme_family` stays `milstein` (the scheme is still the order-1 Milstein with an added conditional-mean term; no re-declaration needed). The floor for this sub-step: the remainder `mu*(I_(0,1) - 0.5 dt dW1)` is independent of dW1 and cannot be built from step increments alone.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 9
certified: false
provenance: analytic
estimated_rel_error: 0.0142
error_is_estimate: false
observed_order: 0.9700
observed_order_se: 0.0246
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0124
strong_rel_err_se: 1.498e-04
strong_rel_err_tol: 0.0200
strong_rel_err_component: 1
design_order: 1.0000
scheme_family: milstein
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0277
invariant_worst_headroom: 0.0745
reference_outcome: validated
mean_rel_err: 4.770e-03
variance_rel_err: 0.0142
moment_bias_frac_tol: 0.0581
moment_bias_actionable: false
order_check: true
mc_se_rel: 0.0182
resolved: true
dynkin_z: 1.4020
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 529366c9e1f3ec5158b78295b8000c12d77bdd150645c6fafbfdca7bbc97b0c7
solve_time_s: 1.9570
wall_time_s: 17.1300
cost_source: cpu
</metrics>

<review score=9>

**Score: 9/10**

### Numerical Accuracy
- provenance:              analytic  (analytic_moments, validated against the spec's own operator; Tier A)
- mean_rel_err:            S 4.77e-03 +/- 2.53 x 9.7e-3 (abs se); U mean abs 0.0277 +/- 2.53 x 0.0165 (near-zero, absolute mode), passes
- variance_rel_err:        S 1.42e-02 +/- 2.53 x 1.37e-02 (abs se); U 5.68e-03 +/- 2.53 x 5.12e-02 (abs se); tolerance 0.10
- mc_se_rel:               0.0182   resolved: true (10400 paths; per-component CI widths 0.027 and 0.036 against bar 0.05)
- functional_rel_error:    not applicable (spec declares no gated functional)
- observed_order:          0.970 +/- 0.025 (expected 1.0, one-sided below the floor); median-based 0.957. On S the ladder abstains at roundoff (7e-16 against a 2e-12 floor): S is integrated exactly along the supplied path, a property of the estimator and not a defect
- weak_order:              indeterminate, at the noise floor (x, x^2, tanh probes all unused)
- dynkin:                  ok, z = 1.40 against bar 2.43, one seed (not replicated: plan was not marginal)
- terminal_law:            S: KS 0.0043 vs critical 0.0088, standardized, passes
- shape:                   U skewness 0.055 +/- 0.048, excess kurtosis 1.433 +/- 0.141 (consistent with the ~1.36 the variance mixture implies)
- constraints:             finite (gate) ok; martingale E[U_T]=0 ok (drift 0.0277 vs bar 0.0329, headroom 0.074 decades, non-gate)
- strong error:            0.0124 +/- 0.00015 on U against strong_rel_err_max 0.02; self-convergence estimate, ranking only
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                strong_gate_not_measured. The problem declares a pathwise strong-error gate (0.02) and the kernel's strong error is a self-convergence estimate calibrated for ranking only, so the gate could not be evaluated. Uncertified, capped at 9.

### Feedback for solver
- Every check the kernel can run passed and none was skipped or inconclusive. The moments are MC-resolved, the CRN order is 0.970 +/- 0.025 (a real strong order 1, so the Levy-area term from `dW_sub` is correct and this is Milstein and not Euler-Maruyama in disguise), and Dynkin is clean. `solver.py` implements what SOLUTION.md describes (exclusive cumsum area, plus the `0.5*mu*dt*dW1` conditional-mean term at line 44). No cap applied.
- The 9 is this problem's ceiling, not a shortfall: the kernel cannot evaluate `strong_rel_err_max`. The conditional-mean change last cycle worked. The strong error fell from 0.0176 to 0.0124 (0.62 of the 0.02 bar, up from 0.88 of it), and the U-variance bias fell from 0.21 to 0.003 of its tolerance (`moment_bias_actionable: false`).
- The remaining error is the part of `mu*I_(0,1)` independent of `dW1`. It cannot be built from step increments alone, as your notes say. There is nothing further worth changing.
- Keep the `dW_sub is None` fallback, since the kernel may withhold `dW_sub` above its 1.0 GiB cap and the order then drops to 0.5.

</review>
