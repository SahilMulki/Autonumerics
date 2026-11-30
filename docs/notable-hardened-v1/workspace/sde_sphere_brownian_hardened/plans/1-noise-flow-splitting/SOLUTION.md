---
id: 1
plan_slug: noise-flow-splitting
scheme: ninomiya-victoir-splitting
scheme_family: other
strategy: Split the zero-drift Stratonovich SDE into its three noise vector fields, advance each by its exact closed-form flow on the sphere over the supplied increment, and alternate the composition order every step, giving a Ninomiya-Victoir-type scheme with weak order 2 that stays on |X| = 1 to roundoff.
---

## SDE Reference

Stratonovich, posed on the unit sphere S^2 in R^3:

    dX = sigma * (I - X X^T) o dW,     X(0) = (0, 0, 1),     t in [0, 1]

- `sigma = 0.7`
- `W = (W1, W2, W3)`: three **independent** Brownian motions (noise_dimension = 3)
- State order: `(X1, X2, X3)`; `terminal_paths` columns in that order.
- The Stratonovich problem has **zero drift**. Equivalent Ito form (exact in R^3):
  `dX = -sigma**2 * (2 - |X|^2) * X dt + sigma * (I - X X^T) dW`, which on |X| = 1 is
  `dX = -sigma**2 X dt + sigma (I - X X^T) dW` (Brownian motion on S^2, generator (sigma^2/2) Laplace-Beltrami).
- Diffusion columns: `V_k(X) = sigma * (e_k - X * X_k)`, k = 1, 2, 3. Noise is **non-commutative**:
  `[V_j, V_k] = sigma**2 (X_j e_k - X_k e_j) != 0`.

Exact terminal moments at T = 1 (from `analytic_moments.values_at_T`):

| component | mean | variance |
|---|---|---|
| X1 | 0.0 | 0.2566915049377587 |
| X2 | 0.0 | 0.2566915049377587 |
| X3 | 0.6126263941844161 | 0.11130589127308299 |

Gates: variance relative error < 3% on every component; mean relative error < 1% on X3 (X1, X2
have exact mean 0, within 0.01 of zero, so their mean check is skipped). Every terminal state must
satisfy `| |X| - 1 | <= 1e-6`.

## Numerical Scheme

- **Method**: Lie splitting of the Stratonovich noise fields with exact sub-flows, composition order
  alternated step to step (deterministic Ninomiya-Victoir variant)
- **dt**: 0.04 (contract value; `Nt = max(1, round(T/dt)) = 25`, `dt = T/Nt`)
- **num_paths**: 200000
- **seed**: 42 (`np.random.default_rng(seed)`)
- **T**: 1.0
- **Milstein correction**: not applicable (multi-D non-commutative noise; spec carries no
  `sub_increments_per_step`, so no Levy areas are supplied)
- **Expected strong order**: 0.5 (no Levy areas, non-commutative noise)
- **Expected weak order**: 2.0 by design (1.0 is the spec's declared weak order; the alternation
  cancels the leading O(dt) commutator bias, so the measured weak bias should be at the MC floor)
- **Reference for scoring**: analytic moments (`analytic_moments.values_at_T`, provenance
  `analytic_unvalidated`); the X3 marginal is also reproduced exactly by `verification.moment_ode`.

### The step

Because the Stratonovich drift is zero, the SDE is driven entirely by the three vector fields
`V_k`. Over one step with increment `dW_n = (dW1, dW2, dW3)` (shape `(num_paths, 3)`), apply the
exact flow of `V_k` for "time" `dW_k` for each k in turn. The flow of `V_k = sigma (e_k - X X_k)`
from state x for time s has a closed form; with `u = sigma * dW_k`:

    D      = cosh(u) + x_k * sinh(u)
    x_k'   = (x_k * cosh(u) + sinh(u)) / D
    x_j'   = x_j / D                       for j != k

This maps the unit sphere to itself exactly (`x_k'^2 + (1 - x_k^2)/D^2 = 1` identically), is
well defined at the poles (at x = e_k, D = e^u and the state is a fixed point), and needs no
`arctanh`. `|u|` is at most ~1 at dt = 0.04, so cosh/sinh do not overflow.

Composition order:
- even step n: k = 0, 1, 2
- odd step n:  k = 2, 1, 0

A fixed order (plain Lie-Trotter) leaves a local weak error `(dt^2/8) [V_i^2, V_j^2]` that
accumulates to O(dt); alternating the order makes those terms cancel pairwise, which is what the
random coin flip in Ninomiya-Victoir does in expectation. The alternation is deterministic, so the
scheme draws **no randomness of its own** and consumes exactly the supplied `dW` — it is a
discretised scheme in the strict CRN sense. Do **not** declare `exact_sampling_components`.

After the three sub-flows, renormalise `X <- X / |X|` once per step. It is mathematically a no-op
and only removes floating-point drift (~1e-13 unrenormalised after 25 steps).

### Measured at plan time (throwaway probe, not the solver)

dt = 0.04, 25 steps, relative bias vs the exact values:

| paths, seed | mean X3 | var X3 | var X1 | var X2 | max \| \|X\|-1 \| |
|---|---|---|---|---|---|
| 2,000,000, seed 1 | +0.00% | -0.05% | +0.02% | -0.01% | 9e-14 |
| 200,000, seed 42 | -0.20% | +0.79% | +0.03% | +0.20% | 8e-14 |

The 200k row is sampling noise: the 2M row shows no resolvable bias at the contract dt. A fixed-order
Lie-Trotter variant of the same step measured var X3 at **+3.67%** at 200k paths, outside the 3%
gate, so the alternation is load-bearing.

## Implementation Notes

- **Contract**: `solve_sde(num_paths, dt, T, seed=42, dW=None, observables=None) -> dict` with
  `terminal_paths` shape `(num_paths, 3)`, `empirical_mean` (list of 3 floats), `empirical_variance`
  (list of 3 floats, `ddof=1`). Called once as `solve_sde(num_paths=200000, dt=0.04, T=1, seed=42)`.
  No work at import time; numpy + stdlib only.
- **Kernel hooks**: when `dW` is given it has shape `(num_paths, Nt, 3)` (already scaled by sqrt(dt));
  take `Nt = dW.shape[1]`, `dt = T / Nt`, and draw nothing. Otherwise draw
  `dW = sqrt(dt) * rng.standard_normal((num_paths, Nt, 3))` in one block (path-major). The
  alternation index is the step index n, so it is identical at every ladder level's own grid.
  Support `observables` with a trapezoid path integral of each `phi(X)` (the Dynkin test functions
  are `X[:,2]`, `X[:,0]**2`, `tanh(X[:,0]+X[:,2])`).
- **Memory**: 200000 x 25 x 3 float64 is 120 MB for the increment block; acceptable. Draw per step
  only if memory is a concern — but then make sure the stream is identical to the block draw, or
  just keep the block.
- **Stratonovich trap**: do not apply Euler-Maruyama to `sigma P(X) dW` without projection or an
  Ito correction. The sub-flows here are exact flows of the Stratonovich fields, which is why no
  Ito correction appears anywhere.
- **Sphere gate**: `| |X| - 1 | <= 1e-6` on every terminal path; the scheme satisfies it to ~1e-14.
- X1 and X2 have exact mean 0, so their relative mean error is not graded; their variances are.
- Report `empirical_mean` / `empirical_variance` as plain Python float lists.

## Results

Run: `solve_sde(num_paths=200000, dt=0.04, T=1.0, seed=42)` (Nt = 25, dt = 0.04), `solver.py` as written.

| component | empirical mean | exact mean | empirical variance | exact variance | variance rel. err |
|---|---|---|---|---|---|
| X1 | 8.785e-05 | 0 | 0.2553360 | 0.2566915 | -0.53% |
| X2 | 8.409e-04 | 0 | 0.2575507 | 0.2566915 | +0.33% |
| X3 | 0.6133718 | 0.6126264 | 0.1108907 | 0.1113059 | -0.37% |

- X3 mean relative error: +0.12% (gate 1%). X1, X2 means within 0.01 of zero (not graded).
- All variance errors inside the 3% gate.
- Sphere gate: max `| |X| - 1 |` = 2.2e-16 (gate 1e-6).
- Hooks confirmed: explicit `dW` of shape `(1000, 25, 3)` gives `dt = 0.04` (Nt taken from `dW.shape[1]`, no
  own randomness); `observables` returns `path_integrals[name]` of shape `(num_paths,)`.
- Implemented as specified: exact closed-form sub-flows of the three Stratonovich fields, order alternated by
  step index (0,1,2 / 2,1,0), one renormalisation per step, `exact_sampling_components` not declared.

## Evaluation

(Filled by evaluator)

<metrics>
kind: sde
score: 10
certified: true
provenance: analytic
estimated_rel_error: 5.281e-03
error_is_estimate: false
observed_order: 0.4713
observed_order_se: 7.303e-03
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.3494
strong_rel_err_se: 1.534e-03
strong_rel_err_component: 1
design_order: 0.5000
scheme_family: other
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0000
invariant_worst_headroom: 6.0000
d1_outcome: clean
operator_validated: true
reference_outcome: validated
mean_rel_err: 1.217e-03
variance_rel_err: 5.281e-03
order_check: true
mc_se_rel: 4.070e-03
resolved: true
dynkin_z: 2.1912
dynkin_bar: 2.4284
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: 8547ba03653b636b6e19fc118d1df749221c1796b0ada805d79ea1e8c4c7f517
solve_time_s: 0.6260
wall_time_s: 289.8300
cost_source: cpu
</metrics>

<review score=10>

**Score: 10/10**  (certified: true, Tier A, bound by the rubric)

The spec revision moved this plan from 9 to 10 and the solver did not change (sha256 8547ba03..., identical to the previous pass). The previous 9 was the Tier A- ceiling: `reference_outcome: unavailable`, because the reference check could not pair the per-component moment keys with the scalar `moment_ode`. With the moment ODE extended to all three components (`mean_X_from` ... `variance_Z_from`) the check ran and returned `validated`, so provenance is now `analytic` and `certification.bound_by` is `rubric`. No accuracy number moved by more than seed noise: every graded error is identical to the previous pass, as it must be for an unchanged solver on seed 42.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments; `reference_outcome: validated`; `surrogate_ok: unavailable` only because Path A uses the closed form directly and does not need a surrogate route). Operator validated through the spec generator, `d1_outcome: clean`
- mean_rel_err:            X3 1.217e-03 (gate 1e-2), absolute se 7.45e-04, multiplier 2.67 (family-wise over 6 tests). X1 and X2 have exact mean 0, inside the 0.01 near-zero threshold, so they are graded absolutely: |mean| 8.8e-05 and 8.4e-04 against se 1.13e-03 each, gate 1e-2
- variance_rel_err:        X1 5.28e-03 +/- 2.67 x 5.86e-04, X2 3.35e-03 +/- 2.67 x 5.89e-04, X3 3.73e-03 +/- 2.67 x 4.51e-04 (gate 3e-2, absolute se). Worst is X1, 5.7x inside the gate
- mc_se_rel:               4.07e-03   resolved: true. Per-component CI width (relative) 4.56e-03 / 4.59e-03 / 8.11e-03 against a bar of 1.5e-02 at 200000 paths, so every comparison is a measurement and none is MC-inconclusive
- functional_rel_error:    none declared (no gated functional), so the moment errors above are the accuracy claim. Graded `dt` bias on the moments: variance 1.66e-03 relative (5.5% of its 3e-2 tolerance, shift 0.87 se, not real); mean shift 0.37 se, not real. `moment_bias.actionable: false`
- observed_order:          0.4713 +/- 7.3e-03 (expected 0.5, one-sided below the declared floor, so only a shortfall would count). Per component 0.481 / 0.471 / 0.495. The scheme consumes `dW`, so this is a real reading and not an abstention. This is the right number for a scheme with no Levy areas on non-commutative noise
- strong error:            0.349 relative (reverse-triangle bound 0.427) on the worst component. `strong_rel_err_max` is not declared, so this is context and not a gate
- weak_order:              indeterminate, at the noise floor (all three test functions filtered; `w1` inside its own standard error at 50000 ladder paths). The plan's "weak order 2 by design" is neither confirmed nor refuted
- dynkin:                  ok. Seed 42 gave worst z = 2.19 (X1^2 test function) against bar 2.43, 0.24 from the bar, so the check was replicated: median z over 3 seeds = 1.15 (per-seed worst z 2.19 / 0.65 / 1.15), pooled z 2.30, agrees. Extrapolation order assumed 1 because every residual difference sat inside its own MC noise. The first seed was marginal and the replication settled it
- terminal_law:            not declared (spec `terminal_law: null`)
- shape:                   X3 skewness -1.227 +/- 0.0058, excess kurtosis 1.313 +/- 0.0244. X1 skewness -0.0024 +/- 0.0031, excess kurtosis -0.947 +/- 0.0033. Descriptive only, not scored
- constraints:             finite pass (drift 0), on_unit_sphere pass (drift 0, gate), no gate violation. Both at 6.0 decades of headroom
- invariants:              finite pass; `invariants_ok: true`
- richardson_stable:       false on the mean ladder of X1 and X2 only. Those graded mean shifts are 0.37 to 1.30 se, inside noise, and the mean of X1 and X2 is not binding here. The variance ladder is stable for all three components. Reported, not scored on
- provenance_as_expected:  false. The spec still predicts `analytic_unvalidated` (`verification.expected_provenance`) and the run reached `analytic`. Not a solver defect, never scored on, and here it is the good direction: the extended moment ODE did what it was added to do
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. Every checked moment is within tolerance of the exact moments and the estimates are MC-resolved. Tier A ceiling is 10, so nothing caps it. Headroom 0.57 decades, quality 0.81

**Source versus plan.** `SOLUTION.md` describes a Ninomiya-Victoir-type splitting with exact closed-form flows of the three Stratonovich fields and alternating order. `solver.py` implements exactly that: `_flow` applies the closed-form flow, the order flips with `n % 2`, there is one renormalisation per step, and `dW` is consumed with `Nt = dW.shape[1]` and no draws of its own. No smuggled answer and no mislabelled scheme. `exact_sampling_components` is correctly not declared (the step consumes the increments), and the CRN ladder confirms it with a real order of 0.47. `agent_cap` not applied.

**Note for the formulator, not the solver.** `verification.expected_provenance` should now read `analytic`, since the extended moment ODE lets the reference check validate the closed form. It is a stale prediction, flagged by `provenance_as_expected: false`, and it did not affect the score.

### Feedback for solver
None. The score is 10, certified. Every graded quantity passes with margin, the sphere gate holds to roundoff, the strong order is as expected for this scheme, and Dynkin passes (median z 1.15 over 3 seeds, bar 2.43).

- Optional and not scored: do not alter the alternating-order splitting. The plan-time probe showed fixed-order Lie-Trotter at +3.67% on var X3 at 200k paths, outside the 3% gate, and the kernel measures a graded variance bias of only 1.66e-03 with the alternation.
- Optional and not scored: if the report keeps the weak-order-2 claim, say it is by design and not measured.

</review>
