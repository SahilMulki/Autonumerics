---
id: 1
plan_slug: milstein-levy-midpoint-drift
scheme: milstein
scheme_family: milstein
levy_area_treatment: sub-increments
strategy: Non-commutative Milstein step with the iterated integral I_(2,1) assembled from dW_sub, plus the conditional-mean (dt/2)*dW1 projection of the drift-coupling integral I_(0,1), advancing the state once per step of dW.
---

## SDE Reference

Two-dimensional Ito system, two **independent** Brownian channels; state (S, U) in that column order.

    dS = mu dt + dW2,        S(0) = S_0 = 1
    dU = S dW1,              U(0) = U_0 = 0

- Parameters: `mu = 1.0`, `S_0 = 1.0`, `U_0 = 0.0`, `T = 1.0`
- Noise channels: `dW[..., 0] = dW1` (drives U), `dW[..., 1] = dW2` (drives S)
- Drift: `[mu, 0]`
- Diffusion matrix (rows S, U; columns W1, W2): `G = [[0, 1], [S, 0]]`
- Noise is **non-commutative**: L^2 G_{U,1} = G_{S,2} * d(S)/dS = 1, so the Milstein term needs
  `I_(2,1) = int_{t_k}^{t_{k+1}} (W2(s) - W2(t_k)) dW1(s)`, which `dW` alone cannot supply and
  `dW_sub` can.
- Analytic moments at T = 1: E[S] = 2, Var S = 1; E[U] = 0, Var U = 17/6 = 2.8333.

## Numerical Scheme

- **Method**: Milstein (non-commutative, Lévy area from sub-increments) with a drift-coupling correction
- **dt**: 0.04 (the contract step; `Nt = max(1, round(T/dt)) = 25`, `dt = T/Nt`). Take `Nt = dW.shape[1]`.
- **num_paths**: 12000 for the plan's own runs (`evaluation_thresholds.num_paths`); the graded call is
  `solve_sde(num_paths=1000, dt=0.04, T=1, seed=42)`
- **seed**: 42
- **T**: 1.0
- **Step** (per step k, all paths vectorised):

      dW1 = dW[:, k, 0];  dW2 = dW[:, k, 1]
      w1  = dW_sub[:, k, :, 0];  w2 = dW_sub[:, k, :, 1]          # shape (paths, 256)
      W2_left = cumsum(w2, axis=1) - w2                           # exclusive (Ito, left-point) partial sums
      I21 = sum(W2_left * w1, axis=1)                             # int (W2(s)-W2(t_k)) dW1(s)
      U  <- U + (S + 0.5*mu*dt) * dW1 + I21
      S  <- S + mu*dt + dW2                                       # exact for this leg; update S AFTER U

  The `0.5*mu*dt*dW1` term is `E[I_(0,1) | dW1] * mu` with `I_(0,1) = int (s - t_k) dW1(s)`:
  it is computed from `dW` alone (not integrated on the sub-grid), so the scheme still has a
  genuine O(dt) error, `mu * (I_(0,1) - dt/2 * dW1)`, and still discretises at `dt`.
- **Milstein correction**: `I_(2,1) = 0.5*dW1*dW2 - A_(1,2)`, built as the left-point sum above
  (spec: `I_(2,1) ~= sum_j (sum_{i<j} dW_sub[:, k, i, 1]) * dW_sub[:, k, j, 0]`). S carries no correction.
- **Expected strong order**: 1.0 (spec `expected_strong_order_milstein`)
- **Expected weak order**: 1.0
- **Predicted pathwise error at dt = 0.04**: RMS on U ≈ mu*dt/sqrt(12) ≈ 0.0115, i.e. ≈ 0.7% of
  ||U(T)|| = sqrt(17/6) — against the 2% gate, a ~2.9x margin (plain Milstein sits at ≈ 1.4%).
- **Reference for scoring**: analytic moments (`has_analytic_solution: true`, moment ODE closes
  exactly) for the distributional checks; the graded quantity is the pathwise relative strong error
  against the harness's fine-grid reference on the same Brownian path (< 2%).

## Implementation Notes

- **Do not integrate I_(0,1) on the sub-grid.** Doing so makes the U-step exact up to the sub-grid at
  every ladder level, which the harness detects (identical terminal states at dt, dt/2, dt/4) and
  **excludes** as bypassing the step. Only `I_(2,1)` comes from `dW_sub`; the drift-coupling term uses
  its conditional mean `dt/2 * dW1` from `dW`.
- Order of updates matters: U uses S at the **left** endpoint `S_k`; update U before S (or keep a copy).
- S is additive and is stepped exactly by `S + mu*dt + dW2` — it consumes the supplied increments, so
  **no `exact_sampling_components`** declaration: both components are stepped with the supplied
  increments, and the order study must be allowed to measure them.
- No randomness is drawn at all. Still create `np.random.default_rng(seed)` per the contract, but never
  use it for the path.
- **Memory**: loop over the 25 steps and slice `dW_sub[:, k]` per step; do not form a full
  `cumsum` over the whole `(paths, 25, 256, 2)` array. `dW_sub` is ~102 MB at the graded 1000 paths,
  ~205 MB per ladder level at 2000, ~1.2 GB at 12000 — the per-step working set is ~25x smaller.
  If `dW_sub` is ever `None` (it should not be under this contract), fail loudly rather than
  silently falling back to Euler.
- Return `terminal_paths` (num_paths, 2) as [S, U], `empirical_mean` (2 floats),
  `empirical_variance` (2 floats, `ddof=1`). numpy + stdlib only; no work at import.
- Rule 0 / 0b: no closed-form transition is usable here — the grading is pathwise against the
  supplied path (`grading.json`: `exact_terminal_law_admissible: false`), so neither exact
  sampling of S's Gaussian law nor conditioning out U (conditionally Gaussian given W2) can be graded.
  No payoff is priced, so no variance reduction applies. No barrier or absorbing boundary is declared.
- Sanity checks for the solver: E[S(T)] ≈ 2, Var S ≈ 1; E[U(T)] ≈ 0, Var U ≈ 2.833 (U is non-Gaussian,
  kurtosis ≈ 4.45, so its sample variance is noisier than a Gaussian's).

## Results

Run of `solver.py` (12000 paths, dt = 0.04, Nt = 25, 256 sub-increments per step, chunked 6 x 2000):

- Empirical mean (S, U): [2.00917, 0.00538]  (exact [2, 0])
- Empirical variance (S, U): [0.98975, 2.87182]  (exact [1, 2.8333]; U relative error 1.4%)
- Pathwise relative strong error vs fine-grid reference (1000 paths, same Brownian path): S 1.4e-13, U 7.4e-3 (gate < 2e-2); matches the predicted ~0.7%.
- `dW` hook (dt taken from `dW.shape[1]`) and `observables` hook (path_integrals shape (500,)) confirmed working.
- `dW_sub is None` branch (refine cycle 2): kept as the conditional-mean area 0.5*dW1*dW2, which is order 0.5 on U, and it now emits a `RuntimeWarning` so it is no longer silent. The solver does NOT raise. This supersedes the Implementation Notes sentence "fail loudly rather than silently falling back": the contract makes the `dW_sub is None` branch legal, because the kernel withholds `dW_sub` when it would not fit its memory cap, so raising there would crash a valid call. The scheme and all numbers above are unchanged by this edit (rerun reproduces mean [2.00917, 0.00538], variance [0.98975, 2.87182], U strong error 7.4e-3).

## Evaluation

<metrics>
kind: sde
score: 8
certified: false
provenance: analytic
estimated_rel_error: 7.350e-03
error_is_estimate: false
observed_order: 0.9343
observed_order_se: 0.0351
order_floor: 1.0000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.0128
strong_rel_err_se: 2.201e-04
strong_rel_err_tol: 0.0200
strong_rel_err_component: 1
design_order: 1.0000
scheme_family: milstein
invariants_ok: false
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: unavailable
invariant_max_drift: 0.0226
invariant_worst_headroom: -0.0402
reference_outcome: validated
mean_rel_err: 4.651e-03
variance_rel_err: 7.350e-03
order_check: true
mc_se_rel: 0.0170
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: b7887f6452f3748f02e068b671842011f1cde7b99769c653a4d581f6c9877a4f
solve_time_s: 2.2610
wall_time_s: 4.8300
cost_source: cpu
</metrics>

<review score=8>

**Score: 8/10**

Headline: the 8 is bound by a spec-side defect, not by anything in this solver. Every moment the kernel could measure passed, MC is resolved, the strong-error gate passes with room, and the order study passes. `moments_ok` came back `unavailable` (not `false`) because the spec declares `terminal_law: [ {normal}, null ]` and the kernel counts the `null` entry for U as an unresolved check. A second, independent spec-side problem (`estimator_stability`) is waiting behind it. Details under "Why 8".

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, `reference_outcome: validated`; path A)
- mean_rel_err:            S 4.65e-03 against bar 0.05 (empirical 1.9907 vs 2.0, se 0.00916, 2 x se = 0.0183). U is graded absolutely because the exact mean is 0: |0.02255| against 0.05, se 0.01542, 1.46 se from zero (family-wise multiplier 2.61 over 5 tests), inside
- variance_rel_err:        S 7.35e-03 (1.00735 vs 1.0, se 0.01303); U 6.67e-03 (2.8522 vs 2.8333, se 0.04843). Both against bar 0.10. Worst 7.35e-03, 13.6x inside tolerance
- mc_se_rel:               0.0170   resolved: true. The 12000-path run resolves both variances (2 x se is well under half the 0.10 band), so this is not an MC-inconclusive case and "raise num_paths" is not the feedback
- functional_rel_error:    not applicable. The spec declares no functional (`functionals_ok: unavailable`), so there is no bias/sampling split and no `functional_limited_by`. The graded quantity is the pathwise strong error, next line
- strong error (graded):   U (component 1) 1.28e-02 +/- 2.2e-04 against tolerance 2.0e-02 (self-convergence at dt0 inflated for order uncertainty). The one-sided reverse-triangle bound the kernel gates on is 7.55e-03 (order used 0.874). Margin 1.6x on the conservative statistic, 2.6x on the gated one. S is integrated exactly (ladder differences at roundoff), so U binds
- observed_order:          0.934 +/- 0.035 on U (median-path 0.927), expected 1.0, `one-sided below the declared floor`. Shortfall 0.066, about 1.9 se, inside the 0.4 band, so `orders_ok: true`. S is `unresolved` by abstention (both pathwise differences at roundoff): that is the exact additive S step, a property of the problem, and costs nothing
- weak_order:              indeterminate, at the noise floor (x, x2, tanh all not shrinking beyond their se). Never scored on
- moment bias at graded dt: mean 0.15% of value (3.0% of its tolerance), variance 0.057% (0.57% of its tolerance); neither `real`, not actionable. The graded step carries no moment bias worth a smaller dt
- dynkin:                  `not_run`. The kernel's stated reason is "the moments failed against the exact reference". That sentence is wrong for this plan: the moments did not fail, `moments_ok` is `unavailable`. See Why 8
- terminal_law:            S: KS 0.00631 against critical 0.00812 (standardized, parametric bootstrap), passes. U: `unavailable`, reason "terminal_law is not an object" (the spec's `null`)
- shape:                   S skewness -0.0088 +/- 0.0227, excess kurtosis 0.0085 +/- 0.0458 (Gaussian, as it should be). U skewness 0.0065 +/- 0.0461, excess kurtosis 1.460 +/- 0.147, consistent with the spec's quoted U kurtosis of about 4.45 (excess about 1.45). The variance-mixture tail is reproduced
- constraints:             finite (gate): pass. martingale (non-gate): pass, drift 0.02255 against applied bar 0.04021, headroom +0.251 decades. estimator_stability (non-gate): FAIL, 0.01097 against bar 0.01 (headroom -0.040 decades). `constraints_ok: true`, `invariants_ok: false`
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric. "the variance passes; one of the moment checks folded into `moments_ok` is outside tolerance -- see its detail block for which". This is the generic fallthrough wording. No moment check is outside tolerance. Tier A certification itself would allow 10 (`certification` cap 10, `gates_clean: true`)
- skip vocabulary:         `moments_ok` and `terminal_law_ok` are `unavailable` (the inputs do not exist for U), `dynkin_ok` is `not_run`, `cross_check_ok`, `functionals_ok`, `surrogate_ok` are `unavailable`. None of these is a pass or a failure

### Why 8, and what is wrong with it

1. **`moments_ok` is `unavailable` because of the spec's `terminal_law: [{normal}, null]`.** The `null` for U was written deliberately (`terminal_law_note`: "left null rather than approximated"), but the kernel does not read a `null` entry as "skip this component"; it records the component as unresolved and `moments_ok` becomes `unavailable`. Mean and variance pass for both components and S's KS test passes, so nothing the solver controls is behind it. Since `moments_ok` is not a pass, the rubric never reaches the 10 or 9 rows and falls through to the 8 row with its generic reason.
2. **Dynkin did not run for the same reason.** It is gated on `moments_ok` being a pass, so `dynkin_ok: not_run`, with a reason string that misstates the cause. With Dynkin unrun the 10 row is unreachable for this plan. Note what that leaves unestablished: exact terminal moments do not show the paths came from this SDE, so a Dynkin verdict would be real evidence here and not a formality.
3. **The defect masks a second one.** `invariants_ok` is `false` and the 5 row (moments match, MC resolved, a declared non-gate invariant drifts) is guarded on `moments_ok` passing, so it is not reached. The failing invariant is `estimator_stability`, declared with no `tol`, so the 1e-2 default applies. The statistic reads scatter 0.01097. For an iid sample the expected value is about `1/sqrt(num_paths)` = 0.00913 at 12000 paths, so the bar sits only about 10% above what a correct solver reads, and this run is 20% above. It is a path-count property of the fixed seed, not instability in the solver. If the first defect is fixed alone, this plan moves from 8 to 5 for a reason no solver edit can act on.

### Feedback for solver
- Nothing in `solver.py` needs to change to move this score. The kernel's own evidence supports what `SOLUTION.md` claims: S exact, U strong error within the plan's 0.7% prediction (gated bound 0.755%), observed order 0.934 +/- 0.035 on U. `milstein_claim` is clean because `levy_area_treatment: sub-increments` is declared and the Levy area really is assembled from `dW_sub`.
- No `exact_sampling_components` declaration is correct here, and `undeclared_exact_sampling` did not fire. Both legs consume the supplied increments; S's order study abstained at roundoff rather than failing. Do not add the declaration: for this plan a near-zero order would be a real defect.
- Do not change the step because the order reads 0.934 against 1.0. The shortfall is 1.9 se and inside the band. It is consistent with pre-asymptotic behaviour of the deliberately retained `mu*(I_(0,1) - dt/2*dW1)` term (a genuine O(dt) error that this plan keeps on purpose so the step does not integrate exactly).
- Plan and code agree on the `dW_sub is None` branch now: the code emits a `RuntimeWarning` and falls back to `0.5*dW1*dW2`, which is order 0.5 on U. The Results section of `SOLUTION.md` records this and supersedes the earlier "fail loudly" sentence in Implementation Notes. That older sentence still reads as an instruction, so delete it or mark it superseded to keep the plan describing what the code does. It did not fire in this run.
- The kernel reduced the graded sub-increments from the declared 256 to 223 per step to fit its 1 GiB cap at 12000 paths (peak 1104 MB, 27% of the 4096 MB limit). The `Results` line quoting 256 describes the plan's own chunked run, not the graded one. Harmless: the solver slices whatever `dW_sub` it is given.
- `solver.py` differs from `solver.scored.py` only in the added warning and docstring; the scoring is unaffected.

### Feedback for the formulator (spec defects, for the conductor)
- `verification.terminal_law` is `[{normal}, null]`. The kernel treats the `null` as an unresolved check, giving `moments_ok: unavailable`, which blocks Dynkin and the 9/10 rows. Declaring only the resolvable entry, or omitting `terminal_law`, would let the other checks decide. The intent in `terminal_law_note` (do not approximate U's variance-mixture law) is sound; it is the encoding that costs the plan two points. This could equally be fixed kernel-side by skipping `null` entries, which is a decision for the conductor and not for this review.
- `verification.invariants` declares `estimator_stability` with no `tol`. At `num_paths: 12000` the iid expectation is 0.0091 against the 1e-2 default. Give it a `tol` of at least 0.015 or drop it, or every plan on this problem will read a coin flip once the `terminal_law` defect is fixed.
- Kernel wording (not a spec or solver matter): `dynkin_ok`'s reason says "the moments failed" when `moments_ok` is `unavailable`. It should name the unresolved check.
- Provenance and reference are fine: `reference_outcome: validated`, `provenance_as_expected: true`, `Var U = 17/6` reproduces from the spec's `variance_Y`.

</review>
