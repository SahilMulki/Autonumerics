---
id: 3
plan_slug: euler-maruyama-reflected
scheme: euler-maruyama
scheme_family: euler-maruyama
boundary_treatment: reflection
strategy: Baseline in the problem's own coordinates. Run Euler-Maruyama on all three frequencies with the spec's factorisation G_ik = sqrt(x_k)(delta_ik - x_i), with coefficient truncation sqrt(max(x_k, 0)), and after each step apply the symmetrised-Euler reflection x_k -> |x_k| and renormalise to the simplex. This control is expected to miss the 5% mean gate.
---

## SDE Reference

Three-allele Wright-Fisher diffusion with parent-independent mutation. State (x1, x2) = (X, Y),
x3 = 1 - x1 - x2, on the simplex x1 >= 0, x2 >= 0, x1 + x2 <= 1.

    dx_i = (theta_i - theta*x_i)/2 dt + sum_j sigma_ij(x) dW_j,   i = 1, 2
    a_ij(x) = (sigma sigma^T)_ij = x_i (delta_ij - x_j)

Factorisation (spec, `verification.generator.diffusion_matrix`, 3 channels):
G_ik = sqrt(x_k) (delta_ik - x_i), k = 1..3, x3 = 1 - x1 - x2.

| parameter | value |
|---|---|
| theta_1 = theta_2 = theta_3 | 0.5 |
| theta | 1.5 |
| X_0, Y_0 | 0.05, 0.15 (so x3(0) = 0.80) |
| T | 1.0 |

Exact references at T = 1 (`analytic_moments.values_at_T`):

| quantity | value |
|---|---|
| mean x1 | 0.19949614339004582 |
| var x1 | 0.04920683840155012 |
| mean x2 | 0.2467327986641473 |
| var x2 | 0.0632228803034971 |
| allele_covariance = Cov(x1, x2) | -0.013431041141051772 |

## Numerical Scheme

- **Method**: Euler-Maruyama with truncated coefficients and a symmetrised (reflecting) boundary step.
- **dt**: 0.025 (`Nt = max(1, round(T/dt))`, `dt = T/Nt`)
- **num_paths**: 50000 for development; the harness also calls 200000.
- **seed**: 42, via `np.random.default_rng(seed)`
- **T**: 1.0
- **Milstein correction**: not applicable (`milstein_eligible: false`, Levy areas).
- **Expected strong order**: 0.5
- **Expected weak order**: 1.0 for smooth interior dynamics. The reflection contributes an
  O(sqrt(dt)) boundary bias that dominates at the contract step.
- **Reference for scoring**: analytic moments (`analytic_moments`, cross-checked by `verification.moment_ode`)

### The step

Carry the full 3-vector x = (x1, x2, x3). Per step n, with dW_n of shape (num_paths, 3):

    s      = sqrt(max(x, 0))                                    # coefficient truncation, per component
    drift  = (theta_vec - theta * x) / 2                        # sums to zero over k
    noise  = s * dW_n  -  x * sum_k (s_k dW_n,k)                # = G(x) dW_n; sums to zero over components
    x      = x + drift * dt + noise
    x      = |x|                                                # symmetrised Euler: reflect at each face
    x      = x / sum(x)                                         # restore x1 + x2 + x3 = 1

Return `terminal_paths = x[:, :2]`.

## Implementation Notes

- **Why reflection**: with theta_k/2 = 1/4 in (0, 1/2), each face is attainable and instantaneously
  reflecting. Symmetrised Euler (the Bossy-Diop construction for CIR, applied per frequency) is the
  discrete analogue. The unreflected EM step preserves x1 + x2 + x3 = 1 exactly, because both drift
  and noise sum to zero over components. The reflection adds 2|x_k| of mass on an excursion, and the
  renormalisation removes it. Report in Results the fraction of steps in which a reflection fired.
  The brief asks that excursions not be hidden, and this count is the evidence.
- **Expected failure**: the plan-creator's 400k-path scoping run at dt = 0.025 measured
  mean x1 about +11.5%, var x2 about -7.9%, mean x2 about +4.4% and Cov about +1.3% against the
  references. Mean x1 starts at 0.05, near the face, so it misses the 5% mean gate. At dt = 0.0125
  the mean x1 bias was still +8.1%, the slow O(sqrt(dt)) decay of a boundary error. Report the
  numbers honestly. Do not change dt (the contract fixes it) and do not clip instead of reflecting.
  This plan is the problem-coordinate cross-check and the expected-fail baseline.
- **Increments**: when `dW` is supplied it has shape `(num_paths, Nt, 3)`, and channel k is the
  spec's channel k. Use it exactly, with `Nt` from its shape and no other randomness.
- **Simplex constraint (gated)**: after the reflect-and-renormalise step every x_k >= 0 and the
  components sum to 1. Check `x1 + x2 <= 1` at ulp level, and if needed set `x2 = min(x2, 1 - x1)`
  as a roundoff guard, reported in Results.
- **Functionals**: `functionals["allele_covariance"] = np.cov(x1, x2, ddof=1)[0, 1]`, plus
  `functional_se["allele_covariance"] = std((x1-m1)*(x2-m2), ddof=1)/sqrt(num_paths)`.
- **Two path counts**: 200000 and 50000 at the same seed give different estimates naturally.
- **Dynkin hook**: support `observables` with trapezoid path integrals of phi(x) on the 2-column state.

## Results

Run: `uv run python workspace/sde_wright_fisher_mutation/plans/3-euler-maruyama-reflected/solver.py`
(dt = 0.025, Nt = 40, T = 1, seed = 42). Terminal state is (x1, x2), shape (num_paths, 2).

| quantity | exact | 200000 paths | rel err | 50000 paths | rel err |
|---|---|---|---|---|---|
| mean x1 | 0.199496 | 0.222065 | +11.31% | 0.221373 | +10.97% |
| mean x2 | 0.246733 | 0.258202 | +4.65% | 0.259184 | +5.05% |
| var x1 | 0.049207 | 0.047995 | -2.46% | 0.047766 | -2.93% |
| var x2 | 0.063223 | 0.058394 | -7.64% | 0.058479 | -7.50% |
| allele_covariance | -0.013431 | -0.013815 (se 1.0e-4) | +2.86% | -0.013833 (se 2.1e-4) | +2.99% |

empirical_mean (200000) = [0.222065, 0.258202]; empirical_variance (200000) = [0.047995, 0.058394].

- Mean x1 misses the 5% mean gate (+11.3%) and mean x2 sits at the gate edge (+4.6% at 200000,
  +5.0% at 50000). The variances and the covariance are inside their tolerances. This is the expected
  O(sqrt(dt)) boundary bias of the reflected scheme, as the plan anticipated; dt was not changed.
- Reflection fired on 7.6% of (path, step) pairs (any component negative before |x|).
- Roundoff guard `x2 = min(x2, 1 - x1)` fired on 0 paths. Terminal states are finite and on the simplex.
- Both hooks confirmed: explicit `dW` of shape (n, Nt, 3) is consumed with dt = T/Nt, and a one-entry
  `observables` dict returns a (num_paths,) path integral.
- The two path counts differ and agree within sampling noise.

## Evaluation

<metrics>
kind: sde
score: 8
certified: false
provenance: analytic
estimated_rel_error: 0.1097
error_is_estimate: false
observed_order: 0.4285
observed_order_se: 0.0128
order_floor: 0.5000
order_band: one-sided below the declared floor (an overshoot is flagged, not failed)
strong_rel_err: 0.4712
strong_rel_err_se: 3.525e-03
strong_rel_err_component: 0
design_order: 0.5000
scheme_family: euler-maruyama
invariants_ok: true
constraints_ok: true
cross_check_ok: unavailable
functionals_ok: true
invariant_max_drift: 4.288e-03
invariant_worst_headroom: 0.3677
reference_outcome: validated
mean_rel_err: 0.1097
variance_rel_err: 0.0750
functional_name: allele_covariance
functional_rel_tol: 0.1000
functional_rel_error: 0.0148
functional_bias_rel: 2.463e-05
functional_se_rel: 0.0148
functional_limited_by: sampling
moment_bias_binding: mean
moment_bias_frac_tol: 2.3799
moment_bias_actionable: true
order_check: true
mc_se_rel: 7.565e-03
resolved: true
ci_mult: 2.0000
resolution_evidence: not_used_as_accuracy_evidence
solver_sha256: a16249a05e4ee32df5fb4c982716779c79e5f5bc091b0b4cfbbe3e2bdeb60ae7
solve_time_s: 0.2890
wall_time_s: 2.0100
cost_source: cpu
</metrics>

<review score=8>

**Score: 8/10**

Rubric row: "the variance passes; the mean did not". `certified: false`, bound by the rubric, not by a cap. No `agent_cap` applied: `solver.py` implements what `SOLUTION.md` describes (Euler-Maruyama, coefficient truncation, `|x|` reflection, renormalisation), and no clip hides an excursion.

### Numerical Accuracy
- provenance:              analytic  (reference route: analytic_moments, reference_outcome `validated`; `surrogate_ok: unavailable` only means the surrogate tier was not needed on Path A)
- mean_rel_err:            comp 0 (x1) 0.1097 +/- 2.0 x 0.0049 (se of the mean 9.77e-4 on 0.1995); comp 1 (x2) 0.0505 +/- 2.0 x 0.0044. Tolerance 0.05, family-wise multiplier 2.53. **Fails on x1.** x2 sits on the gate edge (0.0505 against 0.05, inside its own interval), so it is not a clean second failure
- variance_rel_err:        comp 0 0.0293 +/- 2.0 x 0.0073; comp 1 0.0750 +/- 2.0 x 0.0060. Tolerance 0.10. Both pass, x2 with 0.025 to spare
- mc_se_rel:               7.57e-03   resolved: true (CI width 0.0147 / 0.0120 against a 0.05 bar). **This is not an MC-inconclusive result.** More paths cannot fix the mean error, which is 22 standard errors wide
- functional_rel_error:    0.0148 against functional_rel_tol 0.10 (bias 2.46e-05 + sampling 0.0148 -> limited by sampling, binding functional allele_covariance). Gate passes with large margin
- observed_order:          0.428 +/- 0.013 (expected 0.5, one-sided below the floor). `orders_ok: true`. Median-based estimate 0.447. The shortfall of 0.07 is small and the band judges it acceptable. It is consistent with a boundary-limited rate
- weak_order:              0.466 (x1) / 0.739 (x2); `weak_order_out_of_band` on x1 (declared 1.0). Reported only, never scored on. It is not an accurate weak order, because the boundary term dominates
- strong_rel_err:          0.471 +/- 0.0035 at the graded dt (reverse-triangle bound 0.590). The spec declares no `strong_rel_err_max`, so this is not gated
- dynkin:                  not_run. The kernel skips it when the moments have already failed, because it cannot lift the score. This is a cost rule, not a pass and not a failure
- terminal_law:            not declared (`terminal_law: null` in the spec)
- shape:                   x1 skewness 1.238 +/- 0.009, excess kurtosis 0.861 +/- 0.033; x2 skewness 1.014 +/- 0.008, excess kurtosis 0.119 +/- 0.024. Reported for context
- constraints:             finite pass (drift 0), simplex pass (drift 0), `estimator_stability` pass (drift 4.3e-3 against bar 1e-2, headroom 0.37 decades). No gate violation. The solver's `reflection_fraction` of 7.6% and `roundoff_guard_fired: 0` match what the kernel saw
- richardson:              mean on x1 is not stable (shift 25 SE at p = 0.5); variance is stable
- resolution_evidence:     not_used_as_accuracy_evidence
- bound_by:                rubric -- the variance passes; the mean did not

### What the measurement says
The bias is a real discretization bias and it sits in the mean of the component that starts next to a face. The dt ladder (20000 paths, dt = 0.025 / 0.0125 / 0.00625) extrapolates the x1 mean at p = 0.5 to 0.1983, against the exact 0.1995. So the graded step carries about +11.9% of mean bias, 2.38 times the 5% tolerance, and the extrapolated limit lands within 0.6% of the truth. The scheme converges to the right answer, and slowly. The solver's own 400k-path scoping note (11.5% at 0.025, 8.1% at 0.0125) is consistent with this, and with an O(sqrt(dt)) boundary error. The variance bias at the graded step is only 0.19 of its tolerance. The allele covariance has almost no bias (2.5e-5 relative), because it is a centred second moment.

### Feedback for solver
- **The mean on x1 is the only blocker, and it is bias, not noise.** `resolved: true` and the error bar on the mean is about 0.5% against an 11% error, so do not raise `num_paths`. The graded `dt` is fixed by the contract, so halving it is not an option either. Assuming a rate of 0.5, getting under 5% by refinement would need a step near 0.004. The remedy has to be a scheme with less boundary bias at dt = 0.025.
- **Likely source, a hypothesis the kernel did not isolate.** Each reflection `x -> |x|` adds 2|x_k| of mass, and the following `x / x.sum()` rescales every component, including the interior ones, to remove it. That couples a face excursion into the other alleles' means. The run reflects on 7.6% of (path, step) pairs, and the mean starts at 0.05 so the x1 face is hit most often. Test it by reflecting only the offending component and returning the excess to the others, or by comparing against a projection that does not renormalise, and read the x1 mean bias at the ladder's three steps rather than at one.
- **If you want a plan that clears the gate, change the boundary treatment, not the step size.** Options consistent with the spec's rule that stepping is required: (a) a splitting in which each frequency's mutation-plus-diffusion sub-step is advanced by its exact squared-Bessel / CIR transition and the cross terms are handled in a second sub-step; or (b) a conditional-moment-matched step (`sde_manual.md` rule 0c): the spec's moment ODE closes exactly, so the first two conditional moments are available in closed form and the graded mean and variance become exact at every dt. A plan using either draws its own randomness, so it must declare `exact_sampling_components` and will read a near-zero strong order on the ladder. That is a declaration, not a defect. Note that the spec says terminal-law sampling is not allowed. A per-step transition is stepping, but the plan should say so explicitly.
- **x2 mean is at the gate edge (0.0505 against 0.05).** It would pass or fail on a different seed. Fixing x1 will most likely fix this too. Do not treat it as a separate defect.
- **Nothing to change in the contract plumbing.** `dW` of shape (n, Nt, 3) is consumed with `Nt = dW.shape[1]` and `dt = T/Nt`; reported moments agree with the kernel's recomputation to 7e-15; `ddof=1` is used; the observables hook works. The order ladder ran cleanly (0.428, band one-sided, `orders_ok: true`). Dynkin did not run only because the moments had already failed.
- **Formulator check:** nothing to report. The analytic route was declared, validated against the moment ODE, and used, so no surrogate was left on the table.
- **Role in the pool:** this plan was written as the problem-coordinates control and the expected-fail baseline. The measurement confirms that role: variance and covariance pass, the x1 mean fails by a factor of about 2.4 against its tolerance, and score 8 is the correct placement.

</review>
