# REPORT — sde_kubo_oscillator_hardened

**Problem:** SDE (Kubo oscillator, Stratonovich, 2-component state, one noise channel, multiplicative linear noise). Path A (closed form).
**Winner:** `1-gauss-legendre-collocation` — score 10, certified, provenance **`analytic`** (closed-form moments, `reference_outcome: validated` against the spec's own moment ODE).

## Ambiguities (formulator's documented choices)
- **R8** — "The harness checks that the amplitude |X| of the sample you return is conserved on every path at the terminal time." No tolerance given; encoded as gated constraint `| |X(T)| - 1 | <= 1e-8` on every path in `verification.constraints`.
- **R23** — "a solver carrying no discretization error returns terminal states identical to rounding at all three. Such a run is **excluded** from the comparison rather than failed." No `evaluation_thresholds` key exists for exclusion; carried as an instruction in `implementation_notes`. The kernel does not exclude an exact integrator (it would only abstain on the order study), so this rule is enforced by instruction and source audit, not by a gate.
- R21 (<1% strong error) is mapped, but problem.md does not say whether it is per component or on the whole state; the spec uses the worst component.

## Provenance
Score rests on the analytic moments (validated), not self-convergence.

## Plans
| plan | scheme | score | certified | provenance | est. rel err (moments) | strong err @ dt=0.04 (gate 1e-2) | observed strong order | iters |
|---|---|---|---|---|---|---|---|---|
| 1-gauss-legendre-collocation | 2-stage Gauss-Legendre (Padé(2,2) rotation), `implicit` | 10 | yes | analytic | 9.72e-3 | 6.3e-5 ± 7e-7 (~107x inside) | 1.90 ± 0.016 | 1 |
| 2-stratonovich-rk4-projected | RK4 on frozen increment + renormalise to \|X\|=1, `other` | 10 | yes | analytic | 9.84e-3 | 3.5e-4 ± 3.6e-6 (~20x inside) | 1.83 ± 0.015 | 1 |
| 3-ito-milstein-projected | Itô Milstein + projection, `milstein` | 9 | **no** | analytic | 3.39e-2 | **3.02e-2** (3x over gate) | 0.94 ± 0.012 | 1 |

All estimated errors are measured against the validated closed form (`error_is_estimate` not flagged). All three runs were MC-resolved (`mc_se_rel` ≈ 6.9e-3; none unresolved); the moment errors of the two winners (~1e-2) are at the sampling-noise level, not a scheme defect. Both strong-order readings exceed the one-sided 0.5 floor and are flagged `strong_order_above_band` (not scored).

## Winner functional / accuracy
The spec declares no gated functional, so the accuracy number is the pathwise strong error at the graded step: 6.3e-5 against `strong_rel_err_max` 1e-2. Amplitude drift max 1.9e-15 against the 1e-8 gate. Dynkin passed (z = 1.51, bar 2.43).

## Ranking
`rank` output: best `1-gauss-legendre-collocation`, **`decided_by: sqi`** (sqi 0.764 vs 0.722 for plan 2; both certified at 10 / analytic). The margin comes from accuracy headroom; this is a quality ordering, not a tie. Cost (solve 0.129 s vs 0.154 s) was not ranked on.

## Plan 3 (not certified)
Capped at 9 by `strong_gate_not_measured`: the kernel's strong error is 0.0302 ± 0.0002 (bound 0.0397) against 0.01. The plan was the declared Itô-calculus cross-check; the Milstein code is correct but order 1 at the contract dt = 0.04 cannot meet a pathwise 1% gate; the projection fixes amplitude, not phase error. Its mean/variance carry 0.60/0.44 of their tolerances as dt bias (`moment_bias_actionable: true`). Left unfinished because plan 1 certified; it is not a plateau. The evaluator suggested a cap of ≤7 would be defensible; none was applied (the kernel measured the miss).

## Phase 2b
Not run: the winner's `moment_bias_actionable` is false (`moment_bias_frac_tol` 2.9e-4, binding moment `mean`).

## Verification gaps
- Final `cli.py gate`: no findings; pool gate: no warnings.
- Dynkin and the moment checks all read the same formulator-built operator, so a mis-transcribed equation would pass unanimously; the closed form was validated against the spec's own moment ODE, not an independent source. The harness is the only spec-independent check.
- No gated functional declared; no terminal-law shape test (wrapped normal is not among implemented laws).
- Dynkin extrapolation order for one test function was assumed rather than measured (estimator limit, not solver).
- No cross-plan `compare` run (Path A; not required). Plans 1 and 2 are different families but not compared here.
- R23 exclusion of a zero-discretization-error run is not enforced by the kernel. Plan 1's source audit found `cos`/`sin` only in its `__main__` self-check, so it is not the exact flow.
- Plan 1's Padé(2,2) rotation is a rational step approximating the exact rotation; it has real discretization error (measured order 1.90).
