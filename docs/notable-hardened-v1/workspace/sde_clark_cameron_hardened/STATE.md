---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_clark_cameron_hardened/problem_spec.json
ambiguities:
  - "R23: 'the harness gates the relative strong error sqrt(mean((X_num - X_exact)^2)) / sqrt(mean(X_exact^2)) over paths at < 2%' -- unclear whether pooled over both components or per component; encoded strong_rel_err_max = 0.02; formulator notes S is exact for any increment-consuming scheme so U binds either way and the reading does not change which schemes pass"
spec_findings: "all three plans capped at 8 by moments_ok=unavailable: spec terminal_law for U is null (Gaussian variance mixture, no implemented law); Dynkin skipped as a consequence; latent estimator_stability bar (0.01) fails on iid noise at 12000 paths (0.01097). Formulator-owned; conductor rules do not permit re-dispatching on an evaluator finding."
pool_findings: "Phase 1 gate clean. Final gate: plans 1 and 2 are the same scheme measured twice (plan 2 adopted plan 1's drift-coupling term in its cycle-2 bias retry); no third scheme requested since all plans were stopped and the spec caps any scheme at 8."
plans:
  1-milstein-levy-midpoint-drift:
    one-sentence: Milstein with Levy area I_(2,1) from dW_sub plus conditional-expectation drift-coupling term 0.5*mu*dt*dW1; predicted ~0.7% pathwise error.
    iter: 2
    score: 8
    certified: false
    provenance: analytic
    est_err: 7.350e-03
    state: stopped
  2-milstein-levy-subincrements:
    one-sentence: Standard Milstein with Levy area I_(2,1) built as an Ito left-point sum over dW_sub; predicted ~1.4% pathwise error.
    iter: 2
    score: 8
    certified: false
    provenance: analytic
    est_err: 7.350e-03
    bias_retry: true
    bias_retry_moment: variance (moment_bias_frac_tol 0.2131)
    state: stopped
  3-euler-maruyama:
    one-sentence: Euler-Maruyama control ignoring dW_sub; predicted ~8% pathwise error (expected to fail the 2% gate).
    iter: 2
    score: 8
    certified: false
    provenance: analytic
    est_err: 7.350e-03
    bias_retry: true
    bias_retry_moment: variance (moment_bias_frac_tol 0.3874)
    state: stopped
best_plan: 1-milstein-levy-midpoint-drift
best_provenance: analytic
best_decided_by: tie
winner_certified: false
---
