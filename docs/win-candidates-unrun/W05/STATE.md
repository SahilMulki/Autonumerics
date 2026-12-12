phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_dufresne_functional/problem_spec.json
pool_findings: none (cli.py gate: no findings)
spec_note: kernel takes num_paths from spec (evaluation_thresholds.num_paths=50000, spec beats agent); variance at excess kurtosis ~348 needs ~1.1e6 paths to resolve, so the moment check is MC-inconclusive for every plan — solvers have no lever.
plans:
  1-bridge-conditional-exponential:
    one-sentence: Exact GBM factor per supplied increment plus the bridge-conditional expectation of the constant-drift integral (4-pt Gauss-Legendre).
    iter: 2
    score: 6
    certified: false
    provenance: analytic
    est_err: 5.0e-04
    strong_rel_err: 8.44e-03
    resolved: false
    unresolved_retry: true
    unresolved_instruction: raise num_paths (functional_limited_by unavailable — no functional declared)
    state: stopped
    stop_reason: stopped unresolved
  2-strang-exact-gbm-factor:
    one-sentence: Strang splitting, half-steps of constant drift around exact GBM step, X <- P X + a dt (P+1)/2.
    iter: 2
    score: 6
    certified: false
    provenance: analytic
    est_err: 5.5e-04
    strong_rel_err: 8.44e-03
    resolved: false
    unresolved_retry: true
    unresolved_instruction: raise num_paths (functional_limited_by unavailable — no functional declared)
    state: stopped
    stop_reason: stopped unresolved
  3-milstein:
    one-sentence: Milstein control, refined in cycle 2 to Milstein + weak-order-2 Ito-Taylor terms (scheme_family milstein -> other).
    iter: 2
    score: 6
    certified: false
    provenance: analytic
    est_err: 8.3e-03
    strong_rel_err: 1.15e-02
    resolved: false
    unresolved_retry: true
    unresolved_instruction: raise num_paths (functional_limited_by unavailable)
    bias_retry: true
    bias_moment: variance (moment_bias_frac_tol 1.7618 -> 0.0566)
    state: stopped
    stop_reason: stopped unresolved
best_plan: 2-strang-exact-gbm-factor
best_provenance: analytic
decided_by: sqi (0.670 vs 0.669 — effectively a tie with plan 1)
