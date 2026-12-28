---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_jump_series_probit/problem_spec.json
ambiguities:
  - 'R20: "and then again with `num_paths=100000`, everything else unchanged" — no evaluation_thresholds key for a second graded path count; kernel evaluates only at num_paths=400000; carried in implementation_notes.'
  - 'R34: "They must differ ... A value that is identical at both counts is a constant, not an estimate, and fails." — harness-side two-count gate with no kernel key; carried as an explicit MUST in implementation_notes (probit and moments must be MC estimates).'
pool_findings: none (cli.py gate: ok, no findings)
plans:
  1-exact-conditional-stratified-cv:
    one-sentence: Exact-transition X and A; Brownian part integrated out of probit given A, exact Poisson-count stratification, pilot-fitted degree-7 per-count polynomial control variate.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.66e-02
    functional_rel_error: 9.959e-09
    state: winner
  2-milstein-cv:
    one-sentence: Milstein on X with 4 substeps per graded step, dt-independent jumps, probit with exact-mean control variate (W_T, A, A^2, W_T*A, W_T^2).
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.65e-02
    functional_rel_error: 1.032e-04
    state: certified-unshipped
  3-euler-maruyama:
    one-sentence: Euler-Maruyama with 4 substeps, dt-independent jumps, plain MC probit baseline.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.63e-02
    functional_rel_error: 1.284e-03
    state: certified-unshipped
ranker_decided_by: sqi
polish_cycle: not run (winner moment_bias_actionable false)
best_plan: 1-exact-conditional-stratified-cv
best_provenance: analytic
---
