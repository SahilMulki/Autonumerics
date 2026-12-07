---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_fractional_gbm_young/problem_spec.json
ambiguities:
  - 'R28: "`solve_sde` is called a second time with `num_paths=100000` and the same `dt`, `T` and `seed`" -- no evaluation_thresholds key carries a cross-path-count check; carried to the solver in implementation_notes and verification.invariants'
  - 'R29: "They must differ -- two Monte-Carlo estimates taken at different sample sizes do -- and they must agree to within the sampling noise the two counts imply." -- same gap; carried as a hard instruction to the solver (no constants, no caching across calls)'
plans:
  1-exact-fbm-stratified:
    one-sentence: Exact fBm on the dt grid mapped through S=exp(mu t + sigma B^H), with B^H(T) and the time-average direction stratified.
    iter: 2
    score: 9
    provenance: analytic
    est_err: 6.9e-06
    certified: false
    state: stopped
  2-conditional-mc-terminal:
    one-sentence: Stratified B^H(T) only (exact S(T)); avg from the closed-form conditional expectation given B^H(T).
    iter: 2
    score: 9
    provenance: analytic
    est_err: 1.7e-05
    certified: false
    state: stopped
  3-young-milstein:
    one-sentence: Young-Milstein on exactly sampled fBm with fixed substeps per graded step, plain sampling (discretised cross-check).
    iter: 2
    score: 9
    provenance: analytic
    est_err: 1.5e-03
    certified: false
    bias_retry: true  # moment_bias_binding variance, moment_bias_frac_tol 0.1575
    state: stopped
best_plan: 2-conditional-mc-terminal
best_provenance: analytic
---
