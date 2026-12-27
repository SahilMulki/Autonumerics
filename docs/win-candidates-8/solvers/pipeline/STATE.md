---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_jump_damped_call/problem_spec.json
spec_gate: clean (check-spec exit 0); requirements 36/36 mapped
pool_findings: none (cli.py gate exit 0, no pool warnings)
plans:
  1-exact-transition-conditional-strat:
    one-sentence: Exact log-step for X and exact V; hinge by Black formula + summed jump count + FFT jump-size convolution + quadrature over 2nd-half vol pair + 2-D stratified 1st-half vol pair.
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 5.365e-03
    functional_rel_error: 6.708e-06
    solver_sha256_scored: ca15c685720fd8ce
    state: stopped
  2-milstein-conditional-cv:
    one-sentence: Milstein with 2 substeps per graded step; hinge by per-path Black formula summed over jump count plus a regression control variate with known means.
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 1.38e-02
    functional_rel_error: 4.311e-05
    solver_sha256_scored: 3b455ed5c672bb3e
    state: stopped
  3-euler-maruyama-pathwise-cv:
    one-sentence: Euler-Maruyama with 4 substeps per graded step; pathwise hinge read off simulated X with a control variate (discretised cross-check).
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 3.615e-03
    functional_rel_error: 2.705e-03
    solver_sha256_scored: 36243442fa6285a7
    state: stopped
ranker_decided_by: sqi
final_gate: ok, no findings
best_plan: 1-exact-transition-conditional-strat
best_provenance: analytic
---
