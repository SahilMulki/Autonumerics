phase: done
problem_type: sde
path: B
problem_spec: workspace/sde_verhulst_logistic/problem_spec.json
pool_findings: none (cli.py gate printed no pool warnings)
single_family_pool: false
plans:
  1-pathwise-representation:
    one-sentence: Exact pathwise strong solution X0*Y/(1+b*X0*intY) with Y exact from supplied dW and intY by bridge conditional mean (8-pt quadrature).
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 6.553e-03
    agreed_with: 3-milstein
    state: await_solver
  2-lamperti-log-heun:
    one-sentence: Heun predictor-corrector on L=log X (additive noise), positive by construction.
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 1.06e-02
    agreed_with: 3-milstein
    state: await_solver
  3-milstein:
    one-sentence: Standard Milstein in X; cross-check family, misses the 3% pathwise gate (strong err 0.0752).
    iter: 1
    score: 9
    certified: false
    provenance: surrogate
    est_err: 4.59e-02
    state: await_solver
best_plan: 1-pathwise-representation
best_provenance: surrogate
ranker_decided_by: sqi (0.484 vs 0.484; effectively tied with 2-lamperti-log-heun)
polish_cycle: not run (winner has no moment_bias_actionable)
