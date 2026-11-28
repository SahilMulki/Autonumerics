phase: done
problem_type: sde
path: B
problem_spec: workspace/sde_sis_epidemic/problem_spec.json
pool_findings: none (gate emitted no pool warnings)
agreement: 1-logit-strang-heun vs 2-strang-milstein-in-i AGREE, 1.351e-02 moment space (tol 0.05), families strang-splitting / milstein
plans:
  1-logit-strang-heun:
    one-sentence: Logit-coordinate Strang splitting, exact logistic half-flows, Heun on bounded drift plus additive noise.
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 7.517e-03
    agreed_with: 2-strang-milstein-in-i
    state: done
  2-strang-milstein-in-i:
    one-sentence: Strang splitting with exact logistic half-flows and Milstein noise step in I.
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 7.235e-03
    agreed_with: 1-logit-strang-heun
    polish_cycle: true
    polish_pre: {moment_bias_binding: mean, moment_bias_frac_tol: 0.2239}
    state: done
  3-logit-drift-implicit-euler:
    one-sentence: Backward-Euler on full logit-coordinate drift, Newton with bisection fallback.
    iter: 1
    score: 7
    certified: false
    provenance: surrogate
    est_err: 6.5e-02
    state: stopped-unfinished (another plan certified)
best_plan: 1-logit-strang-heun
best_provenance: surrogate
polish: {plan: 2-strang-milstein-in-i, moment_bias_binding_before: mean, frac_tol_before: 0.2239, frac_tol_after: 0.0862, outcome: accepted}
single_family_pool: false
