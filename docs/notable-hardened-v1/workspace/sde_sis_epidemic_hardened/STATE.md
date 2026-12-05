phase: done
problem_type: sde
path: B
problem_spec: workspace/sde_sis_epidemic_hardened/problem_spec.json
pool_findings:
  - "pre-solve gate: no pool warnings"
  - "post-polish: compare 1 vs 2 -> AGREE, BUT THE TWO PLANS ARE ONE MAP (shared-seed diff 1.475e-15, exit 3). The polish rewrote plan 2 into plan 1's map; the pool's second certified family is now illusory. Re-dispatching plan-creator for one third scheme."
agreement_gate_superseded: "(STALE - plan 2 solver changed) 1-logit-strang-heun (strang-splitting) vs 2-strang-milstein (milstein): AGREE, exit 0 — 1.609e-02 moment-space diff on independent seeds, 1.015e-02 shared seed, worst tol 0.05, num_paths=200000, dt=0.02; different families, counts as a circularity break"
plans:
  1-logit-strang-heun:
    one-sentence: Logit variable, exact logistic half-steps around a stochastic-Heun noise step (strang-splitting).
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 7.266e-03
    agreed_with: 4-log-milstein (live, AGREE exit 0, 4.329e-02 vs tol 0.05, families strang-splitting / milstein)
    state: winner (ranker decided_by tie; same map as plan 2)
  2-strang-milstein:
    one-sentence: Exact logistic half-steps around a Milstein noise step in I (milstein).
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 6.528e-03
    one_map_with: 1-logit-strang-heun
    state: certified (polish accepted)
    iter_after_polish: 2
    polish_post_moment_bias_binding: variance
    polish_post_moment_bias_frac_tol: 0.0862
    polish_accepted: true
    scheme_family_redeclared: milstein -> strang-splitting (Milstein noise sub-step replaced by logit-coordinate Heun)
    polish_cycle: true
    polish_pre_moment_bias_binding: mean
    polish_pre_moment_bias_frac_tol: 0.2239
    polish_pre_score: 10
  3-logit-implicit-euler:
    one-sentence: Drift-implicit Euler in the logit variable, solved by Newton (implicit).
    iter: 1
    score: 7
    certified: false
    provenance: surrogate
    est_err: 0.0656
    state: await_solver (left unfinished — another plan certified)
  4-log-milstein:
    one-sentence: Explicit unsplit Milstein in Z = log I (milstein); commissioned after the ONE MAP finding.
    iter: 1
    score: 9
    certified: false
    provenance: surrogate
    est_err: 3.33e-02
    agreed_with: 1-logit-strang-heun
    state: await_solver (left unfinished — another plan certified)
agreement_gate_live: "1-logit-strang-heun vs 4-log-milstein: AGREE exit 0, 4.329e-02 independent seeds / 3.748e-02 shared seed, tol 0.05, families strang-splitting / milstein"
best_plan: 1-logit-strang-heun
best_provenance: surrogate
