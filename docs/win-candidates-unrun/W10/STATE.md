---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_cir_integrated_bond/problem_spec.json
ambiguities:
  - R19: '"this problem has no terminal-moment formula, so the quantity of interest below is the whole grade." — CIR terminal moments/law are closed-form; encoded as defence-in-depth state checks; grade rests on functionals["bond"] (rel_tol 1e-4, gated).'
  - R22: '"solve_sde is called a second time with num_paths=100000 and the same dt, T and seed" — no evaluation_thresholds key for a second call; carried in implementation_notes, not kernel-gated.'
  - R23: '"They must differ ... and they must agree to within the sampling noise the two counts imply." — same gap as R22; implementation_notes only, not kernel-gated.'
pool_findings: none (cli.py gate: ok, no findings)
plans:
  1-exact-chi2-substep-cv:
    one-sentence: Exact non-central chi2 transition on 8 substeps per graded step, trapezoid integral, 3-term control variate with exact CIR moments.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 7.146e-04
    functional_rel_error: 1.699e-05
    state: winner-eligible
  2-exact-chi2-bessel-bridge-cv:
    one-sentence: Exact chi2 at graded points, closed-form Bessel-bridge conditional discount per step (no quadrature bias), same control variate.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 2.164e-03
    functional_rel_error: 1.783e-05
    state: winner
  3-milstein-truncated-cv:
    one-sentence: Full-truncation Milstein, 32 Brownian-bridge substeps per graded step, same control variate.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.813e-03
    functional_rel_error: 4.345e-05
    state: winner-eligible
polish_cycle: not run (winner moment_bias.actionable false)
best_plan: 2-exact-chi2-bessel-bridge-cv
best_provenance: analytic
---
