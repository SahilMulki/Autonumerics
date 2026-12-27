---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_variance_damped_call/problem_spec.json
ambiguities:
  - "R33: 'They must differ — two Monte-Carlo estimates taken at different sample sizes do — and they must agree to within the sampling noise the two counts imply. A value that is identical at both counts is a constant, not an estimate, and fails.' — both counts carried (num_paths 100000, graded_num_paths 400000); no spec key for the cross-count check, so it is written into implementation_notes as a solver obligation"
pool_findings: none (cli.py gate: ok, no findings)
plans:
  1-exact-two-latent-conditional:
    one-sentence: Exact conditional-lognormal X step + exact V; hinge by conditioning on the first two vol draws with the second half integrated out via a G(A) table (~5000x variance cut).
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.30e-02
    functional_rel_error: 2.10e-04
    state: winner
  2-milstein:
    one-sentence: Scalar Milstein on X with M=2 Brownian-bridge substeps, exact V; hinge from simulated paths as an independent cross-check.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.33e-02
    functional_rel_error: 1.47e-02
    state: certified
  3-euler-maruyama:
    one-sentence: Euler-Maruyama on X with M=8 bridge substeps, exact V; control plan.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.31e-02
    functional_rel_error: 1.47e-02
    state: certified
polish_cycle: not run (winner moment_bias_actionable false)
decided_by: sqi
best_plan: 1-exact-two-latent-conditional
best_provenance: analytic
---
