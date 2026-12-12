---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_hawkes_near_critical/problem_spec.json
ambiguities:
  - "R21: 'this problem has no terminal-moment formula, so the quantity of interest below is the whole grade' — formulator: the Hawkes moment hierarchy closes exactly, so exact means/variances are encoded; read as a statement about grading (only the two functionals E_N, E_lambda are scored); the 10% variance check is internal to the kernel only"
pool_findings: none (pre-solve gate: ok, no findings)
plans:
  1-exact-event-time-cv:
    one-sentence: Exact event-time simulation (Dassios-Zhao compensator inversion) with zero-mean control variate M = N(1) - Lambda.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 4.550e-03
    functional_rel_error: 5.318e-04
    state: winner-eligible (certified)
  2-heun-tau-leap-cv:
    one-sentence: Second-order Heun Poisson tau-leap, 8 substeps per graded step, own-step control variate.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 4.259e-03
    functional_rel_error: 5.299e-04
    state: winner (certified)
  3-exact-cluster-branching:
    one-sentence: Exact immigrant-offspring cluster (branching) simulation with plain sample mean.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.162e-03
    functional_rel_error: 2.075e-03
    state: winner-eligible (certified)
polish_cycle: not run (no moment_bias_actionable on the winner)
best_plan: 2-heun-tau-leap-cv
best_provenance: analytic
---
