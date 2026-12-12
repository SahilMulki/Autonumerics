---
phase: done
problem_type: sde
path: B
problem_spec: workspace/sde_flux_form_fokker_planck/problem_spec.json
pool_findings: none (pool gate emitted no pool warnings)
single_family_pool: false
agreement_gate:
  - 1-weak2-taylor vs 2-lamperti-heun: AGREE (milstein / other), 8.932e-03 independent seeds, 3.392e-04 shared seed, worst tol 0.1, num_paths=100000 dt=0.04
  - 3-milstein-substepped vs 2-lamperti-heun: AGREE (milstein / other), 8.651e-03 independent seeds, 4.134e-04 shared seed, worst tol 0.1, num_paths=100000 dt=0.04
plans:
  1-weak2-taylor:
    one-sentence: Simplified weak-order-2 Taylor (Milstein + h^2 and dW*h terms) with M=2 Brownian-bridge substeps per graded step; declared milstein family.
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 5.621e-03
    agreed_with: 2-lamperti-heun
    state: await_solver
  2-lamperti-heun:
    one-sentence: Lamperti transform to additive noise, Heun predictor-corrector at M=2, tabulated inverse map back; declared family other.
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 5.829e-03
    agreed_with: 1-weak2-taylor, 3-milstein-substepped
    state: await_solver
  3-milstein-substepped:
    one-sentence: Plain Milstein with 0.25*D'(X)(dW^2-h) correction at M=16 Brownian-bridge substeps.
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 5.339e-03
    agreed_with: 2-lamperti-heun
    moment_bias_binding: variance
    moment_bias_frac_tol: 0.0220
    moment_bias_actionable: false
    state: await_solver
polish_cycle: not run (winner's moment_bias_actionable is false)
best_plan: 3-milstein-substepped
best_provenance: surrogate
---
