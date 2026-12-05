---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_merton_jump_call_hardened/problem_spec.json
spec_gate: "check-spec exit 0, no findings"
ambiguities:
  - "R14: 'and then again with num_paths=100000, everything else unchanged' -- no spec field for a second graded call; graded_num_paths=400000, two-count rule in implementation_notes; kernel cannot enforce it."
  - "R22: 'this problem has no terminal-moment formula, so the quantity of interest below is the whole grade' -- call_price is the gated functional; formulator notes the first two moments DO close exactly and declared them as supporting Tier-A evidence (has_analytic_solution: true)."
  - "R27: 'They must differ ... and they must agree to within the sampling noise the two counts imply' -- harness-side two-count test, recorded in implementation_notes only; kernel cannot enforce it."
pool_findings: "cli.py gate: no pool warnings (exact law inadmissible per grading.json; scalar, no barrier)"
plans:
  1-milstein-control-variate:
    one-sentence: Scalar Milstein on the diffusion with continuous-time compound-Poisson jumps; control variate on X_T for the price.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 6.784e-03
    functional_rel_error: 1.691e-03
    state: await_solver
  2-weak-order2-taylor-antithetic:
    one-sentence: Simplified weak order-2 Ito-Taylor step with continuous-time jumps and antithetic Brownian pairs.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 4.302e-03
    functional_rel_error: 1.247e-03
    state: winner
  3-euler-maruyama:
    one-sentence: Plain Euler-Maruyama with continuous-time jumps, no variance reduction (baseline cross-check).
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 5.464e-03
    functional_rel_error: 2.130e-03
    state: await_solver
polish_cycle: "not run -- winner's metrics carry no moment_bias_actionable field (functional bias 1.5e-08)"
final_gate: "cli.py gate exit 0, no findings"
best_plan: 2-weak-order2-taylor-antithetic
best_provenance: analytic
---
