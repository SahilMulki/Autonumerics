---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_shock_cascade_call/problem_spec.json
ambiguities:
  - R30: 'terminal_paths columns labelled "(X, Y)" in the contract vs (log X, C) in the problem body; formulator encoded (log X(1), C(1)) and read X, Y as generic component names'
  - R42: 'two-count rule ("A value that is identical at both counts is a constant ... and fails") has no evaluation_thresholds key; recorded verbatim in solver_contract.two_count_check — the kernel will not fail a constant on this ground'
pool_findings: none (cli.py gate: ok, no findings)
plans:
  1-exact-lognormal-full-conditional-cv:
    one-sentence: Exact lognormal transition on log X with exact shock law for C; hinge with W and Z_4 integrated out, Z_1/Z_2 lattice summed exactly, exact-moment polynomial CV on R.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 4.804e-03
    functional_rel_error: 5.195e-07
    state: winner
  2-milstein-lattice-z4-conditional-cv:
    one-sentence: Scalar Milstein on X with M=4 substeps; Z_4 integrated out, lattice summed via 2-D table, tensor CV in W(1) and R.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 4.678e-03
    functional_rel_error: 3.699e-07
    state: winner
  3-euler-maruyama-pathwise-cv:
    one-sentence: Euler-Maruyama control plan, pathwise hinge payoff with linear CVs on independent drivers with exact means.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 4.808e-03
    functional_rel_error: 1.189e-03
    state: winner
ranker_decided_by: sqi (0.892 all three; separated only by residual 0.298 vs 0.297; accuracy saturated at 1.000)
phase2b: not fired (winner carries no moment_bias_actionable)
best_plan: 3-euler-maruyama-pathwise-cv
best_provenance: analytic
---
