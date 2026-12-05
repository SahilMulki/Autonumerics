phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_geometric_asian_hardened/problem_spec.json
ambiguities:
  - R12: 'problem.md says no terminal-moment formula, grade is the two functionals; S(T) is GBM and has closed-form moments, encoded for Tier-A/Dynkin on terminal_paths only. Read as terminal moments not graded.'
  - R14: 'no spec field carries a functional reference value; functionals graded on dt-movement + sampling error; closed-form reference recorded under verification.functional_reference'
  - R16: 'second solve_sde call at num_paths=100000 (must differ but agree within sampling noise) is applied by the harness; no threshold key carries it; spelled out in implementation_notes'
pool_findings: none (gate clean; no exact-transition plan since grading.json exact_terminal_law_admissible false)
phase2b: not run (no winner had moment_bias_actionable true)
plans:
  1-ito-taylor-15-antithetic:
    one-sentence: Order-1.5 Ito-Taylor in S with antithetic pairs; trapezoidal ln S average.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 5.277e-04
    state: winner
  2-euler-maruyama:
    one-sentence: Plain Euler-Maruyama baseline, trapezoidal ln S average.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 6.130e-03
    state: certified
  3-milstein:
    one-sentence: Scalar Milstein, trapezoidal ln S average.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 5.325e-03
    state: certified
best_plan: 1-ito-taylor-15-antithetic
best_provenance: analytic
