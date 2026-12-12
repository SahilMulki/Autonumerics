phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_double_barrier_monitoring/problem_spec.json
ambiguities:
  - "R11: 'terminal_paths ... the state at time T' — chose the unkilled X(T) on every path (moments mean 0.1, var 0.09, normal law)"
  - "R19: 'no terminal-moment formula, so the quantity of interest below is the whole grade' — survival graded alone as gated functional; unkilled X(T) moments declared only as path-generator evidence"
  - "R23: 'two estimates at different sample sizes ... must agree within sampling noise' — no threshold key exists; carried as solver obligation in implementation_notes"
pool_findings: none (cli.py gate: no findings; every plan declares a boundary_treatment)
plans:
  1-exact-endpoint-bridge:
    one-sentence: Exact Gaussian transition on the dt grid, then the exact double-barrier bridge survival probability from X_0 to X(T) averaged per path (conditional MC, M=1).
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.29e-02
    functional_rel_error: 2.278e-03
    state: winner
  2-em-bridge-kill:
    one-sentence: Euler-Maruyama with M=4 bridge substeps, per-substep uniform kill against the two single-barrier crossing probabilities.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.29e-02
    functional_rel_error: 4.439e-03
    state: await_solver
  3-em-continuity-correction:
    one-sentence: Euler-Maruyama with M=16 substeps, grid-point monitoring with barriers shifted inward by 0.5826*sigma*sqrt(h) (BGK continuity correction).
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.29e-02
    functional_rel_error: 1.68e-02
    state: await_solver
polish_cycle: not run (moment_bias_actionable false on winner)
best_plan: 1-exact-endpoint-bridge
best_provenance: analytic
