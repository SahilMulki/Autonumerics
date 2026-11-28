---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_wright_fisher_mutation/problem_spec.json
pool_findings: none (cli.py gate: no pool warnings)
best_plan: 1-beta-moment-matched
best_provenance: analytic
ranker_decided_by: sqi
phase_2b: not_run (winner has no moment_bias_actionable)
plans:
  1-beta-moment-matched:
    one-sentence: Per-step Beta draw matching the exact one-step conditional mean and variance, dt=0.04 (25 steps), support-preserving.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 2.922e-03
    state: winner
  2-milstein-reflected:
    one-sentence: Scalar Milstein with bounded correction 0.25σ²(1−2X)(dW²−dt), reflected into [0,1] each step.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 2.90e-02
    state: certified (runner-up)
  3-euler-maruyama-projected:
    one-sentence: Euler–Maruyama with per-step projection onto [0,1]; control plan, expected to miss the 5% mean gate.
    iter: 1
    score: 8
    certified: false
    provenance: analytic
    est_err: 8.17e-02
    state: await_solver
    note: left unfinished — loop exited on certified plans after round 1
---
