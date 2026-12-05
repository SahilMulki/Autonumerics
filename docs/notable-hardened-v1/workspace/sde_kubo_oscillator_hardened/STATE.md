phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_kubo_oscillator_hardened/problem_spec.json
ambiguities:
  - R8: 'problem.md gives no tolerance for per-path amplitude conservation; formulator encoded gated constraint |(|X(T)|-1)| <= 1e-8 in verification.constraints'
  - R23: 'problem.md excludes runs with no discretization error; no evaluation_thresholds key exists, carried as solver instruction in implementation_notes'
pool_findings: none (cli.py gate: no findings, no pool warnings)
plans:
  1-gauss-legendre-collocation:
    one-sentence: 2-stage implicit Gauss-Legendre RK on the Stratonovich form driven by theta=a*dt+sigma*dW; preserves |X| to rounding, strong order 2.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 9.72e-03
    state: winner
  2-stratonovich-rk4-projected:
    one-sentence: Explicit RK4 on the per-step Stratonovich increment with |X| rescaling to 1 each step; strong order 2.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 9.835e-03
    state: winner
  3-ito-milstein-projected:
    one-sentence: Ito Milstein on the converted system (drift -0.5 sigma^2 X) with per-step |X| rescaling; order 1, misses the 1% pathwise gate (3.0%).
    iter: 1
    score: 9
    certified: false
    provenance: analytic
    est_err: 3.39e-02
    state: unfinished (loop exited on certified winner; strong_gate_not_measured cap, strong error 0.0302 vs 0.01)
best_plan: 1-gauss-legendre-collocation
best_provenance: analytic
