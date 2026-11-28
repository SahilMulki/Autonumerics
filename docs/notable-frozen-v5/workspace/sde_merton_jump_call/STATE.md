---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_merton_jump_call/problem_spec.json
ambiguities:
  - 'R19 "and then again with `num_paths=100000`, everything else unchanged" — no evaluation_thresholds key for a second graded path count; recorded in solver_contract only, kernel does not run it'
  - 'R28 "this problem has no terminal-moment formula, so the quantity of interest below is the whole grade." — call_price is the gated functional; exact terminal moments (closed via moment_ode) declared as supporting Tier-A evidence at 5%/10%'
  - 'R33 "They must differ ... and they must agree to within the sampling noise the two counts imply." — same gap as R19; recorded in solver_contract'
  - 'R34 "A value that is identical at both counts is a constant, not an estimate, and fails." — same gap as R19'
  - 'R36 "sigma X dW + X dJ" — kernel generator is local; verification.generator holds a moment-equivalent diffusion pair exact on phi=X, X^2 only; dynkin test functions restricted to those'
pool_findings: none (cli.py gate: ok, no findings)
spec_fixes:
  - after iter 1 all three plans had dynkin unavailable (300 s timeout). Conductor diagnosed a (M,M) broadcast in sandbox._generator_nd for d=1 with test functions "X"/"X**2"; formulator re-dispatched once and rewrote verification.dynkin_test_functions per-component; check-spec clean. Solvers unchanged; plans re-evaluated without incrementing iter.
plans:
  1-milstein-cv:
    one-sentence: Scalar Milstein on the diffusion with multiplicative jumps at step ends; call price with X_T control variate whose scheme mean is known exactly.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 5.66e-03
    functional_rel_error: 1.69e-03
    dynkin_ok: true
    sqi: 0.583
    state: winner
  2-weak-order2-taylor:
    one-sentence: Kloeden-Platen simplified order-2.0 weak Taylor scheme with same jump handling; plain MC price.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 4.81e-03
    functional_rel_error: 1.98e-03
    dynkin_ok: true
    sqi: 0.582
    state: certified
  3-euler-maruyama:
    one-sentence: Plain Euler-Maruyama with same jump handling; plain MC price (discretised baseline).
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 5.70e-03
    functional_rel_error: 2.12e-03
    dynkin_ok: true
    sqi: 0.559
    state: certified
polish_cycle: not run (winner moment_bias_actionable: false)
ranker_decided_by: sqi
best_plan: 1-milstein-cv
best_provenance: analytic
---
