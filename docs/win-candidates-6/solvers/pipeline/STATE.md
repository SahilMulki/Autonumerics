---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_vol_mixture_quarters/problem_spec.json
ambiguities:
  - R29: '"solve_sde is called a second time with num_paths=100000 and the same dt, T and seed, and the two reported values of each quantity are compared." No evaluation_thresholds key for a second graded path count; 400000 is graded_num_paths, the 100000 call is described in implementation_notes and the kernel will not run it.'
  - R30: '"They must differ ... A value that is identical at both counts is a constant, not an estimate, and fails." No key expresses "must differ between path counts"; carried as a warning in implementation_notes that the hinge must be a per-path simulation average, not a deterministic quadrature. Unchecked by the evaluator.'
spec_gate: check-spec exit 0, no findings
pool_findings: none (cli.py gate exit 0 before any solver ran)
plans:
  1-exact-lognormal-conditional-cv:
    one-sentence: Exact lognormal X step on supplied dW, exact V from four sampled vols, hinge as conditional Black-Scholes-given-V average with degree-6 control variate on powers of V.
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 4.034e-03
    functional_rel_error: 9.986e-07
    resolved: true
    state: stopped
  2-milstein:
    one-sentence: Milstein on X with 4 Brownian-bridge substeps per graded step, exact V, plain payoff average for the hinge (discretised cross-check, strong order 1).
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 3.875e-03
    functional_rel_error: 0.0155
    observed_order: 1.0034
    resolved: true
    state: stopped
  3-euler-maruyama:
    one-sentence: Euler-Maruyama with 16 bridge substeps, exact V, plain payoff average for the hinge (baseline control, strong order 0.5).
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 3.976e-03
    functional_rel_error: 0.0155
    observed_order: 0.4810
    resolved: true
    state: stopped
round_2_note: no solver changed (hashes identical both rounds); plan 3 round-2 evaluator could not complete a kernel run under load and kept the round-1 block scored on the byte-identical solver.py
winner: none certified (Dynkin unavailable on every plan: (X,V) not Markov, generator null)
phase2b: not run (no certified winner)
rank_decided_by: sqi (over accuracy, structure only)
final_gate: ok, no findings (exit 0)
best_plan: 1-exact-lognormal-conditional-cv
best_provenance: analytic
---
