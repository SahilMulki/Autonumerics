phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_regime_corridor_call/problem_spec.json
ambiguities:
  - R36: 'two path counts "must differ ... and must agree to within the sampling noise the two counts imply" — no evaluation_thresholds key for the two-count consistency gate; carried as a solver obligation in implementation_notes'
  - R37: '(X, Tau) is not Markov without the hidden regime J, so no truthful verification.generator exists; Dynkin expected unavailable (caps all plans at 9); operator tied to problem.md via the regime-resolved moment ODE'
pool_findings: none (cli.py gate: no pool warnings)
plans:
  1-exact-chain-tau-law:
    one-sentence: Exact chain + exact log-step for X; hinge from the closed-form Tau law on the corridor (antithetic uniform proposal) times the conditional call price.
    iter: 2
    score: 9
    provenance: analytic
    est_err: 3.096e-03
    certified: false
    state: stopped  # plateaued at 9 (iter 2, no improvement); resolved: true, so no unresolved retry
  2-milstein-conditional-mc:
    one-sentence: Exact chain, Milstein on Brownian-bridge substeps (M=4); hinge by conditional MC over simulated paths with Tau in the corridor.
    iter: 2
    score: 9
    provenance: analytic
    est_err: 5.447e-03
    certified: false
    state: stopped  # plateaued at 9 (iter 2, no improvement); resolved: true, so no unresolved retry
  3-euler-maruyama-pathwise:
    one-sentence: Exact chain, Euler-Maruyama on substeps (M=4); hinge as the raw pathwise payoff average (independent check).
    iter: 2
    score: 9
    provenance: analytic
    est_err: 6.426e-03
    certified: false
    state: stopped  # plateaued at 9 (iter 2, no improvement); resolved: true, so no unresolved retry
no_winner: true  # no plan certified; every plan capped at 9 by dynkin_ok unavailable (spec gap R37)
polish_cycle: not run (Phase 2b fires only on a certified winner)
ranker_decided_by: sqi
best_plan: 1-exact-chain-tau-law
best_provenance: analytic
