phase: done
problem_type: sde
path: B
problem_spec: workspace/sde_aitsahalia_rate_hardened/problem_spec.json
single_family_pool: true
pool_findings: "gate raised no pool warning at plan time; after the refine cycle plan 3 became the same scheme as plan 1 (final gate: 'same scheme measured twice'), and plan 2 was re-declared milstein -> implicit, so all three plans now declare scheme_family implicit"
agreement_gate: "last compares (post-refine, current solver hashes): 1 vs 2 AGREE 1.109e-03 indep / 7.468e-03 shared seed (tol 0.01); 1 vs 3 AGREE 5.774e-03 indep / 2.649e-04 shared (tol 0.02); all implicit/implicit. Earlier 1 vs 2 (implicit/milstein, plan 2 still backward-Euler) DISAGREED 1.779e-02 -> agreement_cap 8, now superseded/stale"
best_plan: 3-lamperti-backward-euler
best_provenance: surrogate
plans:
  1-lamperti-trapezoidal:
    one-sentence: Lamperti transform to additive noise, half-implicit (theta=1/2) trapezoidal drift step, positivity-preserving.
    scheme_family: implicit
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 5.645e-03
    solver_sha256: 0ad844a3ed51befddbe1a6fbf9c9611f16ba3902bc2fd348c79a95ea992e4c9f
    state: winner
  2-drift-implicit-milstein:
    one-sentence: X-coordinate Milstein plus weak-2 cross term, trapezoidal drift-implicit root solve (refined from backward-Euler; was milstein family, now implicit).
    scheme_family: implicit
    iter: 2
    score: 10
    certified: true
    provenance: surrogate
    est_err: 1.32e-02
    bias_retry: true
    bias_retry_moment: mean
    solver_sha256: 14bf25fba4164857 (prefix; full hash in plan SOLUTION.md metrics)
    state: winner
  3-lamperti-backward-euler:
    one-sentence: (name stale) Lamperti transform plus trapezoidal drift step after refine from backward Euler; now identical in scheme to plan 1.
    scheme_family: implicit
    iter: 2
    score: 10
    certified: true
    provenance: surrogate
    est_err: 5.379e-03
    bias_retry: true
    bias_retry_moment: variance
    solver_sha256: f783e9807e3f2eb2fde50893b1d77cf94c59bee4f39fba65bb066efb3c73b777
    state: winner
