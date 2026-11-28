phase: done
problem_type: sde
path: B
problem_spec: workspace/sde_three_halves_vol/problem_spec.json
best_plan: 3-log-implicit-euler
best_provenance: manufactured_partial
ambiguities:
  - R10: 'problem.md says "Both are known exactly." without stating values; formulator derived E[1/V_T]=11.622786285052442, Var[1/V_T]=45.23510647598556 (1/V is CIR) and enforces them via gated martingale invariants'
plans:
  1-reciprocal-implicit-milstein:
    iter: 2
    score: 9
    agreement_cap: 8
    certified: false
    provenance: manufactured_partial
    est_err: 8.25e-03
    scheme_family: milstein
    bias_retry: true
    state: stopped  # plateau; resolved:false (stopped unresolved on V-variance, see REPORT)
  2-lamperti-implicit-euler:
    iter: 2
    score: 9
    agreement_cap: 8
    certified: false
    provenance: manufactured_partial
    est_err: 5.86e-04
    scheme_family: implicit
    bias_retry: true
    state: stopped  # plateau; resolved:false (stopped unresolved on V-variance, see REPORT)
  3-log-implicit-euler:
    iter: 2
    score: 9
    agreement_cap: 8
    certified: false
    provenance: manufactured_partial
    est_err: 1.844e-03
    scheme_family: implicit
    unresolved_retry: true
    state: stopped  # plateau
