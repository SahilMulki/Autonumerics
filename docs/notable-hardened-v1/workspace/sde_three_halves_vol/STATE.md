phase: done
problem_type: sde
path: B
problem_spec: workspace/sde_three_halves_vol/problem_spec.json
ambiguities:
  - R10: 'quote "Both are known exactly." — exact E[1/V_T]=11.622786285052442, Var[1/V_T]=45.23510647598555 derived via CIR law of U=1/V; functionals field takes no exact reference, so they reach the kernel only via ungated martingale invariants; gated functional check is dt-ladder self-convergence'
  - R26: 'quote "They must differ ... and they must agree to within the sampling noise the two counts imply." — both path counts carried (graded_num_paths=200000, num_paths=50000) but no evaluation_thresholds key for the differ-and-agree test; recorded in implementation_notes, kernel does not check it'
pool_findings: none (gate emitted no pool warnings; exact-transition not admissible per grading.json)
plans:
  1-lamperti-strang-split:
    one-sentence: Strang splitting in Z=sqrt(1/V); exact drift half-steps, additive noise shift; scheme_family other.
    iter: 2
    score: 9
    certified: false
    provenance: manufactured_partial
    est_err: '9.96e-03 (functional; unchanged solver, bias retry made no change: V-variance bias is the positivity floor)'
    scheme_family: other
    functional_limited_by: sampling
    resolved: false
    moment_bias_actionable: true
    bias_retry: true
    agreement_cap: 8
    state: stopped
    unresolved_retry: true
  2-reciprocal-alfonsi-implicit:
    one-sentence: Alfonsi drift-implicit Milstein in Y=sqrt(1/V), closed-form positive root; scheme_family milstein.
    iter: 2
    score: 9
    certified: false
    provenance: manufactured_partial
    est_err: '8.45e-03 (functional; Strang rewrite, exact-ref err +0.3..0.8%)'
    scheme_family: strang-splitting
    functional_limited_by: sampling
    resolved: false
    moment_bias_actionable: true
    bias_retry: true
    agreement_cap: 8
    state: stopped
    unresolved_retry: true
  3-log-implicit-euler:
    one-sentence: Log-V implicit Euler with Newton-solved superlinear drift; scheme_family implicit.
    iter: 2
    score: 9
    certified: false
    provenance: manufactured_partial
    est_err: '1.58e-02 (functional; Strang+exact flow+Heun rewrite, exact-ref err -2.3..-2.7%)'
    scheme_family: strang-splitting
    functional_limited_by: both
    resolved: false
    moment_bias_actionable: true
    bias_retry: true
    agreement_cap: 8
    state: stopped
    unresolved_retry: true
agreement_gate:
  - 'LAST (after bias cycle) 1 vs 2: DISAGREE (exit 2) in V-moment space (4.9e-1; V var heavy-tailed/ungraded) BUT graded functional inv_var_variance agrees 0.24 sigma; families other / strang-splitting'
  - 'LAST 1 vs 3: INCONCLUSIVE (exit 3) V-moment 5.2e-2 straddles tol; functional differs 2.4 sigma within sampling; families other / strang-splitting'
  - 'LAST 2 vs 3: DISAGREE (exit 2) V-moment 6.0e-1; functional 3.26 sigma; same family strang-splitting / strang-splitting'
  - 'earlier (pre-rewrite, stale): 1v2, 1v3, 2v3 all INCONCLUSIVE'
notes: 'Plan 1 matches exact reference throughout; plans 2,3 were dt-biased then rewritten (Strang) and now match exact ref within gates. Kernel gated-functional check is ladder-relative (no exact-ref slot, R10). Certification ceiling 9 (one circularity break). agreement_cap 8 applied per conductor rule (V-moment disagreement); not a functional-space disagreement for 1v2.'
best_plan: 2-reciprocal-alfonsi-implicit
best_provenance: manufactured_partial
