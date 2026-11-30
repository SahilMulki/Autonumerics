---
phase: done
problem_type: sde
path: B
problem_spec: workspace/sde_three_halves_vol_hardened/problem_spec.json
ambiguities:
  - "R19: 'A discretised time-stepping scheme is required ... sampling it directly is not what this problem measures: declare the scheme you step with, and step with it.' Formulator excluded exact non-central chi-squared sampling; read as permitting a discretised scheme on the Ito-transformed CIR process X=1/V consuming the supplied increments (as -dW)."
  - "R23: 'They must differ ... and they must agree to within the sampling noise the two counts imply.' Both path counts carried (num_paths 50000, graded_num_paths 200000); no threshold key for the differ-and-agree check, recorded in implementation_notes only."
  - "R24: 'must each be within their own relative tolerance of the reference value' - reference not stated in problem.md; formulator derived E[1/V_T]=11.622786285052442, Var[1/V_T]=45.23510647598556 (CIR closed form) and recorded them in verification.functional_reference as documentation only; kernel grades the functionals by dt-ladder self-convergence."
pool_findings: none (cli.py gate printed no pool warnings)
plans:
  1-lamperti-strang:
    one-sentence: Lamperti coordinate Y=1/sqrt(V), exact drift half-flows around a constant-noise shift (Strang), dt=0.025, 200k paths.
    iter: 3
    score: 9
    certified: false
    provenance: manufactured_partial
    est_err: 2.285e-03
    functional: inv_var_variance 0.0112 / tol 0.1 (bias 2.82e-3, se 8.34e-3, limited_by both)
    resolved: false (no reference variance to resolve against)
    agreement_cap: 8
    bias_retry: true (round 2; moment variance, frac_tol 3.5668; solver changed nothing - Strang floor U>=0.94 truncates V tail, other orderings break the graded functionals)
    unresolved_retry: true (round 3; functional_limited_by both -> reduce dt bias and raise num_paths)
    state: stopped  # stopped unresolved (round-3 retry changed no solver; hash identical to scored file)
  2-quadratic-exponential-crn:
    one-sentence: Andersen QE on U=1/V driven by the supplied increments, moment-matched per step; round 2 replaced the quadratic fold with an exponential lower-tail continuation (DELTA=0.6).
    iter: 3
    score: 9
    certified: false
    provenance: manufactured_partial
    est_err: 0.0119
    functional: inv_var_variance 8.294e-03 / tol 0.1 (bias 3.63e-5, se 8.26e-3, limited_by sampling)
    resolved: false (no reference variance to resolve against)
    agreement_cap: 8
    bias_retry: true (round 2; moment mean, frac_tol 1.8370 -> 0.52 on mean; binding now variance 4.3345)
    unresolved_retry: true (round 3; functional_limited_by sampling -> raise num_paths)
    state: stopped  # stopped unresolved (round-3 retry changed no solver; hash identical to scored file)
  3-trapezoidal-milstein:
    one-sentence: Round 2 rewrite - drift-implicit trapezoid in the Lamperti coordinate Y=1/sqrt(V), closed-form positive root (scheme_family milstein -> implicit).
    iter: 3
    score: 9
    certified: false
    provenance: manufactured_partial
    est_err: 7.465e-03
    functional: inv_var_variance 8.390e-03 / tol 0.1 (bias 7.57e-5, se 8.31e-3, limited_by sampling)
    resolved: false (no reference variance to resolve against)
    agreement_cap: 8
    bias_retry: true (round 2; moment variance, frac_tol 5.9510 -> graded variance bias ~-4% to +0.6%)
    unresolved_retry: true (round 3; functional_limited_by sampling -> raise num_paths)
    state: stopped  # stopped unresolved (round-3 retry changed no solver; hash identical to scored file)
agreement_gate (live, round 2 solver hashes):
  1-vs-2: DISAGREE (exit 2) other/quadratic-exponential; V moment-space 0.662 indep / 0.705 shared vs tol 0.1; functional inv_var_variance 3.61e-03 rel = 0.30 sigma (agree)
  1-vs-3: DISAGREE (exit 2) other/implicit; V moment-space 0.471 / 0.537 vs tol 0.1; functional inv_var_mean 5.78e-04 = 0.16 sigma (agree)
  2-vs-3: INCONCLUSIVE (exit 3) quadratic-exponential/implicit; V moment-space 0.255 / 0.186 vs tol 0.1; functional inv_var_variance 2.55e-03 = 0.22 sigma (agree)
best_plan: 3-trapezoidal-milstein
best_provenance: manufactured_partial
certified_winner: none (all plans 9, agreement_cap 8)
decided_by: sqi
phase2b: not run (no certified winner)
---
