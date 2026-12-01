---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_langevin_baoab_hardened/problem_spec.json
pool_findings: none (cli.py gate: no findings)
common_mode_finding: all three plans capped at 8 uncertified by cross_moment.covariance (5% tol on Cov[q,p], terminal correlation ~0.054) being unresolved at the contract's 100000 paths; moments_ok=unavailable -> dynkin_ok not_run. Spec defect, not solver defect.
plans:
  1-strang-exact-rotation-ou:
    one-sentence: Strang splitting — exact half-step harmonic rotation, exact full-step OU friction+noise, exact half-step rotation.
    iter: 2
    score: 8
    certified: false
    provenance: analytic
    est_err: 1.11e-02
    state: stopped
  2-stochastic-rk4-wong-zakai:
    one-sentence: Classical RK4 on full drift with the step's Brownian increment held as constant forcing; non-splitting family.
    iter: 2
    score: 8
    certified: false
    provenance: analytic
    est_err: 1.06e-02
    state: stopped
  3-baoab:
    one-sentence: Standard BAOAB splitting; E[q] carries a -3.1% Verlet phase bias.
    iter: 2
    score: 8
    certified: false
    provenance: analytic
    est_err: 3.19e-02
    bias_retry: true (moment_bias_binding variance, frac_tol 0.2385; solver declined — raising Verlet to exact rotation reproduces plan 1)
    state: stopped
best_plan: 3-baoab
best_provenance: analytic
---
