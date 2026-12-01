---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_langevin_baoab_hardened/problem_spec.json
pool_findings: >-
  Phase-1 gate reported no pool warnings. After cycle 2, plan 3 (BAOAB) rewrote its Verlet
  sub-flow as an exact rotation (H(h/2) O(h) H(h/2), re-declared strang-splitting) and became
  the same map as plan 2: identical moments to all printed digits at seed 42. The final pool is
  effectively two schemes, and no BAOAB solver survives in it (the cycle-1 file is kept as
  plans/3-baoab/solver.baoab_iter1.py).
plans:
  1-exponential-midpoint:
    one-sentence: Exact matrix-exponential drift propagator with the supplied increment injected at the half-step, Z+ = expm(Ah)Z + expm(Ah/2) b dW.
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 1.08e-02
    state: stopped
  2-rotation-ou-splitting:
    one-sentence: Symmetric splitting, exact harmonic rotation / friction-noise OU step driven by supplied dW / rotation.
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 1.11e-02
    state: stopped
  3-baoab:
    one-sentence: Standard BAOAB Langevin splitting (Verlet kicks/drifts around the friction-noise O step); rewritten in cycle 2 to exact-rotation Strang splitting.
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 1.11e-02
    bias_retry: true
    bias_retry_moment: variance (moment_bias_frac_tol 0.2385 -> field cleared to mean 0.0142, not actionable)
    state: stopped
best_plan: 1-exponential-midpoint
best_provenance: analytic
---
