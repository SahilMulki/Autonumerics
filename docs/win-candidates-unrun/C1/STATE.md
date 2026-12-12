---
phase: running
problem_type: sde
path: A
problem_spec: workspace/sde_delay_additive_noninteger/problem_spec.json
spec_gate: "check-spec exit 0 (warning: reference check unavailable; Tier A rests on provenance, not validation)"
ambiguities:
  - R1: 'dX(t) = -a X(t - tau) dt + sigma dW(t) — drift is delayed (non-Markov in X(t)); drift_expression null and Dynkin disabled, so every plan caps at 9 uncertified.'
  - R22: 'compares them to its own ground truth — problem.md states no ground-truth values; formulator derived E[X(1)]=0.2605794270833333, Var[X(1)]=0.09522909691220237, cross-checked by direct DDE integration (1.2e-11 / 7.2e-6); kernel cannot validate a delay-equation moment, so provenance expected analytic_unvalidated.'
pool_findings: none (gate emitted no pool warnings; exact-transition plan already present)
plans:
  1-exact-gaussian-kernel:
    one-sentence: Exact Gaussian transition — X(T) = m(T) + sigma*sum(c_n dW_n + sqrt(r_n) xi_n) with Gauss-Legendre kernel weights, antithetic pairs; no discretisation error.
    iter: 2
    score: 9
    provenance: analytic_unvalidated
    est_err: 7.920e-04
    certified: false
    state: stopped
    stop_reason: plateau at 9 (iter 2, no improvement); 9 is the problem-class ceiling (Dynkin unavailable for a delay equation)

  2-trapezoidal-delay-substepped:
    one-sentence: Explicit trapezoidal (Heun) on delayed drift, linear-interpolated lag from ring buffer, M=8 substeps per graded step joined by Brownian bridge.
    iter: 2
    score: 9
    provenance: analytic_unvalidated
    est_err: 2.701e-04
    certified: false
    state: stopped
    stop_reason: plateau at 9 (iter 2, no improvement); 9 is the problem-class ceiling (Dynkin unavailable for a delay equation)

  3-euler-maruyama-substepped:
    one-sentence: Euler-Maruyama baseline with interpolated lag, M=100 substeps per graded step.
    iter: 0
    score: 0
    provenance: null
    est_err: null
    state: await_evaluator
---
