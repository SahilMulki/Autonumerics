phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_kubo_oscillator/problem_spec.json
ambiguities:
  - R9: 'problem.md: "The harness checks that the sample you return has conserved it" — no tolerance/statistic given; formulator gated mean(X1^2+X2^2) at T within 0.10 of 1 (verification.constraints), no per-path amplitude gate'
  - R25: 'problem.md: a run carrying no discretization error is "excluded" from the comparison rather than failed — no spec field marks exclusion; kernel order study abstains instead; "discretised scheme required" carried in implementation_notes'
pool_findings: none (cli.py gate: ok, no pool warnings). Plan-creator omitted an exact-transition plan deliberately — problem.md requires a stepped scheme and excludes a run with no discretization error.
certification_ceiling: score.py caps every plan at 9 via strong_gate_not_measured (spec declares strong_rel_err_max 0.20; kernel sets strong_rel_err_gated False unconditionally), so no plan on this problem can reach certified true.
pool_findings_final: cli.py gate (final) warns plans/1-cayley-midpoint + plans/3-milstein are the same scheme measured twice — plan 3's bias-retry cycle rewrote Ito Milstein into the Cayley midpoint step (scheme_family milstein -> implicit, re-declared). Pool ended as two distinct schemes.
plans:
  1-cayley-midpoint:
    one-sentence: Stratonovich implicit midpoint (Cayley rational rotation), norm-preserving per path, strong order 1, dt=0.04.
    scheme_family: implicit
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 2.34e-02
    observed_order: 0.9628
    bound_by: strong_gate_not_measured
    state: stopped
  2-stochastic-heun:
    one-sentence: Was explicit Stratonovich Heun; bias retry replaced it with a 4-stage RK step on f*dt+g*dW (one shared dW), dt=0.04.
    scheme_family: other
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 1.02e-02
    observed_order: 1.9006
    bound_by: strong_gate_not_measured
    bias_retry: true (named mean, 0.7580 of tol -> variance 0.0052 of tol after)
    state: stopped
  3-milstein:
    one-sentence: Was Ito Milstein; bias retry rewrote it into the Cayley midpoint step (identical to plan 1), dt=0.04.
    scheme_family: implicit
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 2.34e-02
    observed_order: 0.9628
    bound_by: strong_gate_not_measured
    bias_retry: true (named variance, 0.9033 of tol -> mean 0.0722 of tol after)
    state: stopped
best_plan: 2-stochastic-heun
best_provenance: analytic
