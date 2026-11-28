---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_clark_cameron/problem_spec.json
ambiguities:
  - R16: 'quote "whose last axis indexes the 2 independent noise sources" — problem.md does not say which index is W1; formulator chose dW[...,0] = W1 (drives U), dW[...,1] = W2 (drives S). Moments/Dynkin cannot detect a swap; only the pathwise harness can.'
  - R24: 'quote "the harness gates the relative strong error ... at < 2%" — carried as evaluation_thresholds.strong_rel_err_max = 0.02, but the kernel does not gate on it (ranking signal only); per-component vs joint norm unspecified, U is the binding component.'
  - R25: 'quote "A discretised scheme at the step dt is required." — no threshold key encodes the harness exclusion of sub-grid-exact solvers; carried in implementation_notes/milstein_correction; the kernel abstains rather than fails on such a solver.'
pool_findings:
  - 'terminal_law[0] (S ~ normal) not drawn by any plan via exact-transition. Not re-dispatched: grading is pathwise (R9), so a fresh draw from the law fails the harness; every plan already advances S exactly along the supplied increments (S_{n+1} = S_n + mu*dt + dW2_n) but none declares exact_sampling_components: 0.'
  - 'component 1 (U) conditionally tractable, no plan integrates it out. Not re-dispatched: conditional MC replaces the supplied path with fresh randomness and fails pathwise grading; exact integration from dW_sub is sub-grid stepping, which R25 excludes. Recorded as a pool-ceiling verification gap.'
  - 'plans 1 and 2 share scheme_family milstein; plan 3 (other, step-increment-only control) is the only different family.'
plans:
  1-levy-area-milstein-drift-corrected:
    one-sentence: Milstein with Levy area I_(2,1) assembled from dW_sub and mu*I_(0,1) replaced by its conditional mean 0.5*mu*dt*dW1; strong order 1.0.
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 1.42e-02
    strong_rel_err: 1.24e-02
    observed_order: 0.970
    state: stopped
  2-levy-area-milstein:
    one-sentence: Standard Milstein with Levy area I_(2,1) from dW_sub, omitting the mu*I_(0,1) term; strong order 1.0.
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 1.42e-02
    strong_rel_err: 1.24e-02
    observed_order: 0.970
    bias_retry: true
    bias_retry_moment: variance (moment_bias_frac_tol 0.2108)
    state: stopped
  3-step-increment-conditional-expectation:
    one-sentence: Control scheme using only step increments dW, iterated integrals replaced by conditional expectations (trapezoid on U); strong order 0.5, expected to miss the 2% gate.
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 1.42e-02
    strong_rel_err: 1.531e-01
    observed_order: 0.503
    state: stopped
winner: none certified (all capped at 9 by strong_gate_not_measured)
ranker_decided_by: tie
best_plan: 1-levy-area-milstein-drift-corrected
best_provenance: analytic
---
