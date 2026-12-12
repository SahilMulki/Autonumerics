---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_engel_chain/problem_spec.json
ambiguities:
  - "R11: '`terminal_paths`: 2-D numpy array of shape `(num_paths, 4)` — the 4 state components (X, Y, Z) at time T' — three names for four columns; formulator treated (X, Y, Z) as template residue and used the problem's own order (X1, X2, X3, X4)."
  - "R18: 'the harness gates the relative strong error sqrt(mean((X_num - X_exact)^2)) / sqrt(mean(X_exact^2)) over paths at < 10%' — unclear whether the mean is over the whole 4-vector or per component; formulator chose the whole-vector reading (per-component, X3 has an increment-only floor of sqrt(dt/2)=0.141 > 0.10, unpassable by any scheme)."
pool_findings: "pre-solve gate: no findings. Final gate warns plans 2 and 3 are the same scheme measured twice. After cycle 2 plan 3 rewrote itself from EM into the same map as plan 2 (identical update lines), so the pool holds two schemes, not three, and no EM control remains."
plans:
  1-conditional-expectation-taylor:
    one-sentence: "Exact Itô–Taylor step with each iterated integral replaced by its conditional expectation given the step increments (I_(1,2)->ab/2, I_(1,2,2)->a(b^2-h)/6, I_(2,2) exact)."
    iter: 2
    score: 8
    certified: false
    provenance: analytic
    est_err: 6.33e-02
    bias_retry: true
    bias_retry_moment: mean (moment_bias_frac_tol 9.6671) — solver judged it noise on an exactly-zero martingale mean; no code change
    state: stopped
    stop_reason: plateau (8 -> 8 at iter 2)
  2-milstein-ce-levy-area:
    one-sentence: "Multi-noise Milstein with exact diagonal term, Lévy area replaced by its conditional expectation zero, I_(1,2,2) term dropped."
    iter: 2
    score: 8
    certified: false
    provenance: analytic
    est_err: 6.37e-02
    bias_retry: true
    bias_retry_moment: mean (moment_bias_frac_tol 10.4664) — solver judged it noise; no code change
    state: stopped
    stop_reason: plateau (8 -> 8 at iter 2)
  3-euler-maruyama:
    one-sentence: "Plain vector Euler–Maruyama control (rewritten in cycle 2 into multi-noise Milstein with conditional-mean Lévy area; scheme_family re-declared milstein; code now identical to plan 2)."
    iter: 3
    score: 8
    certified: false
    provenance: analytic
    est_err: 6.37e-02
    bias_retry: true
    bias_retry_moment: variance (moment_bias_frac_tol 1.3905) — fixed by adding the diagonal Milstein term and conditional-mean Lévy area; X4 var err 14.2% -> 6.37%
    state: stopped
    stop_reason: plateau (8 -> 8 at iter 3)
best_plan: 2-milstein-ce-levy-area
best_provenance: analytic
best_decided_by: tie
certified_winner: none
---
