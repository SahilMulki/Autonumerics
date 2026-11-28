---
phase: done
problem_type: sde
path: B
problem_spec: workspace/sde_aitsahalia_rate/problem_spec.json
ambiguities:
  - 'R28: "compare to the reference moments" — reference is the backward-Kolmogorov surrogate on [0.05, 10] (mean 0.7488676, var 0.0493644), cross-checked by the formulator against wider truncations (<5e-6 rel) and an independent fine-step MC in Z = X^(-1/2); the kernel''s 1.5x truncation guard widens below X=0 where the drift is singular and returns NaN while reporting surrogate_ok: true, so the guard is effectively not run and surrogate trust rests on the formulator''s study'
pool_findings: none (cli.py gate raised no pool warnings; no terminal_law, barrier, or conditionally tractable component declared)
single_family_pool: false
plans:
  1-lamperti-trapezoidal:
    one-sentence: Lamperti transform Z = X^(-1/2) (additive noise) with a drift-implicit trapezoidal step, dt=0.02, 200k paths; family implicit.
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 4.391e-03
    agreed_with: 2-drift-implicit-milstein
    state: winner
  2-drift-implicit-milstein:
    one-sentence: Drift-implicit Milstein directly in X with a per-step cubic solve (unique positive root), dt=0.02, 200k paths; family milstein.
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 1.84e-02
    agreed_with: 1-lamperti-trapezoidal
    state: await_solver
  3-drift-implicit-euler:
    one-sentence: Drift-implicit Euler baseline in X with the same cubic solve, no Milstein term, dt=0.02, 200k paths; family implicit.
    iter: 1
    score: 10
    certified: true
    provenance: surrogate
    est_err: 0.0196
    agreed_with: 2-drift-implicit-milstein
    state: await_solver
best_plan: 1-lamperti-trapezoidal
best_provenance: surrogate
---
