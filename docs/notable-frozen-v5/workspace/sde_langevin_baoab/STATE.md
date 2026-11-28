phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_langevin_baoab/problem_spec.json
pool_findings:
  - terminal_law components 0,1 (normal) drawn by no plan. Not re-dispatched, because problem.md forbids sampling the exact terminal law (R21, R22). Verification gap, carried into REPORT.md.
plans:
  1-baoab-splitting:
    one-sentence: BAOAB Langevin splitting, dt=0.04, 100k paths.
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 1.06e-02
    state: stopped
    iter_note: plateaued
  2-stochastic-trapezoidal:
    one-sentence: Stochastic trapezoidal (Crank-Nicolson), dt=0.04, 100k paths.
    iter: 2
    score: 9
    certified: false
    provenance: analytic
    est_err: 7.09e-03
    state: stopped
    iter_note: plateaued
  3-euler-maruyama:
    one-sentence: Euler-Maruyama control, dt=0.04, 100k paths.
    iter: 2
    score: 4
    certified: false
    provenance: analytic
    est_err: 0.4324
    state: stopped
    iter_note: plateaued
best_plan: 2-stochastic-trapezoidal
best_provenance: analytic
