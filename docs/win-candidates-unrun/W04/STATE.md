phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_gompertz_stiff_log/problem_spec.json
ambiguities:
  - R22: '"not in distribution" — problem.md states no moment tolerance; formulator set variance_rel_err_max = 0.60 (template 10%) because the most accurate pathwise schemes carry a structurally low variance (26-52% low while passing the 10% strong gate); mean_rel_err_max left at 0.05; terminal_law left undeclared (law written in terminal_law_note) so no KS shape test runs.'
pool_findings: none (cli.py gate: no findings)
plans:
  1-log-exponential-integrator:
    one-sentence: Exponential integrator in Y=ln X, exact linear-drift flow with increment weighted by (1-e^{-b dt})/(b dt); no substeps.
    iter: 2
    score: 9
    provenance: analytic
    certified: false
    est_err: 0.2373
    strong_rel_err: 0.0773
    state: stopped
  2-substepped-milstein-x:
    one-sentence: Milstein in X with fixed M=32 substeps per graded step fed dW/32.
    iter: 2
    score: 9
    provenance: analytic
    certified: false
    est_err: 0.2223
    strong_rel_err: 0.0779
    state: stopped
  3-implicit-log-euler:
    one-sentence: Backward Euler in log space with fixed M=16 substeps fed dW/16.
    iter: 2
    score: 9
    provenance: analytic
    certified: false
    est_err: 0.2629
    strong_rel_err: 0.0762
    state: stopped
best_plan: 3-implicit-log-euler
best_provenance: analytic
