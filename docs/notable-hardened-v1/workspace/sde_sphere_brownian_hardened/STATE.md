---
phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_sphere_brownian_hardened/problem_spec.json
ambiguities:
  - "R8: 'The harness checks that every returned terminal state satisfies |X| = 1.' — no tolerance stated; formulator gated |X|=1 at 1e-6 on every terminal path."
  - "R9: 'Compute the empirical means and variances of X1(T), X2(T) and X3(T) at T = 1' — moments stored per component as mean_X/variance_X..mean_Z/variance_Z; the kernel's reference check cannot pair these keys (check-spec warning: reference check unavailable)."
spec_gate_warnings: none after second revision (initial warning "reference check unavailable" cleared)
pool_findings: none (cli.py gate emitted no pool warnings; no terminal_law, barrier or duplicate-scheme findings)
spec_defect: "all three plans scored 5 (certified false) on non-gate invariant estimator_stability (drift 11.9 / 5.7 / 6.8 vs bar 1e-2): the kernel reads component 0 (X1), whose exact mean is 0, and normalises by |mean(X1)|, so no correct solver can pass. Formulator re-dispatched once with this finding; it removed the invariant (kernel offers no component selector or absolute form); check-spec exit 0; all three unchanged solvers re-evaluated against the revised spec."
spec_revision_2: "after the invariant fix all three plans scored 9 (certified false, bound_by certification, reference_outcome unavailable). The kernel pairs moment_ode.{mean,variance}_{X,Y,Z}_from with analytic_moments per-component keys; formulator re-dispatched once, extended the moment ODE to all three components and declared the per-component _from keys; check-spec now 'ok: no findings'. Solvers unchanged; all three re-evaluated."
plans:
  1-noise-flow-splitting:
    one-sentence: Drift-free Stratonovich splitting into three exact rotation flows per noise direction with alternating order (weak order 2), stays on sphere to roundoff.
    iter: 2
    score: 10
    certified: true
    provenance: analytic
    est_err: 5.281e-03
    state: certified
  2-geodesic-exponential-map:
    one-sentence: Tangent-plane projection of each increment followed by exact great-circle rotation (exponential map), weak order 1.
    iter: 2
    score: 10
    certified: true
    provenance: analytic
    est_err: 5.142e-03
    state: certified
  3-projected-euler-maruyama:
    one-sentence: Euler-Maruyama on the Ito form with renormalisation onto the sphere each step; baseline cross-check.
    iter: 2
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.59e-02
    moment_bias_actionable: true (variance, 0.1682 of tol)
    state: certified
best_plan: 2-geodesic-exponential-map
best_provenance: analytic
ranker_decided_by: sqi
polish_cycle: not run (winner carries no moment_bias_actionable)
final_gate: ok, no findings
---
