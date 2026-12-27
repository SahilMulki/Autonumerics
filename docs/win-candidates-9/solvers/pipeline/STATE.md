phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_lattice_vol_call/problem_spec.json
ambiguities:
  - R35: 'two-path-count consistency rule (solve_sde re-called at num_paths=100000, values must differ yet agree within sampling noise) — no evaluation_thresholds key exists for a two-count gate, so the kernel cannot enforce it; carried as a hard trap in implementation_notes (every reported quantity, hinge included, must be a num_paths-dependent MC estimate); graded_num_paths=400000'
pool_findings:
  - 'gate warning: component 1 (V, integrated variance) conditionally tractable, no plan declares exact_sampling_components: 1. Not re-dispatched: V has zero diffusion and plan 1 already computes it by exact summation conditional on the vol draws (and integrates X out via conditional Black-Scholes); plan 1 deliberately leaves V undeclared so the kernel still measures the hinge step bias. A replacement plan would duplicate plan 1 with only a changed declaration.'
  - 'final gate: state_clip warning on plan 1 solver.py line 154 is a false positive (clamp on a categorical atom index, not the state).'
plans:
  1-conditional-lattice-collapse-cv:
    one-sentence: Exact lognormal X step + exact V summation; hinge by conditional Black-Scholes, 253-atom regime lattice summed out, stratified theta draws, polynomial CV in sum of thetas.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.526e-03
    functional_rel_error: 6.342e-06
    state: winner
  2-milstein-cv:
    one-sentence: Scalar Milstein on X with 4 bridge-filled substeps per graded step; hinge path-averaged with CV on X, V, XV, V^2, XV^2 (independent cross-check, no BS formula).
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 2.538e-03
    functional_rel_error: 2.811e-03
    state: await_solver
  3-euler-maruyama:
    one-sentence: Euler-Maruyama with 4 bridge-filled substeps, plain hinge average, no variance reduction (baseline).
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 2.538e-03
    functional_rel_error: 5.455e-03
    state: await_solver
best_plan: 1-conditional-lattice-collapse-cv
best_provenance: analytic
