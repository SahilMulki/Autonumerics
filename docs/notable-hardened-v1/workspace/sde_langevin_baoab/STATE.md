phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_langevin_baoab/problem_spec.json
best_plan: 3-exponential-euler
best_provenance: analytic_unvalidated
ambiguities:
  - R9: 'problem.md: "Compute the empirical means and variances of q(T) and p(T) at T = 1 by Monte Carlo and compare to the known per-component moments." Formulator carried exact per-component moments in analytic_moments / verification.moment_ode; the kernel reference check cannot pair per-component moments on a 2-D spec (applies_to_component), so the reference check reports unavailable and provenance is analytic_unvalidated.'
spec_findings:
  - 'gated invariant `shape` used `terminal_paths` (unbound in the kernel invariant scope) -> NameError, invariants_not_reported [shape], capped every plan at 9. Formulator re-dispatched once; expression is now `X.shape == (num_paths, 2)`; evaluates and passes on all three plans after re-evaluation.'
pool_findings: 'plans 1 and 2 are the same scheme after plan 2 took the bias-removal refine (BAOAB -> exact-rotation Strang splitting, re-declared strang-splitting); metrics identical to 4 digits. Pool is effectively two schemes. Path A, so no agreement gate.'
plans:
  1-exact-hamiltonian-splitting:
    one-sentence: Strang splitting with exact oscillator rotation half-steps and one exact friction/noise step on the supplied dW.
    iter: 2
    score: 9
    certified: false
    provenance: analytic_unvalidated
    est_err: 1.11e-02
    state: stopped
  2-baoab:
    one-sentence: Originally BAOAB; refined to exact-rotation Strang splitting (scheme_family strang-splitting) to remove 2.15% var-p / 3.1% mean-q bias.
    iter: 2
    score: 9
    certified: false
    provenance: analytic_unvalidated
    est_err: 1.11e-02
    state: stopped
  3-exponential-euler:
    one-sentence: Stochastic exponential Euler with step-averaged noise factor A^-1(E-I)B/h (var bias 5.5% -> 0.75%).
    iter: 2
    score: 9
    certified: false
    provenance: analytic_unvalidated
    est_err: 1.05e-02
    state: stopped
    note: stopped by conductor after improving 8 -> 9; evaluator found no remaining solver defect and both remaining caps (reference unavailable, Dynkin abstains) are structural, so a third cycle would re-score an unchanged file
