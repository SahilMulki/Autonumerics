phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_geometric_asian/problem_spec.json
ambiguities:
  - 'R10: "Both are known in closed form." — formulator derived ln A ~ N(ln X_0 + (r - sigma^2/2)T/2, sigma^2 T/3) (call 5.5468, Var[A] 140.17) in functional_reference; spec vocabulary has no field for the kernel to read a functional reference, so gates may be checked only across the dt ladder'
  - 'R18: "this problem has no terminal-moment formula, so the quantity of interest below is the whole grade" — analytic_moments/terminal_law of S(T) carried as additional evidence; gated criterion remains evaluation_thresholds.functionals'
  - 'R23: "They must differ ... and they must agree to within the sampling noise the two counts imply." — carried as 400000/100000 path counts plus no-caching note; no evaluation_thresholds key exists for the two-count test'
pool_findings: none (gate: no pool warnings)
plans:
  1-milstein-bridge-cv:
    one-sentence: Milstein steps on S, trapezoid+bridge-corrected integral of ln S, control variate on discounted S(T).
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 5.325e-03
    state: winner
  2-log-euler-bridge:
    one-sentence: Log-Euler (exact per-step law) with bridge-corrected trapezoid integral, plain MC.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 1.168e-03
    state: winner
  3-euler-maruyama-trapezoid:
    one-sentence: Plain Euler-Maruyama with trapezoid rule on grid nodes, discretised baseline.
    iter: 1
    score: 8
    certified: false
    provenance: analytic
    est_err: 6.130e-03
    state: unfinished (another plan certified)
best_plan: 1-milstein-bridge-cv
best_provenance: analytic
