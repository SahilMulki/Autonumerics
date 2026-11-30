---
phase: running
problem_type: sde
path: A
problem_spec: workspace/sde_wright_fisher_mutation_hardened/problem_spec.json
spec_gate: "check-spec exit 0; warning: reference check unavailable (no claimed moment pairs with a declared mean_from/variance_from) -> Tier A rests on provenance, expect analytic_unvalidated"
ambiguities:
  - R9: 'sigma factorisation and channel count left to the solver; formulator fixed noise_dimension = 3 (standard K-allele factorisation sigma_ik = (delta_ik - x_i) sqrt(x_k)); 2-channel plans ignore the third channel, 4+ channels unsupported on the CRN ladder'
  - R12: 'per-component 2-D closed-form moments carried (mean_X/variance_X/mean_Y/variance_Y) but the spec-time reference check cannot pair them with the moment ODE -> provenance expected analytic_unvalidated, not analytic'
  - R28: 'allele_covariance 10% tolerance carried as functionals.allele_covariance {rel_tol 0.10, gate true}; exact value in analytic_moments.covariance_XY, but the kernel may grade the functional on ladder convergence rather than against the reference'
  - R30: 'harness differ-but-agree check between the num_paths=50000 and graded_num_paths=200000 calls has no evaluation_thresholds key; the kernel is not known to run it'
pool_findings: "cli.py gate after plan-creator: no pool warnings (no terminal_law, no conditionally tractable component, no barrier finding, no duplicate pair); plan-creator: grading.json forbids exact-law sampling, no component integrable out"
plans:
  1-geodesic-sphere-weak2:
    one-sentence: Exact great-circle rotation of Brownian motion on the unit sphere in y = sqrt(x), driven by the 3-channel dW, angle scaled by (1 - dt/48) for weak order 2 (scheme_family other).
    iter: 1
    score: 9
    provenance: analytic_unvalidated
    est_err: 9.120e-03
    certified: false
    functional_rel_error: 0.0155  # allele_covariance, tol 0.10, limited_by sampling
    observed_order: 0.4951
    bound_by: certification (Tier A- unavailable reference check)
    state: await_solver
  2-projected-em-sphere:
    one-sentence: Euler-Maruyama step of the sphere SDE dy = -y/4 dt + (1/2)(I - yy^T)dW, renormalised onto |y| = 1 each step, mapped back by x = y^2.
    iter: 1
    score: 9
    provenance: analytic_unvalidated
    est_err: 6.997e-03
    certified: false
    functional_rel_error: 0.0156  # allele_covariance, tol 0.10, limited_by sampling
    observed_order: 0.4952
    bound_by: certification (Tier A- unavailable reference check)
    state: await_solver
  3-levy-free-milstein-reflected:
    one-sentence: Milstein in the original x coordinates with the spec's 3-channel factorisation, Levy areas omitted, reflecting at any face it overshoots.
    iter: 1
    score: 9
    provenance: analytic_unvalidated
    est_err: 3.33e-02
    certified: false
    functional_rel_error: 0.0206  # allele_covariance, tol 0.10, limited_by both
    observed_order: 0.5396
    bound_by: certification (Tier A- unavailable reference check)
    moment_bias: "binding variance, frac_tol 0.2851, actionable true (iter 1)"
    bias_retry: true  # iter-2 solver dispatch carries the bias instruction naming the variance
    state: await_solver
---
