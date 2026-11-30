phase: done
problem_type: sde
path: A
problem_spec: workspace/sde_wright_fisher_mutation/problem_spec.json
ambiguities:
  - R7: 'problem.md leaves sigma and Brownian channel count free ("Any sigma(x) with sigma sigma^T = a is a correct diffusion coefficient; which one you use is yours to choose, and so is how many Brownian channels you drive it with"); formulator set noise_dimension=3 with G_ik = sqrt(x_k)(delta_ik - x_i)'
  - R24: 'problem.md requires two MC sample sizes that "must differ ... and agree within the sampling noise the two counts imply"; no evaluation_thresholds key exists for the check, both counts carried (num_paths 50000, graded_num_paths 200000), rule in implementation_notes, enforced only by the harness'
pool_findings: none (gate clean)
plans:
  1-sphere-geodesic-euler:
    one-sentence: Euler step along the sphere surface (y=sqrt(x)), driven by supplied increments, reflection at faces.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 5.132e-03
    state: winner
  2-sphere-rotation-splitting:
    one-sentence: Three exact sphere rotations per step (one per noise channel), alternating order.
    iter: 1
    score: 10
    certified: true
    provenance: analytic
    est_err: 5.317e-03
    state: winner
  3-euler-maruyama-reflected:
    one-sentence: Euler-Maruyama in (x1,x2,x3) with sqrt(max(x,0)), reflect via abs and renormalise.
    iter: 1
    score: 8
    certified: false
    provenance: analytic
    est_err: 1.097e-01
    state: await_solver
best_plan: 1-sphere-geodesic-euler
best_provenance: analytic
