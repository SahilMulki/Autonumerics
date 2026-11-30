# REPORT — sde_sphere_brownian_hardened

**Problem type:** SDE (Brownian motion on the unit sphere S² in R³, Stratonovich/Itô form). Path A: closed-form moments.

**Scoring provenance (winner):** `analytic`. The kernel checked the closed-form moments against the spec's own per-component moment ODE (`reference_outcome: validated`), so this is Tier A, not a self-convergence 10.

## Ambiguities (formulator's documented choices)
- **R8**: "The harness checks that every returned terminal state satisfies |X| = 1." No tolerance is stated. The formulator gated |X| = 1 at 1e-6 on every terminal path.
- **R9**: "Compute the empirical means and variances of X1(T), X2(T) and X3(T) at T = 1". The moments are stored per component (`mean_X`/`variance_X` … `mean_Z`/`variance_Z`). Originally the kernel could not pair these keys. That was fixed in spec revision 2 (see below).

## Spec history (verification events during the run)
1. **Defective invariant removed.** At first all three plans scored 5, because the non-gate invariant `estimator_stability` normalised by |mean(X1)|, and the exact value of mean(X1) is 0. No correct solver could pass it. The formulator was re-dispatched once and removed the invariant. `check-spec` exit 0.
2. **Reference check enabled.** All three plans then scored 9 (`analytic_unvalidated`, `reference_outcome: unavailable`, bound by the certification ceiling). The formulator extended the moment ODE to all three components with per-component `_from` keys, and `check-spec` now reports no findings. On re-evaluation all three plans reached 10, `analytic`.

**No solver was changed by either revision.** Each solver's hash is identical across every evaluation, so the score changes come only from the spec, not from any solver work.

## Plans

| Plan | Scheme | Score | Certified | Provenance | est. rel. error (measured) | Strong order | Iter |
|---|---|---|---|---|---|---|---|
| 2-geodesic-exponential-map | Tangent projection + exact great-circle rotation (exp map) | 10 | yes | analytic | 5.14e-03 (variance X2) | 0.487 ± 0.008 | 2 |
| 1-noise-flow-splitting | Three exact rotation flows per noise direction, alternating order | 10 | yes | analytic | 5.28e-03 (variance X1) | 0.471 ± 0.007 | 2 |
| 3-projected-euler-maruyama | Itô EM + renormalisation each step | 10 | yes | analytic | 1.59e-02 (variance X3) | 0.491 ± 0.008 | 2 |

All runs used 200,000 paths, `resolved: true`, and `mc_se_rel` ≈ 4.07e-03, below every plan's `estimated_rel_error`. The errors are measurements, not estimates (`error_is_estimate: false`). Dynkin passed on all three: the first seed was marginal in each case (z = 2.19 / 2.32 / 2.41 vs bar 2.43), and the median over 3 replicate seeds decided. Constraints (finite, on-unit-sphere) held with 6 decades of headroom. Gates: mean 1e-2, variance 3e-2.

- Plan 3 carries `moment_bias_actionable: true` (variance, 0.1682 of tol). It is not the winner, and it certified, so it was not eligible for a cycle. Phase 2b did not fire, because the winner carries no bias flag.
- Plan 1's "weak order 2 by design" is **neither confirmed nor refuted**: the weak-order study was at the noise floor at 50,000 ladder paths.

## Recommendation
**Best plan: `2-geodesic-exponential-map`**. Ranker output, verbatim:

```
best: 2-geodesic-exponential-map   decided_by: sqi
```

SQI: 0.811 (plan 2) vs 0.806 (plan 1) vs 0.717 (plan 3). The margin between plans 2 and 1 is small (accuracy 0.805 vs 0.801; their worst variance errors are 5.14e-03 vs 5.28e-03, both within about one MC standard error of each other). Plans 1 and 2 are effectively tied on accuracy. Plan 2 leads mainly on order fidelity (0.975 vs 0.943). Plan 3 is clearly behind, with a variance error 3× larger and a measured dt bias.

No gated functional is declared, so `functional_rel_error` does not apply. The accuracy number is the worst graded moment error.

## Verification gaps
- **Final `cli.py gate`:** `ok: no findings`. There were no pool warnings in Phase 1.
- **Weak order indeterminate** on all plans (noise floor), so the weak-order design claims are unverified.
- **`richardson_stable: false`** on the X1/X2 mean ladders, where the exact mean is 0 and a relative shift is noise. It does not affect the score.
- **No functional / cross-check declared** (`functionals_ok`, `cross_check_ok`: unavailable).
- **Stale `verification.expected_provenance: analytic_unvalidated`** in the spec. The run reached `analytic`, so this is a stale prediction, not a defect.
- **Plan 1's `<metrics>` block was transcribed by its evaluator from `evaluation.json`**, not emitted by the kernel's renderer. The key fields (score 10, certified, analytic, d1_outcome clean, operator_validated) appear in that JSON, and the solver hash matches.
- The independent harness is the only check that does not depend on the spec. Every plan reads the same formulator spec, so the agreement on the moments does not rule out a mistranscribed equation (though Dynkin and the validated moment ODE make that unlikely).
