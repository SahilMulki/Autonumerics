# REPORT — sde_merton_jump_call

**Problem type:** SDE. Scalar Merton jump diffusion: GBM-type multiplicative Brownian noise plus compound-Poisson multiplicative jumps Y = e^Z, with compensated drift. The graded quantity is a European call price.

**Path:** A. The terminal moments are closed form, derived and closed exactly by `verification.moment_ode`.

**Scoring provenance of the winner:** `analytic`. These are Tier-A exact terminal moments on the `analytic_moments` route, validated. The graded functional `call_price` is gated at `rel_tol = 0.01`. The kernel measures it through its `dt`-ladder bias/sampling split, not against the closed-form Merton price (see Verification gaps).

## Ambiguities (where the solved problem may differ from the one described)

The formulator marked five ledger entries `ambiguous`:

- **R19** — "and then again with `num_paths=100000`, everything else unchanged". No `evaluation_thresholds` key exists for a second graded path count, so the formulator recorded it in `solver_contract` only and the kernel does not run it. Every solver did make that second call: the 100k prices differ from the 400k ones and agree within noise.
- **R28** — "this problem has no terminal-moment formula, so the quantity of interest below is the whole grade." The formulator made `call_price` the sole gated functional. It also declared the exact terminal moments (E[X_T] = 101.257845, Var = 147.946718) as supporting Tier-A evidence at 5%/10%. That reading treats the sentence as a statement about what the harness grades. The moments add a check and do not relax the price gate.
- **R33** — "They must differ — … — and they must agree to within the sampling noise the two counts imply." This is the same gap as R19.
- **R34** — "A value that is identical at both counts is a constant, not an estimate, and fails." This is the same gap as R19.
- **R36** — "sigma X dW + X dJ". The kernel's Dynkin generator is local (fφ′ + ½g²φ″) and cannot represent the jump term. To work around that:
  - `drift_expression`/`diffusion_expression` carry the true continuous coefficients.
  - `verification.generator` carries a moment-equivalent pair (f = rX, g² = (σ² + λE[(Y−1)²])X²). That pair is exact on φ = X and X² only.
  - The Dynkin test functions are restricted to those two.

## Plans

All three plans ran one solver cycle, then a re-evaluation after the spec fix described below. Every plan certified at **10** with provenance `analytic`. No `agent_cap` was applied. All values below are kernel-measured at dt = 0.01, Nt = 25, 400 000 paths, seed 42.

| Plan | Scheme | Score | Certified | call_price rel err (tol 1e-2) | bias / sampling | est_rel_error (state moment) | observed strong order | iter | sqi |
|---|---|---|---|---|---|---|---|---|---|
| **1-milstein-cv** | Milstein on the diffusion, multiplicative jumps at step ends, X_T control variate with exact discrete-scheme mean | 10 | yes | **1.69e-3** | 2.15e-4 / 1.48e-3 (sampling-limited) | 5.66e-3 (variance) | 0.997 ± 0.001 (design 1.0) | 1 | 0.583 |
| 2-weak-order2-taylor | Kloeden–Platen simplified order-2.0 weak Taylor, plain MC (`scheme_family: other`) | 10 | yes | 1.98e-3 | 1.8e-7 / 1.98e-3 (sampling-limited) | 4.81e-3 | 0.973 ± 0.005 | 1 | 0.582 |
| 3-euler-maruyama | Euler–Maruyama, plain MC | 10 | yes | 2.12e-3 | 1.38e-4 / 1.98e-3 (sampling-limited) | 5.70e-3 | 0.4925 ± 0.0049 (design 0.5) | 1 | 0.559 |

The following held for every plan:
- **MC resolution:** `resolved: true`, CI width 1.35e-2 against a 5e-2 bar, `mc_se_rel` ≈ 6.8e-3.
- **Mean error:** about 3–4e-5.
- **Dynkin:** `dynkin_ok: true`, with z ≈ 0.65–0.68 against a bar of 2.28, from a single seed (not marginal).
- **Constraints:** `finite`, `positivity`, `martingale` and `estimator_stability` all pass. `invariants_ok: true`.

**Solvers' own graded estimates of call_price at 400k paths:**

| Plan | Price | s.e. |
|---|---|---|
| 1 (control-variate estimator) | 4.374919 | 0.006464 |
| 2 | 4.377774 | 0.008682 |
| 3 | 4.3758 | 0.0087 |

The documented Merton-series value is 4.391246.

## Recommendation

**Ship `1-milstein-cv`.** The ranker reports:

```
best: 1-milstein-cv   decided_by: sqi
```

The SQI margin over plan 2 is 0.583 against 0.582, which is effectively a tie. The two plans are equal on score and provenance. Plan 1 edges plan 2 on accuracy headroom (0.386 vs 0.352), because its control variate gives the smallest graded-functional error and standard error in the pool. Plan 2 is ahead on order fidelity and structural margin. In practice plans 1 and 2 are interchangeable on quality, and the pick is a measured but very thin one. Cost was not ranked on: solve time was 0.29 s for plan 1, 0.34 s for plan 2 and 0.25 s for plan 3.

Phase 2b (the winner's bias-removal cycle) did not run, because the winner's `moment_bias_actionable` is `false` (`moment_bias_frac_tol` 8.69e-3, binding moment variance). The graded functional is sampling-limited on every plan, with dt bias about 7× below the sampling term on the winner.

No plan was stopped, plateaued, or left unresolved.

## Run incident: spec defect found and fixed mid-run

After the first evaluation every plan scored 9 with `certified: false`. The only blocker was `dynkin_ok: unavailable`: "the observables run crashed: timeout: solver exceeded the 300s wall-clock budget".

**Cause.** The conductor diagnosed it as a spec/kernel interaction, not a solver defect:
- `verification.generator` is a dict, so the kernel builds `generator_nd` observables. `sandbox._generator_nd` reshapes the state to (M, 1).
- The bare test functions `"X"` / `"X**2"` therefore returned (M, 1) arrays, and `f[:, i] * (up − down)` broadcast to (M, M).
- At 400k paths that is a 400k × 400k array, which thrashed until the timeout. At M = 1000 it raises a broadcast error.

**Fix.** The formulator was re-dispatched once and rewrote `verification.dynkin_test_functions` per-component: `np.reshape(X, (X.shape[0], -1))[:, 0]` and its square. `check-spec` was clean afterwards. The solvers were not touched, and their hashes match the scored `solver_sha256`. Re-evaluation took about 9 s per plan and every Dynkin check passed.

**Kernel note.** `_generator_nd` does not ravel φ's output when d = 1. Any scalar spec that declares a dict `verification.generator` with bare-`X` test functions will hit this.

## Verification gaps

- **The price gate is not checked against the closed-form price.** `functionals` accepts only `rel_tol` and `gate`, so the Merton-series reference 4.391246 sits in `verification.functional_reference` as documentation only. The kernel's `functional_rel_error` is its `dt`-ladder bias plus sampling estimate, not a distance to that value.
- **The pool's estimates sit slightly below the documented value.** The winner's 4.3749 ± 0.0065 is 0.37% below 4.391246, about 2.5 s.e. That is inside the 1% gate but larger than the kernel's 1.69e-3. Plans 2 and 3 sit 1.6–1.8 s.e. low. All three share the seed-42 Brownian stream, so this is one correlated draw, not three independent confirmations.
- **Dynkin tests only the first two moments of the jump law.** It is built from the moment-equivalent generator, which is exact on φ = X, X² only. It cannot detect a mis-transcribed jump-size law beyond its first two moments, or a coefficient mis-transcribed identically into spec and solver. The exact moments and the measured strong orders cover part of this. The external harness is the only check independent of the spec.
- **The two-path-count consistency check (R19/R33/R34) is not run by the kernel.** The solvers made the 100k call and report agreeing estimates, but no kernel gate verifies it.
- **No closed-form check on the terminal law.** No `terminal_law` is declared, because a Poisson mixture of lognormals is not an implemented law. The Kolmogorov surrogate is `null`, because the backward equation is integro-differential.
- **Plan 2's weak order 2 is unevidenced.** The weak ladder sits at the noise floor, so the order-2 claim is design-only. Its strong order of 0.973 is above the one-sided band, which is flagged but not failed.
- **Final `cli.py gate`:** `ok: no findings`. Pool gate at plan creation: no findings.
- `invariants_not_reported`: none recorded.
