# sde_langevin_baoab — REPORT

**Problem:** SDE, underdamped Langevin in a harmonic potential (2 states, additive noise). Path A (closed-form moments). **Provenance of scoring: `analytic`** (reference validated against the spec's own moment equations on the q marginal only; the p marginal was checked by hand by the formulator).

**Ambiguities:** none. The ledger has 22 entries, all `mapped`.

## Result
No plan certified. Best plan by the ranker: **2-stochastic-trapezoidal** (score 9, not certified). The ranker printed `decided_by: sqi`. The SQI margin is small (0.409 vs 0.372 over comparable components), and BAOAB (plan 1) is statistically equivalent on every gate.

| plan | scheme | score | cert | provenance | est. rel. error | strong order | iters |
|---|---|---|---|---|---|---|---|
| 1-baoab-splitting | BAOAB splitting | 9 | no | analytic | 1.06e-2 (variance p) | 1.003±0.011 | 2, stopped |
| 2-stochastic-trapezoidal | Crank–Nicolson style | 9 | no | analytic | 7.09e-3 | 1.017±0.011 | 2, stopped |
| 3-euler-maruyama | EM control | 4 | no | analytic | 0.432 | 1.117 | 2, stopped |

Moments are MC-resolved (`mc_se_rel` 4.5e-3, `resolved: true`) for plans 1 and 2. Both pass the mean (5%) and variance (10%) gates by 5–15×. Plan 3 fails every gate: its bias is O(dt) and 8.4× the mean tolerance. This is measured, not noise. No declared gated functional exists, so `estimated_rel_error` is the accuracy number.

## Why not 10
For plans 1 and 2, `dynkin_ok` came back `unresolved` for the `tanh(q)` test function. The extrapolated residual shifts between ladder windows (z = 23.7 for plan 1, 71 s.e. for plan 2). The polynomial test functions `q*p` and `p²` pass. The evaluators read this as a property of the test function, not a solver defect (the tanh residual itself converges at order about 2). The 9 row applies: everything measurable passed, but nothing establishes that the paths come from this SDE. That is **uncertified, not suspect**.

## Stop reasons
Second cycles on all three plans returned no code change: the solvers found no defect to fix, and the hashes are unchanged. I therefore did not re-run the evaluators. The kernel is seeded and deterministic, so the scores would repeat. The plans are recorded as plateaued (`iter 2`, no improvement). They are not "stopped unresolved": `resolved: true`.

## Verification gaps
- Dynkin unresolved on `tanh(q)` for plans 1 and 2 (above). Reaching 10 needs a smoother or polynomial test function in the spec (formulator side).
- Pool finding: the declared `terminal_law` (normal, both components) is drawn by no plan. This was deliberate, because `problem.md` forbids sampling the exact terminal law. No exact-transition plan was requested.
- The closed-form check validates only the q marginal. The formulator found a kernel gap: per-component `mean_X/Y` is not read by the validator.
- Weak order was out of band and noise-limited (not scored).
- Review/metrics drift warning on plan 1: the review quotes `variance_rel_err` 0.00067, which differs from the metrics block.
- Both plans read the same formulator's operator, so a mis-transcribed equation would pass unanimously. Agreement of plans 1 and 2 with the closed form (each 0.1–1%) is independent of the other, but no `compare` run was needed on Path A.
- The solvers' sources were scored as hashed (`solver.scored.py` copies kept).
