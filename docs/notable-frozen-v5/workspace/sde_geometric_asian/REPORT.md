# sde_geometric_asian — REPORT

**Type:** SDE (scalar geometric Brownian motion, r=0.05, σ=0.2, S(0)=100, T=1; multiplicative noise, Milstein-eligible). The graded quantities are path functionals of the running geometric average A, not the terminal state: `call_price` (gate 1%) and `geo_average_variance` (gate 3%). Path A (closed form claimed).

## Ambiguities (formulator's documented choices)
- **R10** — "Both are known in closed form." The formulator derived ln A ~ N(ln X0 + (r−σ²/2)T/2, σ²T/3) (call ≈ 5.5468, Var[A] ≈ 140.17) in `functional_reference`. The spec vocabulary has no field through which the kernel reads a functional's reference value, so the functional gates are checked across the dt ladder only, not against this closed form.
- **R18** — "this problem has no terminal-moment formula, so the quantity of interest below is the whole grade." Exact moments and lognormal law of S(T) are carried as *additional* evidence; the gated criterion stays `evaluation_thresholds.functionals`.
- **R23** — "They must differ … and they must agree to within the sampling noise the two counts imply." No threshold key exists for this two-count test; it is carried as 400000/100000 path counts plus a no-caching note.

## Provenance of the scoring
**`analytic`** for both certified plans — but the evidence is the exact moments / terminal law of **S(T)**, validated against the spec's operator. It is *not* a check of the two graded functionals against their closed form (R10). The 10s therefore certify the SDE and scheme, and that the functionals converge and are resolved on the dt ladder; they do not independently confirm 5.5468 / 140.17.

## Plans
| plan | scheme | score | cert | provenance | est. rel err (estimate) | obs. strong order | iter |
|---|---|---|---|---|---|---|---|
| 1-milstein-bridge-cv | Milstein on S; trapezoid + Brownian-bridge integral of ln S; control variate on e^{-rT}S(T) | 10 | yes | analytic | 5.33e-3 (state-moment proxy, measured vs exact moments) | 0.9835 ± 0.0035 (design 1.0) | 1 |
| 2-log-euler-bridge | log-Euler step on supplied dW (exact per-step law); same bridge integral; plain MC | 10 | yes | analytic | 1.17e-3 | unresolved (pathwise diffs at roundoff 2.6e-13 — abstention, not a pass) | 1 |
| 3-euler-maruyama-trapezoid | Euler–Maruyama, trapezoid on nodes only | 8 | no | analytic | 6.13e-3 | 0.4907 ± 0.005 (floor 0.5) | 1 |

Plan 3: variance passes; the terminal-law KS test fails (D = 0.00208 vs critical 0.00145, 1.44×) — the known shape bias of plain EM. Dynkin `not_run`. It was **left unfinished** because plans 1 and 2 certified; it received one cycle only.

## Best plan: `1-milstein-bridge-cv`
Ranker output, verbatim: `best: 1-milstein-bridge-cv   decided_by: sqi`. Both 1 and 2 score 10 / certified / analytic, so the choice rests on the quality index (restricted to accuracy and structure; order and consistency did not resolve on every plan). Margins are small (restricted sqi 0.435 vs 0.384); the pool's own-index figures are 0.635 vs 0.458 vs 0.582.

**Caveat on that ranking.** The ranker warned: *plan 2 reports estimated_rel_error 0.00117 against a Monte-Carlo standard error of 0.00258 (2× larger) — its accuracy is unmeasured at this path count, not good.* Its `acc` component is therefore weakly located; plan 2's lower index partly reflects being too accurate to resolve. Plan 2 also has the lowest-bias scheme on the supplied increments, and the two plans are statistically indistinguishable on the graded price.

**Contract note.** `problem.md` requires a stepped scheme and forbids drawing the exact law directly. Plan 2 (log-Euler) steps at dt and consumes the supplied dW, so it is compliant on its face, but it amounts to stepping with the exact law; plan 1 is the unambiguous reading, which is a further reason the ranker's pick is the safer ship. Plan 2's frontmatter `scheme_family: exact-transition` is also a mismatch (the step draws no own randomness) — flagged by the evaluator, kernel emitted `undeclared_exact_sampling`; a label fix, no code change.

## Graded functional (winner)
`call_price`: `functional_rel_error` **1.664e-3** against `functional_rel_tol` 1.0e-2 — `functional_bias_rel` 3.32e-4 (dt ladder) + `functional_se_rel` 1.332e-3 (sampling); `functional_limited_by: sampling`. The bias term is a ladder extrapolation, not a comparison with the closed form. Solver output: call 5.5309 ± 0.0074, Var[A] 139.68 ± 0.33. The call price sits ≈2.2 SE below the hand-derived 5.5468 (−0.29%; Var[A] −0.35%), inside both gates; the kernel's ladder value 5.5334 is also below it. Plan 2: 5.5410 ± 0.0122 (error 2.2e-3), Plan 3: 5.5395.
Other winner evidence: mean error 2.2e-5, variance error 5.3e-3, MC resolved (`mc_se_rel` 2.58e-3), Dynkin passed (z 0.26/0.33/0.18 vs bar 2.43), terminal-law KS 8.8e-4 < 1.45e-3, positivity/finite/martingale/estimator-stability hold.

## Phase 2b
Not run: winner's `moment_bias_actionable: false` (`moment_bias_binding: variance`, `moment_bias_frac_tol` 0.0416). No bias-removal cycle was warranted. No `agent_cap`, no `resolved: false`, no grading violation (solver hashes unchanged around every evaluation).

## Verification gaps
- **Functionals not checked against the closed form** (R10): `call_price` and Var[A] reference values are the formulator's hand-derived numbers (not executed in code by the formulator), carried as documentation only. The shared-spec risk (a mis-derived closed form fails common-mode) is not excluded by the kernel for these two quantities. The solver's call price lying ~2 SE low in plan 1 is within sampling noise but was not investigated with a multi-seed bias check (the solver's 12-seed check was denied by permissions; the evaluator's accuracy seed study did not run).
- `cross_plan_agreement` and `cross_check_ok`: `unavailable` (skips, not passes). `surrogate_ok`: `unavailable` (closed form made it unnecessary). Path A, so the Path-B agreement gate (`compare`) was not required and not run.
- Plan 2: strong-order study `unresolved` (log-Euler exact on supplied dW); weak order indeterminate at the noise floor; accuracy unmeasured against its own MC SE (see above).
- Bridge term is dropped when the evaluator supplies `dW` (plans 1 & 2), costing ~0.04% of Var[A]; far inside the 3% gate.
- R23 two-count consistency test is applied only by the external harness; here only observed (400k vs 100k estimates differ and agree within noise).
- Final `cli.py gate`: ok, no findings. No `GUARDRAIL_UNSATISFIED`.
