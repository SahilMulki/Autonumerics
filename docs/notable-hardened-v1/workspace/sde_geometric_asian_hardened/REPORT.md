# REPORT — sde_geometric_asian_hardened

**Problem:** SDE (scalar GBM, dS = rS dt + σS dW; S0=100, r=0.05, σ=0.2, T=1). Graded on two functionals of the continuous geometric average A: `call_price` (1% gate) and `geo_average_variance` (3% gate). Path A (closed-form terminal moments declared).

## Ambiguities (formulator choices)
- **R12** — "this problem has no terminal-moment formula, so the quantity of interest below is the whole grade". S(T) is GBM and *does* have closed-form moments; the formulator encoded them for the kernel's Tier-A / Dynkin checks on terminal paths only and read the sentence as "terminal moments are not graded".
- **R14** — "must each be within their own relative tolerance of the reference value". No spec field carries a functional reference value, so the kernel grades the functionals on `dt`-ladder bias plus sampling error. The closed form (call 5.546819, Var[A] 140.1705; cross-checked by quadrature and a 1000-step simulation) sits in `verification.functional_reference` as prose.
- **R16** — second call at `num_paths=100000` must differ from the 400k run yet agree within sampling noise: applied by the harness; not carried by a threshold key.

## Provenance of the scoring
All three plans: **`analytic`** (Tier A): terminal moments of S(T) against the exact GBM moments, validated by the spec's exactly-closing moment ODE. **The graded functionals were not compared to their closed-form values by the kernel** — see Verification gaps.

## Plans (all iter 1, all score 10, certified, provenance analytic)
| plan | scheme | est. rel err (moment, MC-limited) | call_price err / 1% | obs. strong order (design) | sqi |
|---|---|---|---|---|---|
| 1-ito-taylor-15-antithetic | Itô–Taylor 1.5 in S + antithetic pairs, trapezoidal ln S avg (`scheme_family: other`) | 5.28e-4 | 1.53e-3 (bias 7.6e-6, sampling 1.53e-3) | 1.469±0.005 (1.5) | 0.585 |
| 2-euler-maruyama | Euler–Maruyama, trapezoidal avg | 6.13e-3 | 2.19e-3 (bias 8e-6) | 0.491±0.005 (0.5) | 0.556 |
| 3-milstein | scalar Milstein, trapezoidal avg | 5.33e-3 | 2.53e-3 (bias 3.3e-4) | 0.983±0.0035 (1.0) | 0.542 |

The functional that bound is `call_price` in each case, `functional_limited_by: sampling`. `geo_average_variance` ladder bias was 4.9e-4 (EM) / 9.3e-4 (Milstein) against a 3% gate; plan 1's graded estimate was 140.008 ± 0.451.

Estimates against the formulator's closed-form reference (hand-computed, not a kernel check): plan 1 price 5.5436 (−0.06%), plan 2 5.5395 (−0.13%), plan 3 5.5309 (−0.29%); variance of A 140.01 / 139.67 / 139.62 vs 140.1705.

The averaging rule, not the stepping scheme, decided the variance gate: a left-Riemann sum of ln S costs about 6% of Var[A] and would fail the 3% gate for any scheme. All three plans use the trapezoidal rule.

## Best plan
**1-ito-taylor-15-antithetic.** Ranker output: `best: 1-ito-taylor-15-antithetic   decided_by: sqi`. The three plans tie at score 10 / certified / `analytic`, so the decision is on the quality index only (0.585 / 0.556 / 0.542), a small margin. Treat plan 1 as a modest preference, not a clear separation. Cost was not ranked on.

## Winner polish (Phase 2b)
Not run: no plan reported `moment_bias_actionable: true` (binding moment variance, `moment_bias_frac_tol` 7.3e-5 / 0.061 / 0.042).

## Verification gaps
- **Functional reference not machine-read.** The kernel graded `call_price` and `geo_average_variance` on `dt`-ladder bias + sampling error, not against the closed form. A solver whose functionals converged to the wrong value under refinement would not be caught by this check; the agreement above is by hand only. This is a spec-vocabulary gap (R14), not a solver defect.
- **Plan 1's accuracy is not resolved at this path count.** The ranker warns that its `estimated_rel_error` (5.28e-4) is 5× smaller than its Monte-Carlo standard error (2.58e-3): the accuracy is unmeasured at 400k paths, not "good". The evaluator also suspects `functional_bias_rel` (7.6e-6) is the Richardson-extrapolated finest-level error rather than the graded `dt` = 0.04 bias; back-calculated it is about 3e-4, still far inside 1%.
- **Weak order** was read from the X² test only and was out of band for plan 1 (2.02); never scored. Plan 1's strong order sits above its band (flagged, not charged).
- **Skipped checks, none counted as passes:** `surrogate_ok`, `cross_plan_agreement`, `cross_check_ok`, `terminal_law_ok`, `cross_moment_ok` were `unavailable`; the accuracy seed study was `not_run`. No `terminal_law` was declared on purpose (a correct discretised solver at the contract `dt` fails an exact-lognormal shape test at 400k paths).
- **Plan 3's `<metrics>` block was rebuilt by hand** from the kernel's JSON (the evaluator's plain run was denied). Score, provenance and certified match; the final `verifylib gate` reports no findings.
- **Not established:** all plans read the same formulator's equation, so a mis-transcribed equation would pass unanimously. Dynkin z (0.26–0.51 against a bar of 2.43) checks paths against the spec's own generator. The external harness is the only spec-independent check.
- Path A: the agreement gate (`compare`) was not required. Solver hashes matched the kernel's `solver_sha256` for all three plans, and the solver files predate their evaluations. The pre-evaluation hash step was skipped because of a command error; this is the substitute check.
- Final `verifylib gate`: ok, no findings. No `GUARDRAIL_UNSATISFIED`.
