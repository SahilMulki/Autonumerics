# REPORT — sde_clark_cameron

**Problem type:** SDE, family `clark_cameron`. A 2-state system (S, U) driven by two independent Brownian motions: dS = μ dt + dW2, dU = S dW1, with S(0)=1, U(0)=0, μ=1, T=1. The noise is multiplicative and non-commutative. Grading is **pathwise**: the harness gates the relative strong error at < 2%.

**Outcome: no plan certified.** All three plans ended at **9/10, `certified: false`**, every one capped by the kernel rule `strong_gate_not_measured`. The spec's binding gate is `strong_rel_err_max = 0.02`, a pathwise check, and the kernel cannot evaluate it: its `strong_rel_err` is a self-convergence (CRN-ladder) estimate, calibrated for ranking only. So 9 is this problem's ceiling in the kernel. It is not a solver shortfall, and the score does **not** separate the plan that passes the real gate from the one that fails it. The kernel's `strong_rel_err` estimate is the separating number (see the table).

**Recommended plan: `1-levy-area-milstein-drift-corrected`** (provenance `analytic`).

## Provenance of the scoring

`analytic`: the exact moments, which close (E[S]=S0+μt, Var S=t, E[U]=0, Var U=17/6 at T=1, Cov(S,U)=0), are validated against the spec's own moment ODE (`reference_outcome: validated`). The **moments** are checked against a closed form. The **pathwise strong error**, which the problem is actually graded on, is only a self-convergence estimate. A validated reference exists for the moments but not for the path-by-path error.

## Ambiguities (where the solved problem may differ from the one described)

- **R16**, quote *"whose last axis indexes the 2 independent noise sources"*: `problem.md` does not say which index is W1. The formulator chose `dW[...,0]` = W1 (drives U) and `dW[...,1]` = W2 (drives S), and every plan uses that order. Moment and Dynkin checks cannot detect a swap. **If the harness uses the opposite order, every plan fails the pathwise gate**, and nothing in this run could have caught it.
- **R24**, quote *"the harness gates the relative strong error ... at < 2%"*: this is carried as `evaluation_thresholds.strong_rel_err_max = 0.02`, but the kernel does not gate on it (see above). The statement also does not say whether the norm is per component or over the joint state. U is the binding component under either reading, because S is integrated exactly.
- **R25**, quote *"A discretised scheme at the step `dt` is required."*: no threshold key encodes the harness's exclusion of a solver that is exact on the fine grid. The constraint is carried only in prose (`implementation_notes`, `milstein_correction`), and the kernel would abstain rather than fail on such a solver. All plans avoid the pattern: they use the conditional-mean surrogate ½·μ·dt·dW1 for I_(0,1) rather than assembling it from `dW_sub`.

## Plans

| plan | scheme | score | cert | provenance | strong_rel_err (U), estimated | observed strong order (design) | est_err (moments) | iter | end state |
|---|---|---|---|---|---|---|---|---|---|
| 1-levy-area-milstein-drift-corrected | Milstein, Lévy area I_(2,1) from `dW_sub`, I_(0,1) → ½·dt·dW1 | 9 | no | analytic | **0.0124 ± 1.5e-4** (< 0.02) | 0.970 ± 0.025 (1.0) | 1.42e-2 | 2 | stopped (plateau at ceiling) |
| 2-levy-area-milstein | Milstein, Lévy area from `dW_sub`; cycle 2 added ½·μ·dt·dW1 | 9 | no | analytic | **0.0124 ± 1.5e-4** (was 0.0176) | 0.970 ± 0.025 (1.0) | 1.42e-2 (was 2.66e-2) | 2 | stopped (plateau at ceiling) |
| 3-step-increment-conditional-expectation | Control: step increments `dW` only, iterated integrals → conditional means (Heun/trapezoid on U) | 9 | no | analytic | **0.1531 ± 1.9e-3** (7.7× the gate) | 0.503 ± 0.025 (0.5) | 1.42e-2 | 2 | stopped (plateau at ceiling) |

Common to all plans, from the last pass:
- MC-resolved at 10400 paths (`resolved: true`, `mc_se_rel` 0.0182).
- Mean rel. error 4.77e-3; variance rel. error 1.42e-2 (S binds; U is 5.7e-3 on plans 1 and 2).
- Dynkin passes: z = 1.40 (plans 1 and 2) and 1.51 (plan 3), against a bar of 2.43.
- Terminal-law KS test on S passes (0.0043 vs 0.0088).
- `finite` gate holds. The ungated `martingale` invariant holds with thin headroom (drift 0.028 vs bar 0.033), which the evaluators attribute to sampling noise: the Richardson shift is 0.38 s.e.
- No `agent_cap` on any plan.
- Solve times (diagnostic only, not ranked on): 1.85 s, 1.96 s and 1.53 s.

No plan had `resolved: false`, and no plan's `mc_se_rel` exceeds its `estimated_rel_error`. No functional is declared (`functionals_ok: unavailable`), so there is no functional error to report. The accuracy numbers are the moment errors plus the kernel's strong-error estimate.

**Plan 2's bias retry.** In round 1 plan 2 reported `moment_bias_binding: variance`, `moment_bias_frac_tol: 0.2108`, `moment_bias_actionable: true`, and it got the bias instruction (`bias_retry: true`). The solver located the bias in the omitted μ·I_(0,1) term of the U update and added its conditional mean ½·μ·dt·dW1. That cut the variance bias to 0.0581 of tolerance and the strong error from 0.0176 to 0.0124. `scheme_family` stays `milstein`, which is correct. The change made plan 2 **numerically identical to plan 1**: every reported metric matches to all printed digits.

**Why the loop stopped.** Each plan's score was 9 after cycle 1 and 9 after cycle 2, so the plateau rule applied (iter ≥ 2, no improvement). That is the right outcome here: the ceiling is set by a gate the kernel cannot evaluate, so no further solver cycle could raise it. No plan certified, so Phase 2b (the winner's bias-removal cycle) did not run.

## Best plan

Ranker output (`cli.py rank`):

```
plan                         score  cert  provenance   sqi    acc    ord    str    res
1-levy-area-milstein-drift-corrected   9.0    no  analytic  0.366  0.114  0.970  0.025  0.423
2-levy-area-milstein                   9.0    no  analytic  0.366  0.114  0.970  0.025  0.423
3-step-increment-conditional-expectation 9.0  no  analytic  0.325  0.000  1.000  0.022  0.378
```

> `best: 1-levy-area-milstein-drift-corrected   decided_by: tie`

**The choice between plans 1 and 2 is a default, not a measurement.** Score, provenance and the quality index are all tied, and the tie broke on plan order. The tie is real, not unresolved: after plan 2's cycle-2 change the two solvers implement the same update, so no further measurement can separate them. Either one is the same answer.

The ranker *does* separate the pair from plan 3. Plan 3's accuracy component is 0.000 because its strong-error estimate, 15.3%, is 7.7× outside the 2% gate. **Plan 3 must not be shipped.** It is the Clark–Cameron control: no scheme that uses only the step increments can beat the √dt floor on this system, and it was included to show that.

## Verification gaps

1. **The binding pathwise gate is not certified by the kernel** (`strong_gate_not_measured`). The winner's 0.0124 is a self-convergence CRN-ladder estimate, not a measurement against an exact path. The external harness is the only check that grades the actual criterion. The formulator's probe recorded a reference error of 0.2% relative, and the spec's measured probe reading for this scheme was 1.24%. Margin to the gate: about 1.6×.
2. **Channel-order ambiguity (R16) is invisible to every kernel check.** A W1/W2 swap leaves every distributional statistic unchanged and fails pathwise grading.
3. **Sub-grid exclusion (R25) has no kernel gate.** The plans avoid the excluded pattern by construction. The kernel would abstain, not fail, if a solver fell into it.
4. **`dW_sub` dependence.** All three plans fall back to the conditional-mean Lévy area ½·dW1·dW2 (strong order 0.5) if `dW_sub` is withheld. The kernel withholds it above its 1 GiB cap. `num_paths` is set to 10400, the largest count that keeps all 256 sub-increments. The graded harness call (1000 paths) is far below the cap.
5. **Pool findings** (`cli.py gate`, warnings; no errors):
   - `terminal_law[0]` (S ~ Normal) is not drawn by an `exact-transition` plan. I did not re-dispatch, because grading is pathwise: a fresh draw from the law fails the harness. Every plan already advances S exactly along the supplied increments (S_{n+1} = S_n + μ·dt + dW2_n), but none declares `exact_sampling_components: 0`.
   - Component U is conditionally tractable and no plan integrates it out. I did not re-dispatch: conditional MC replaces the supplied path with fresh randomness and fails pathwise grading, and exact integration from `dW_sub` is the sub-grid stepping R25 excludes. This sets the pool's ceiling, and it is a property of the pathwise contract.
   - Plans 1 and 2 are the same scheme measured twice. This is true after cycle 2. The pool is effectively two schemes: Lévy-area Milstein, plus the step-increment control. The plan-creator reported that for this linear system the other order-1 candidates it considered (SRK, Heun plus Lévy area) reduce to the same update, so no distinct third order-1 scheme was available.
6. **Plan 2's final `<metrics>` block was assembled by its evaluator from `cli.py evaluate --json` fields** rather than copied from a kernel-rendered block. Its values match plan 1's kernel-copied block field for field, and its `solver_sha256` matches the file on disk. The final `cli.py gate` reported no error-severity finding.
7. `invariants_not_reported`: none on any plan. `cross_check_ok` and `functionals_ok` are `unavailable`, because the spec declares no cross-checks and no functionals.

Final `cli.py gate`: exit 0, three pool warnings (listed above), no errors. No `GUARDRAIL_UNSATISFIED` file.
