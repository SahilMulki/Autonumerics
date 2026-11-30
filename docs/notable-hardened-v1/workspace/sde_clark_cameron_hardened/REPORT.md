# REPORT — sde_clark_cameron_hardened

**Problem type:** SDE, 2-D Clark–Cameron system `dS = mu dt + dW2`, `dU = S dW1` (S0=1, U0=0, mu=1, T=1), multiplicative non-commutative noise (Lévy area `I_(2,1)` needed for strong order 1; available only through the contract's `dW_sub`). Path A: closed-form moments (E S=2, Var S=1, E U=0, Var U=17/6), validated by an exactly closing moment ODE.

**Outcome: no plan certified.** All three plans finished at **8/10, `certified: false`, provenance `analytic`**, and all three plateaued at iter 2 (8 → 8). The 8 is a ceiling set by the spec, not by any solver (see *Verification gaps*).

## Ambiguities (formulator choices)

- **R23** — *"the harness gates the relative strong error `sqrt(mean((X_num - X_exact)^2)) / sqrt(mean(X_exact^2))` over paths at < 2%"*. Problem.md does not say whether the mean is pooled over both components or per component. The formulator encoded `strong_rel_err_max = 0.02` and argued the reading is immaterial: S is stepped exactly by any increment-consuming scheme, so U binds; Milstein-with-Lévy-area passes under both readings, Euler–Maruyama fails under both. The kernel graded component U (`strong_rel_err_component: 1`).

## Provenance of the scoring

`analytic` on every plan: the moment checks ran against the validated closed form (`reference_outcome: validated`). The pathwise strong-error gate (2%) is self-convergence on the shared Brownian path; the kernel gates on a one-sided reverse-triangle bound.

## Plans

| plan | scheme | score | cert | provenance | variance rel err (measured) | strong err on U (stat / gated bound, tol 0.02) | observed strong order | iter | final state |
|---|---|---|---|---|---|---|---|---|---|
| 1-milstein-levy-midpoint-drift | Milstein, `I_(2,1)` from `dW_sub` + conditional-mean drift coupling `½·mu·dt·dW1` | 8 | no | analytic | 7.35e-3 (U 6.7e-3) | 1.28e-2 ± 2.2e-4 / 7.55e-3 — **passes** | 0.934 ± 0.035 (design 1.0) | 2 | stopped (plateau) |
| 2-milstein-levy-subincrements | Milstein, `I_(2,1)` from `dW_sub`; cycle 2 added the same `½·mu·dt·dW1` term | 8 | no | analytic | 7.35e-3 (U 6.7e-3) | 1.28e-2 ± 3.1e-4 / ~7.6e-3 — **passes** | 0.934 ± 0.035 | 2 | stopped (plateau) |
| 3-euler-maruyama | EM control; cycle 2 added conditional means `½·dW1·dW2 + ½·mu·dt·dW1` (dW only) | 8 | no | analytic | 7.35e-3 (U 1.9e-3) | 1.53e-1 ± 2.6e-3 / 9.98e-2 — **fails ×5** | 0.511 ± 0.035 (design 0.5) | 2 | stopped (plateau) |

All runs were MC-resolved (`resolved: true`, `mc_se_rel` 0.017 at 12 000 paths). `estimated_rel_error` (7.35e-3) is S's variance error and is identical across plans because S is stepped exactly with the same increments; it is not a discriminator. No functional is declared, so there is no functional bias/sampling split.

Refine-cycle notes:
- Plan 2 took the bias instruction (`variance`, `moment_bias_frac_tol` 0.2131) and added the drift-coupling conditional-mean term, cutting its variance bias to 0.0057 of tolerance — and in doing so became **the same map as plan 1** (identical metrics; flagged by the pool gate).
- Plan 3 took the bias instruction (`variance`, 0.3874 → 0.1029). The strong error remains order 0.5; it cannot pass the pathwise gate without `dW_sub`.
- Plan 1's cycle 2 only made the `dW_sub is None` fallback emit a `RuntimeWarning`; numerics unchanged. Plans 1/2 retain an order-0.5 silent/warned fallback when `dW_sub` is withheld.

## Best plan

**1-milstein-levy-midpoint-drift.** Ranker: `best: 1-milstein-levy-midpoint-drift   decided_by: tie`.

This is a **default, not a measurement**: score, provenance and the comparable index tie between plans 1 and 2, which are now the same scheme. Between the Milstein plans and plan 3 the ranker's index (0.343 vs 0.312) does separate them, and — more importantly — plan 3 fails the problem's own 2% pathwise gate by ~5–12× while plans 1/2 pass it with the gated bound at 7.55e-3. A reader should treat plan 1 (≡ plan 2) as the answer and plan 3 as a failing control whose 8 means "distributionally correct", not "passes".

## Plans that did not certify

All three. Each scored 8 twice and was stopped on the plateau rule; none hit max_iter. No plan was left `resolved: false`, so no unresolved retry applied. No winner → Phase 2b did not run.

## Verification gaps

1. **Spec ceiling at 8 (formulator-owned).** The spec declares `terminal_law: [{normal}, null]`; U's law (a Gaussian variance mixture) has no implemented law, and the kernel reads the `null` entry as an unresolved check, so `moments_ok` = `unavailable`. The rubric then lands on its generic 8 row with a reason string ("a moment check is outside tolerance") that no measured check supports. No solver change can lift this. The conductor protocol does not permit re-dispatching the formulator on an evaluator finding (`check-spec` exited 0), so it stands.
2. **Dynkin not run** on any plan — skipped because `moments_ok` was not true; its skip reason ("the moments failed") is inaccurate. 9/10 rows were unreachable.
3. **Latent `estimator_stability` trap.** This non-gate invariant has no `tol` and reads 0.01097 against the 0.01 default, while an iid estimator reads ≈0.0091 at 12 000 paths. `invariants_ok: false` on all plans. Evaluators report that, if gap 1 were fixed alone, this would drop every plan to 5. Spec should set `tol ≥ 0.015` or drop it.
4. **Pathwise gate not charged on plan 3.** The kernel left the strong gate "undecided" (`strong_gate_not_measured` cap at 9), so an EM plan failing the 2% gate ×5 still scored 8, equal to passing plans.
5. **Sub-increment count reduced.** The kernel graded with 223 sub-steps per step instead of the declared 256 (1 GiB memory cap at 12 000 paths); evaluators judged it immaterial to accuracy.
6. **Pool gate (final):** *warning — plans 1 and 2 are the same scheme measured twice* (`milstein`, observed order 0.9343, identical error). The pool's second Milstein plan became illusory through the cycle-2 bias retry; no third scheme was requested because every plan was already stopped and any scheme would hit the same spec ceiling.
7. **Ranker warnings:** `estimated_rel_error` 0.00735 is below the MC standard error 0.017 on every plan ("accuracy unmeasured at this path count, not good"). This applies to the S-variance proxy; the strong-error statistics (± 2–3e-4) are resolved.
8. Formulator noted two of its own checks (MC kurtosis/quadrature) were blocked by permissions; U's kurtosis was hand-derived (evaluator measured excess kurtosis 1.49 ± 0.15 vs ~1.45 theory, consistent).
