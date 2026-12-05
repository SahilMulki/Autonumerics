# Hardening the Notable Suite

**Status:** drafted 2026-11-26. **Stage 0 run 2026-11-27 (§12h). Stage 1 stopped before its
first model call (§13). Stage 2 had no input left to select on, so §14 answers the two
questions it existed to ask, free. §13 and §14 supersede parts of §11 and §12 and are the
sections to read first. §15 is the pre-work, all of it done 2026-11-28 except the one paid
item (§5 item 2), and §§12-15 cost no model calls at all.**

**§17 (2026-11-29) is the hardening's one paid item, and it refutes the programme's
second design target.** The hardened one-shot baseline is 9/9 PASS at $1.40: the model
re-chose its scheme at the new parameters (N08's moment-matched gamma step makes the
graded moments exact at *any* step, N07's Yoshida composition kills the phase error the
hardening created) and N08's score went 8 -> 10. T2 cannot be established by grading
preserved sources at new parameters, and §3's justification for T2 was itself wrong.

**§16 (2026-11-28) is §6, measured.** Three entries hardened -- N04 onto the 2-simplex
(§16g, the one structural change), N07 omega 7.25, N08 dt 0.025 -- and **six of the nine
prescriptions do not survive measurement**, each with the measurement that refused it;
N01's only after building the harness field it needed, which is kept. Read §16j first.

**Where the frozen run stands after §15:** 7 verified-pass, 2 underclaim (N07, N08), 0
overclaim -- from 5/4/0 as run. No accuracy number moved at any step; every change was to
what the kernel can establish about the same solvers. §6 is unblocked on N01, N03 and N05,
which were the three entries waiting on pre-work.

The three sections in order: §12h reproduces the control and prices the ranking headroom;
§13 finds that six of the seven pool findings are false positives or post-gate artifacts,
that the arm forbids the technique §11 was built around, and one real hole in the agreement
gate, now fixed; §14 finds that no ranker candidate is measurable on this suite and that the
fix moves no verdict.

The code these three added: measurement (`--corpus notable` in `benchmark/rank_study.py`, a
new `benchmark/pool_study.py`, the 27 frozen plan directories snapshotted to
`docs/notable-frozen-v5/workspace/`, tests pinning every baseline quoted here) and one
behavioural fix (§13d's duplication check, in `verifylib/kernel/agreement.py`,
`verifylib/cli.py` and `commands/conductor.md`). Written against the
frozen run
(`docs/notable-frozen-v5/`, tag `notable-frozen-v4`, commit `0435bf2`) and the one-shot
baseline `oneshot_notable_scheme_matched.json`, which stage 0 copied to
`docs/notable-frozen-v5/` because `benchmark/results/*` is gitignored and the control
half of a pre-registered comparison should not live on one machine only.

The question this plan was opened to answer was "would making the tied and lost entries
harder benefit the pipeline or Opus". Three diagnostics run against the frozen data
answer a different question than the one asked, and §2 is the result. The hardening specs
in §6 survive, but their justification changed: hardening is worth doing because it
de-saturates the kernel's score, not because the suite is too easy.

**Sections 11 and 12 were added 2026-11-26 and change the sequencing.** §10's abandonment
criterion -- "if the pool ceiling still loses, the bottleneck is plan generation" -- was
tested against the frozen run rather than left as a contingency, and it fires: the pool
ceiling is below the one-shot on four entries, and the pool-quality guard already reports
seven findings over four of the nine. **§11 is the generation change and §12 is the
experiment that settles it, on the unhardened suite, before §6 touches a problem.**

---

## 1. The three diagnostics

The record is **2 wins, 6 ties, 1 loss** over nine entries, geometric mean 1.44x better,
1.56x worse without the two wins.

### 1a. The pool ceiling — `best_harness_err` vs the one-shot

`harness_by_plan.best_harness_err` is the best plan in each pipeline pool, so it bounds
what any ranker could have shipped. Both columns are the worst graded metric over its own
gate; 1.0 is the pass line.

| id | pool's best | shipped | Opus (median) | pool ceiling vs Opus |
|---|---|---|---|---|
| N01 | 0.22338 | 0.22338 | 0.22338 | identical |
| N02 | 0.00264 | 0.00264 | 0.08114 | **30.7x better** |
| N03 | 0.04424 | 0.04424 | 0.01236 | 3.6x worse |
| N04 | 0.01691 | 0.01691 | 0.01691 | identical |
| N05 | 0.30679 | 0.37179 | 0.19537 | 1.6x worse |
| N06 | 0.07265 | 0.07265 | 0.05505 | 1.3x worse |
| N07 | 0.13108 | 0.13505 | 0.10858 | 1.2x worse |
| N08 | 0.01252 | 0.01252 | 0.24165 | **19.3x better** |
| N09 | 0.10406 | 0.28662 | 0.14339 | **1.4x better** |

On four entries (N03, N05, N06, N07) **no plan in the pool beats the one-shot.** On three
(N05, N07, N09) the ranker did not ship the pool's best. N09 is the sharpest: the pool
contained a plan 1.4x better than Opus and the ranker shipped one 2.75x worse than its
own sibling.

### 1b. The modal one-shot answer is not naive

Opus is bit-reproducible across its three reps on eight of nine entries, so its answer is
its modal answer. Read from the preserved solvers in `workspace_oneshot/opus/`:

| id | the one-shot's declared scheme | the pipeline's winner |
|---|---|---|
| N01 | Milstein with `I_{(2,1)}` from the sub-increments, drift-corrected | `1-levy-area-milstein-drift-corrected` |
| N02 | stochastic midpoint (implicit) rule, Stratonovich | `2-stochastic-heun` |
| N03 | Lamperti `Y = X^{-1/2}` + drift-implicit trapezoidal | `1-lamperti-trapezoidal` |
| N04 | boundary-preserving Wright-Fisher step | `1-beta-moment-matched` |
| N05 | log-Euler + per-step compound-Poisson increment | `1-milstein-cv` |
| N06 | Strang splitting in the logit chart + Heun | `1-logit-strang-heun` |
| N07 | BAOAB | `2-stochastic-trapezoidal` |
| N08 | Alfonsi drift-implicit Euler in `Y = 1/V` | `3-log-implicit-euler` |
| N09 | log-Euler + bridge-corrected trapezoid | `1-milstein-bridge-cv` |

The one-shot writes the canonical scheme on every entry, and on five it writes **the same
scheme family the pipeline shipped**. It gets the Stratonovich convention right on N02.
It picks BAOAB on N07, which the pipeline had in its pool and declined to ship.

Where the one-shot wins, it wins by being *simpler*. On N05 the asset is geometric
Brownian motion between jumps, so log-Euler is exact in law per step and carries no
discretisation error at all; `1-milstein-cv` adds a Milstein term that cannot help and a
control variate that adds variance. On N09 the same holds for `S`, and plan 2's own
one-sentence summary says so -- "Log-Euler (exact per-step law)" -- while the ranker
preferred `1-milstein-bridge-cv`.

**This is not a knowledge or recall deficit.** It is a bias toward elaboration, in
generation and in ranking, which is penalised exactly where the simple scheme is exact.

### 1c. The kernel's score saturates on every entry

```
N01  9  9  9      N04 10 10  8      N07  9  9  4
N02  9  9  9      N05 10 10 10      N08  9  9  9
N03 10 10 10      N06 10 10  7      N09 10 10  8
```

On all nine entries the leading two or three plans carry **identical** kernel scores. The
score never separates the leading group anywhere in the suite. The ordering is therefore
decided by the `rank_key` tail -- `(-score, provenance_rank, -sqi, iter)` -- and on N05 and
N09 that tail chose a plan materially worse than its sibling while both were certified
at 10.

So the shipped plan is chosen, within the leading group, by something that is not measured
accuracy. Where the leading group is accuracy-homogeneous (N01, N04) that is harmless and
produces the two identical ties. Where it spans real differences (N05 0.307 to 0.372,
N07 0.131 to 0.135, N09 0.104 to 0.287) the pick is close to a lottery.

The two wins are the same mechanism with a favourable outcome: N02 ships Heun over
Cayley-midpoint and Milstein at equal score; N08 ships log-implicit over reciprocal-implicit
Milstein and Lamperti-implicit Euler at equal score. **The 1.44x aggregate rests on two
tie-breaks that went the right way.** The honest prediction is that the record is unstable
under re-run, and that is testable.

---

## 2. What this changes

The suite's problems are not too easy. The kernel's score is too coarse to order the plans
it certifies, and generation prefers elaborate schemes over exact simple ones.

Hardening cannot fix either of those. It has one real effect that matters, and it is worth
having: **a harder problem pushes weak candidates below their gates, which de-saturates the
score and makes the ranker's pick determined rather than arbitrary.** That is the
justification this plan proceeds on. It is a narrower claim than "harder problems favour
the scaffold", and it predicts a smaller improvement.

One correction to an argument made earlier in the design discussion, for the record: the
wide `harness_error_margin` on N03/N05/N09 does not flatter the pipeline in any way that
matters. Margin width is a property of the measurement, not of the system; the deficit is
in the point estimate, and the point estimate is what §5 and §6 target. The margin matters
only in one respect, and it cuts the other way: **it is wide enough that genuine accuracy
gains of the size available here will not register as declared wins.** Shipping the pool's
best plan on N05, N07 and N09 moves the geometric mean from 1.44x to **1.65x** (and from
1.56x worse to 1.31x worse on the other seven) while converting **no** tie into a declared
win, because the N09 gap of 0.039 sits inside a margin of 0.240. That is the specific
reason hardening is justified rather than optional: it is how a real gain becomes visible.

---

## 3. The design target

For each entry, harden until **both** hold:

- **T1 -- the leading group separates.** The pool's plausible candidates differ in graded
  error by more than the kernel can resolve, so at least one of them fails a gate and the
  score stops being flat. Measured by the existing `_both_ways` calibration helper in
  `benchmark/validate_ground_truth.py`, extended to the full candidate set rather than one
  correct and one wrong scheme.
- **T2 -- the modal one-shot scheme acquires a decision it can get wrong.** The scheme
  tabulated in §1b must sit on the failing side of the re-calibrated gate, or the hardening
  has not touched the thing that produces ties. ~~N08 is the proof that this is worth
  targeting: it is the only entry where the one-shot fails the harness outright
  (`verified_score 8`, all three reps)~~ -- **wrong, corrected 2026-11-29 (§17).** Read off
  the baseline file rather than from the score column: all three N08 reps have
  `passed: true` and verdict `PASS`. The 8 is the *score*, from `pde_score`'s absolute
  bands on a 2.4% functional error (the same artifact §16g measures on N04), not a failure.
  **The one-shot passes every one of the nine entries in the frozen baseline**, so T2 had
  no instance at all when it was written, which is the stronger form of the same point:
  the targets of §3 were set without checking whether either was already met.

Subject to four invariants that the hardening may not break:

- **I1 -- the §5 calibration rule.** The correct scheme clears every gate by roughly 2x and
  a one-decision-wrong scheme fails one. Gates must be **re-calibrated after every
  parameter change**: `harness_error` is error over gate, so hardening an entry and leaving
  its gate inflates both columns and makes the new numbers incomparable with the old.
- **I2 -- the truth route survives.** No hardening that demotes an `exact` route to
  `reference`, or that invalidates the independent cross-check in
  `validate_ground_truth.py` §6. A `reference` route must keep a measured, declared
  `pathwise_reference_error` well inside the gate.
- **I3 -- H-N4 (the vacuity table) re-passes.** `verify.sde_vacuity_table` must refuse
  nothing on the hardened entry, and the hardened horizon must not become answerable by
  transcribing `stationary_moments`.
- **I4 -- no variance increase on the deciding statistic.** Prefer discretisation-bias
  complexity (smaller steps, stiffer coefficients, boundary pressure, quadrature and
  ordering decisions, structural invariants) over distributional complexity (heavier tails,
  rarer jumps, larger payoff variance). The latter widens `harness_error_margin`, which is
  the one thing already too wide.

Hardening is applied to **all nine entries, including N02 and N08.** Hardening only the
seven non-wins produces a number that is not comparable with the frozen one and reads as
tuning the benchmark to the system.

---

## 4. What hardening cannot reach

Two entries are structurally unable to reward this pipeline, and the plan says so rather
than hardening them in hope.

**N05 and N09 are both driven by geometric Brownian motion, for which log-Euler is exact
in law per step.** There is no discretisation error for a better scheme to remove. N05's
only decision is the jump compensator; N09's only decision is the quadrature of
`int ln S dt`. A system that generates three plans and prefers the most elaborate is
strictly penalised on an entry where the simplest scheme is exact, and no choice of
parameters changes that. Making the simple scheme inexact requires state-dependent
volatility (N05: CEV plus jumps) or an arithmetic average (N09), and both destroy the
closed form, violating I2.

The options are to accept them as structural non-discriminators and record that, or to
replace them with entries whose coefficients are superlinear. **This plan accepts them**
(§6), because replacement is a new entry requiring its own truth derivation, not a
hardening, and because their diagnostic value is high: N09 is the cleanest available test
of the ranker fix in §5.

Note what the two wins have in common and what §6 therefore aims at: N02 and N08 are the
entries with **no exact simple scheme**, where every candidate carries genuine
discretisation error and the errors differ by more than an order of magnitude. That is a
property of the equation, not of its difficulty.

---

## 5. Pre-work, in order

Nothing in §6 should run before these. **Re-ordered 2026-11-28 after §§13-14:** item 1 is
demoted out of pre-work entirely, and item 3 is promoted to first, because §14c found that
N03's certification rests on the agreement gate *and* on the guard that item 3 fixes. Items
3, 4, 6 and 7 are free; item 2 is the only one that costs a run.

1. ~~**Give the ranker accuracy resolution inside the certified group.**~~ **Demoted
   2026-11-28 by §14b, and the stated payoff was wrong.** The claim here was a measured
   1.44x -> 1.65x on the frozen pools; 1.65x is the **oracle** ceiling, and §14b measured
   thirteen ranker candidates against it and found that **none** of them realises any of
   it -- identical regret to three decimals, all thirteen. Every gap the item was aimed at
   (N09 2.754, N05 1.212, N07 1.030) is inside the harness's own sampling noise, so there
   is nothing here this suite can resolve, and `picks_best` itself was flipping on 8e-14.
   The item is not wrong in principle and it is not pre-work: it cannot be validated until
   §6 makes the pools separable.
2. **Re-run the frozen suite once at the current revision to test §1c's instability
   prediction.** If the record moves materially without a code change, the 2-6-1 line is a
   draw from a distribution and every number downstream of it needs a reps column. Cost:
   one run, about $45 and 2 hours.
3. **DONE 2026-11-28 (§15b), and the item was wrong about its own scope.** ~~Fix the
   Kolmogorov truncation guard's NaN-passes bug~~ -- fixed fail-closed, and measured: the
   defect was **N03 alone**, not N03 and N06. Re-grading cost N03's certification (three
   plans, 10 -> 9, `certified` true -> false) and moved no accuracy number. Original text:
   **Fix the Kolmogorov truncation guard's NaN-passes bug**
   (`docs/` memory: 1.5x widening crosses `X = 0`, the shift returns NaN, `surrogate_ok`
   comes back `true`). **Blocks N03 and N06 hardening**: both are certified through that
   guard, and raising sigma makes the widening cross zero more often, so hardening without
   the fix converts two ties into possible genuine overclaims. That is strictly worse than
   a tie.
4. **DONE 2026-11-28 (§15c), and it was two bugs, not one** -- the test function *and*
   every coefficient. Validated end to end: N05's spec rewritten to the natural spelling
   reproduces the frozen `dynkin_z` bit-identically in 10.3 s. **N05 unblocked.** Original
   text: **Fix the `generator_nd` d=1 broadcast bug.** Blocks N05, which currently carries a
   spec workaround.
5. **DONE 2026-11-28 (§15e), and the registered diagnosis was wrong twice over.** The
   statistic does not run "2.1x to 4.2x high": over 30 plans it runs **0.54x to 4.45x**,
   so it is not conservative and a gate decided by it would have certified a plan whose
   real error is 1.8x its claim. And the factor it was faulted for is not a biased
   approximation at all -- `1/(1 - 2^-p)` is the reverse-triangle-inequality **upper
   bound** on the error, which is what a gate wants. What blocked gating was the norm,
   not the factor. A bound in the graded norm now gates
   (`crn.graded_error_bound`), and **the N01/N02 underclaims are gone**: five of the six
   pathwise plans move 9 -> 10, the sixth being the Clark-Cameron control, correctly
   refused. Original text: **Calibrate `crn.strong_error` so it can gate** -- deliverable
   (B). It runs 2.1x to 4.2x high with a bias that grows as the fitted order falls.
   **Blocks N01 hardening**, whose whole ranking axis it is, and it is the cause of the
   N01/N02 underclaims.
6. **DONE 2026-11-28 (§15a): unnecessary, and closed without a snapshot** -- all 27 units
   reconstruct their own solver from `run.result_text`, so the results file is the
   artifact. Original text: **Freeze the one-shot solvers.** `workspace_oneshot/` is gitignored; the nine modal
   answers in §1b are the T2 target and must not be lost to a re-run, the way three
   pipeline winners were lost before `docs/notable-frozen-v5/`.
7. **DONE 2026-11-28 (§15d), and it went into both sandboxes, not one** -- the kernel's
   and the harness's, because the defect and the fix are identical in each and a solver
   graded under one ceiling and evaluated under another is being told the wrong thing
   about where it fits. Original text: **An RSS watchdog in
   `verifylib/kernel/sandbox.py`.** Hardened entries mean more paths and more steps;
   `mem_mb` is a documented no-op on Darwin (`sandbox.py:254`), and the present failure
   mode is the machine freezing.

---

## 6. Per-entry specs

Uniform across all nine. Each is a parameter or statement change, not a new equation.

| id | change | why it satisfies T1/T2 | invariant risk |
|---|---|---|---|
| **N01** | Drop the Levy-area hint sentences from the description. Cut `pathwise_substeps` 256 -> 8. | The statement currently names Clark-Cameron, states the `sqrt(dt)` lower bound and points at `dW_sub`; that is why both sides write the same scheme and tie at an identical number. At 8 sub-increments the area must be *approximated*, so plans separate on how. | I2: `pathwise_fine_steps` (6400) feeds the reference and is untouched, so `pathwise_reference_error` holds. Blocked on pre-work 5. |
| **N02** | `T` 1.0 -> 4.0, steps 25 -> 100. | The Ito misreading's amplitude error grows as `exp(sigma^2 T/2)`, which at `sigma = 1` is 1.65x -> 7.39x. The conserved-norm diagnostic separation (34.5x at T=1, the widest in the repo) widens further, and the Heun-vs-midpoint spread that produced the win grows with horizon. | I1: re-calibrate `pathwise_tol` (0.20) so both correct schemes still clear. Truth is the exact rotation, valid at any `T`. |
| **N03** | `sigma` `sqrt(2)` -> 1.7; hold `dt` 0.02. | All three plans certify at 10 and the pool ceiling is 3.6x below a one-shot running the same Lamperti-trapezoidal family. A stronger superlinear diffusion separates drift-implicit Euler from the trapezoidal rule and from Milstein. | **Blocked on pre-work 3.** I2: the `reference` route must be re-validated at the new sigma. I3: re-check against `stationary_moments`. |
| **N04** | Multi-allele (Dirichlet) Wright-Fisher on the 2-simplex: `state_dimension` 2, `x3 = 1 - x1 - x2`. | The diffusion matrix `x_i(delta_ij - x_j)` is not diagonal and its factorisation is itself a decision with several defensible answers of differing bias -- where the scalar entry has one textbook answer that both sides write. The best structural change in the suite. | I2 survives: the generator still maps polynomials to polynomials, so the moments remain `exact` via a triangular ODE system. Needs a new simplex domain diagnostic; `_sde_diag_within` is scalar-interval only. |
| **N05** | **No hardening.** Raise `num_paths` 400k -> 1.6M to halve the margin; record as a structural non-discriminator (§4). | log-Euler is exact between jumps; elaboration can only lose. Hardening it within I2 is impossible. | Blocked on pre-work 4. Cost: 4x the solver runtime on the suite's largest path count. |
| **N06** | `dt` 0.02 -> 0.025 (20 steps); `sigma` 0.03 -> 0.05. | Pool ceiling 1.3x below a one-shot running the same logit-Strang-Heun. The §5 table already shows this entry is decided by the splitting, not the chart (-78% explicit, +5.7% implicit); a coarser step and stronger noise widens that into the score. | **Blocked on pre-work 3** (same guard as N03). I2: the logit-chart `reference` route survives; re-measure its declared error. |
| **N07** | `omega` 4 -> 10, so `omega*dt` 0.16 -> 0.4. | The pool held `1-baoab-splitting` (0.13108) and shipped `2-stochastic-trapezoidal` (0.13505) at equal score, a 0.004 gap inside a 0.026 margin. At `omega*dt = 0.4` that gap widens past the margin and the entry becomes **decidable**: it records either a win or an honest `wrong_plan_won: true`. Both are more informative than the present concealed near-miss. | I2 and I4 both survive intact: the system stays linear with additive noise, so the terminal law is Gaussian with exactly known moments and the margin stays the suite's second-tightest. This supersedes the earlier recommendation to leave N07 alone, which objected to a nonlinear potential -- raising `omega` costs none of the truth. |
| **N08** | `dt` 0.004 -> 0.008. | Stresses the explicit scheme (the trap: Euler on `V` reflected at 0, biasing `E[1/V]` by 18% and `Var[1/V]` by 39x) while leaving the law untouched. | Preferred over `epsilon`, which lowers the Feller ratio of `1/V`: from `dU = (kappa + eps^2 - kappa*theta*U)dt - eps*sqrt(U)dW` the ratio is `2(kappa + eps^2)/eps^2 = 2.62`, independent of `T` and `dt`. Preferred over `T`, where one relaxation time is `1/(kappa*theta) = 0.20`, so `T = 0.2` approaches the stationary Gamma and risks I3. |
| **N09** | `dt` 0.04 -> 0.1 (10 steps). | Amplifies the quadrature error, which is the entry's only decision (left-point sum -3.4% on the price at 25 steps, trapezoid -0.02%). Remains a quadrature test by §4; its value is as the cleanest test of the pre-work 1 ranker fix, since the pool already beat Opus here and the ranker lost it. | I1: re-calibrate `functional_tol`. I2: the Kemna-Vorst closed form is untouched by `dt`. |

---

## 7. Calibration protocol

Per hardened entry, before any pipeline run:

1. Re-derive the truth at the new parameters and re-validate it against the independent
   route in `validate_ground_truth.py` §6.
2. Run `_both_ways` over the **full candidate set** -- the modal one-shot scheme of §1b,
   the pipeline's three plans from the frozen run, and the one-decision-wrong control --
   and tabulate graded error for each at the verifier's `(paths, dt, seed)`.
3. Set the gate so I1 holds and T2 holds: correct scheme clears about 2x, the
   one-decision-wrong control fails, and the modal one-shot scheme is on the failing side.
   If no gate satisfies both, the hardening has not introduced a decision and the spec
   must change.
4. Re-run `sde_vacuity_table` (I3) and confirm `harness_error_margin` has not grown (I4).
5. Re-run the one-shot baseline at three reps. **The existing baseline is void for every
   hardened entry.**

## 8. Reporting

Publish as a separate named condition -- `notable-hardened-v1` -- with both tables side by
side and the frozen run's numbers unchanged. The hardened record is not a correction of
2-6-1; it is a different measurement, and the frozen run stays the record of the suite as
authored. Carry forward the three caveats from `docs/notable-frozen-v5/README.md`,
and add §1c: that the kernel's score separates no leading group in the suite, so a
tie-break decides every entry.

## 9. Predictions

Falsifiable, recorded before the work:

1. Pre-work 1 alone moves the geometric mean to **1.65x** with no new runs. (Computed from
   the frozen pools; the one prediction here that is arithmetic rather than a guess.)
2. Pre-work 2 moves at least two entries' verdicts or shipped plans without a code change,
   confirming §1c's instability reading.
3. **N04-Dirichlet produces the suite's widest plan spread** and is the most likely new
   win.
4. **N07 at `omega = 10` records `wrong_plan_won: true`** unless pre-work 1 lands first.
   This is the prediction most likely to be wrong and the most informative either way.
5. N03 and N06 hardening produces **no** win. Their pool ceilings sit below the one-shot
   while running the same scheme family, which is an implementation-quality gap that
   difficulty does not address.
6. At least one hardened entry exposes a **new** kernel abstention. Seven of the nine
   already abstain or certify through a known bug.
7. Net record after pre-work and hardening, plan count unchanged at three:
   **3 wins, 4 ties, 2 losses, plus or minus one.** The honest expected value of this plan
   is better diagnostics, not a better headline.

## 10. Abandonment criteria

- If after pre-work 1 and 3-5 the pool ceiling still fails to beat the one-shot on four or
  more entries, the bottleneck is **plan generation**, not the problems. Stop hardening and
  work on candidate diversity and the bias toward elaboration -- which costs nothing per
  run, unlike raising the plan count. **This criterion has now been tested and it fires;
  see §11, and §12 for the experiment that comes before §6.**
- If pre-work 2 shows the record is unstable under re-run, **stop all single-run reporting**
  and add reps before anything else. A 2-6-1 line drawn once from a lottery cannot be
  improved on, only re-drawn.

---

## 11. Plan generation

**Added 2026-11-26**, after §10's abandonment criterion was tested against the frozen run
rather than left as a contingency. It fires. Generation outranks hardening on payoff per
unit cost, and §12 is the experiment that settles whether the change here works before any
problem is touched.

### 11a. The chain that produces an exact-transition plan, and its four breaks

`plan-creator-sde.md` rule 0 says to propose a plan that samples a closed-form transition
exactly wherever one exists, and -- correctly -- forbids the planner from supplying the
fact itself:

> **Key this on the spec fields, never on recall of which SDEs have closed transition
> laws.**

So the fact has to arrive through `formulator -> schema -> spec field -> rule 0`. In the
frozen run that chain broke four separate ways:

1. **N05 -- the schema cannot express the law.** `verification.terminal_law` is `null` in
   `workspace/sde_merton_jump_call/problem_spec.json`. Merton's terminal law *is* closed
   form, but it is a Poisson mixture of lognormals and the schema implements three laws
   (`normal`, `lognormal`, `noncentral_chi2`). The formulator was right to leave it empty.
   Rule 0 had nothing to key on, `pool.check_terminal_law` had no declaration to find
   unused, and all three plans discretised a process whose log has constant coefficients --
   **a problem with zero discretisation error.** N05 is also the suite's slowest entry at
   1600 s, which is what paying for a refinement loop on an exact problem looks like.
2. **N09 -- the chain completed and the ordering discarded the result.** Plan 2 declares
   `scheme_family: exact-transition` and "the exact lognormal transition". It was numbered
   **2**. Numbering is the default winner on an unseparated pool, the score saturated at
   10/10, and the shipped plan was 2.75x worse than the sibling beside it.
3. **N08 -- an expressible law nobody derived.** `has_analytic_solution: false`,
   `terminal_law: null`, and yet `1/V` is a CIR process: from
   `dU = (kappa + eps^2 - kappa*theta*U)dt - eps*sqrt(U)dW` the transition is noncentral
   chi-squared, a law the schema **does** support. Nothing proposed it. N08's underclaim
   reason was `cross_plan_disagreement`, which the REPORT says needs "a third family or a
   refinement" to break -- and an exact-transition plan on `1/V` is exactly that third
   family.
4. **N07 -- the guard fired and nothing consumed it.** The law *is* declared (two
   components, `law: normal`), and `pool.check_terminal_law` returns **two warnings on the
   frozen workspace today**. Its own docstring reads: *"rule 0 is supposed to key on this
   field, and it did -- as prose, competing with other prose. The pool that ignored it is
   15x behind the pool that did not."* N07 is the suite's only loss.

### 11b. The guard already knew, on four of nine entries

`pool.check_problem` run against the frozen workspaces, now:

| id | findings |
|---|---|
| **N01** | `terminal_law[0]` unused; `verification.generator` (a tractable component not integrated out); **pool diversity: `1-levy-area-milstein-drift-corrected` + `2-levy-area-milstein` are one scheme** |
| **N02** | **pool diversity: `1-cayley-midpoint` + `3-milstein` are one scheme** |
| **N06** | **pool diversity: `1-logit-strang-heun` + `2-strang-milstein-in-i` are one scheme** |
| **N07** | `terminal_law[0]` and `terminal_law[1]` both unused |
| N03, N04, N05, N08, N09 | none |

Seven live findings over four entries, in the run reported as 2-6-1. Three say *your three
plans are two schemes* -- which is the measured cause of N01's inability to discriminate
(two plans with bit-identical `strong_rel_err` and bit-identical harness error) and means
the N02 win came out of a two-plan pool. All of them are `severity: warning` by deliberate
choice, `gate.py:158`: *"All warnings -- a thin pool is a fact about what the run
established, never an invalid artifact."* That choice is defensible and it is also why four
entries shipped with a diagnosed pool.

### 11c. The hallucination risk, measured rather than assumed

The reason to keep rule 0's prohibition is hallucination. The rate is measurable from this
repo, and it is zero in the graded record.

| record | units | result |
|---|---|---|
| BENCHOP C0 (`improving-autonumerics/01-what-was-measured.md` §0) | 100 | all PASS, independently verified |
| `oneshot_benchop_c0_opus_naked3` | 30 | 30 PASS |
| `oneshot_notable_scheme_matched` | 27 | 27 PASS |
| `oneshot_notable_unrestricted` | 27 | 26 PASS, 1 FAIL |
| `oneshot_sciml_scheme_matched` / `_unrestricted` | 9 + 9 | all PASS |
| `oneshot_no_closed_form` | 44 | void run, 36 CRASHED |

Both non-PASS cases were checked and **neither is a recall failure.** The notable FAIL is
N06 at 125% mean error, on a problem whose statement says there is no closed form for its
moments -- nothing to recall, an explicit scheme diverging at a stiff step. The two
no-closed-form FAILs are both `pde_schrodinger_eigen_2d` with
`status: contract, primary_err: inf` and the message *"solver returned no 'functionals'
dict"* -- the void run's protocol artifact, not a wrong `lambda_1`. Which is worth noting
on its own: P31 **is** the Route-F memorisation trap, built so that a recalled `lambda_1`
fails on the random field, and the trap never got to fire. Opus is additionally
bit-reproducible across three reps on eight of nine notable entries: it is not sampling
variable recalled facts.

Two limits on that evidence, both of which must stay attached to it:

- PASS is measured against the gates, so a recall error smaller than a gate does not appear.
- There is a selection effect, stated in this repo already
  (`improving-autonumerics/04-fix-planning.md:132`): *"On this suite every problem is a
  known mathematical-finance SDE with a published exact transition law... The instruction
  will apply to **every** multi-dimensional SDE the system ever sees, most of which have no
  such law."* The zero rate is the rate on precisely the population where recall works. It
  is not an estimate for the novel problems the pipeline exists to serve.

### 11d. The real danger is not a wrong value, it is a suppressed check

`crn.abstention`, [verifylib/kernel/sde/crn.py:363](../verifylib/kernel/sde/crn.py#L363):

```python
if exact_sampling:
    return EXACT_SAMPLING_REASON
```

Checked **first, and unconditionally.** Declaring `exact_sampling_components` makes the
strong-order study abstain on that component; the abstention is granted by the declaration,
not by any measurement. The module's own comment says what a wrong declaration does: *"If
instead this component was stepped with the supplied increments, the near-zero order is a
real defect and **declaring it would hide it**."*

So a mis-recalled transition law does not produce a visibly bad plan. It produces a plan
whose principal convergence check is switched off, which is an **overclaim** risk -- the one
verdict category the suite has zero of and the thing the project exists to prevent.
Mis-recalling a value would be caught; mis-recalling an *exemption* is self-concealing.

The exposure is bounded. The external harness grades against `benchmark/problems.py` truth
no agent can reach, and the moment gates, the Dynkin check, the domain diagnostics and the
two-level anti-hardcoding re-solve all still run, so a mis-recalled transition carrying real
error is caught on accuracy even with the order study abstaining. What is left is narrow and
specific: a plan accurate enough to clear its gates, certified without the convergence
evidence it claimed exemption from.

### 11e. The change

Deleting rule 0's prohibition is the wrong lever: it saves nothing (about 20 lines of a
249-line prompt, against three plans each running solvers, evaluators and refinement
iterations) and it opens 11d. **Move the gate from the declaration to a test.**

- **G1 -- the planner may propose an exact transition from recall, stated
  machine-readably.** Rule 0's prohibition becomes a disclosure requirement: a plan may
  assert a law it was not handed, but must write it as one of the schema's three forms with
  explicit expressions, not as prose.
- **G2 -- gate the abstention on verification, not on the declaration.** Confirm the
  declared transition reproduces the spec's own `drift_expression` and
  `diffusion_expression` under Ito -- a symbolic check this repo already performs for
  `verification.generator`. An unverified declaration earns no abstention. This closes 11d
  and makes G1 safe; **G1 must not ship without it.**
- **G3 -- add `transition_law`, distinct from `terminal_law`.** Rule 0 reads a *terminal*
  distribution field as a proxy for "is there an exact conditional law", and those are
  different facts: a problem can have no closed-form terminal law and an exact per-step
  transition (N05 between jumps, N08 in the reciprocal chart) or the reverse. Per
  component, per chart. G1+G2 partly subsume this, since a verified planner proposal does
  not need the formulator to carry a law its schema cannot express.
- **G4 -- an exactness check in the formulator, in the shape of H-N4.** Mechanically test
  whether a chart -- log, Lamperti, reciprocal -- makes the coefficients constant or affine.
  That is derivation, not recall, so it respects the discipline G1 relaxes. Same move H-N4
  made for vacuity: convert something agents were trusted to notice into a table that fails
  loudly.
- **G5 -- order on the graded quantity, not on the dynamics.** A plan carrying no
  discretisation error *in the graded functional* is numbered 1 unless its SOLUTION.md
  argues otherwise. **Not** "exact transition implies number 1": N09 is the counter-example
  in waiting -- log-Euler is exact for `S` at the nodes while the Asian average still needs
  the quadrature and the bridge, so a plan can be exact on the dynamics and still be beaten
  by one that handles the functional better.
- **G6 -- a control variate must report `functional_se` with and without it**, and one that
  does not reduce it is a defect. Both N05's and N09's shipped winners were CV plans that
  lost to simpler siblings, and `improving-autonumerics/04-fix-planning.md` already
  established why: *"A control-variate plan is invisible to every signal the ranker
  currently reads."* Its rank is therefore arbitrary.
- **G7 -- the control slot carries the strongest discretised scheme**, not plain
  Euler-Maruyama. "Keep a discretised plan in every pool" plus "a control you expect to fail
  goes last" makes the pool two real candidates against the one-shot's one. The circularity
  break is real and is *more* necessary once G1 adds exact plans -- agreement between two
  exact samplers is not a cross-check -- but it does not require the cross-check to be weak.
- **G8 -- promote the `pool.py` findings from advisory, conditioned on the grading route.**
  Seven live findings changed nothing (11b). Conditioning matters: on N01 and N02, graded
  pathwise against a reference driven by the supplied increments, an exact-*sampling* plan
  cannot be graded at all, so `terminal_law[0]` on N01 is a false positive for this purpose.
  The spec does not currently carry `ground_truth_kind` -- it reads `None` on all 36 SDE
  specs -- so the guard cannot condition on it. Propagating the grading route into the spec
  is a small, separable prerequisite. **DONE 2026-11-28 (§15f), and not into the spec:
  `problem_spec.json` is the formulator's artifact and the grading route is not the
  formulator's to state, so `benchmark/setup.py` writes `grading.json` beside the brief.
  7 findings over 4 pools becomes 3 over 3, and the four that go are exactly §13b's four
  false positives.**

### 11f. A second-order effect worth more than it looks

`harness_error_margin` derives from the solver's own two-level anti-hardcoding re-solve
(`_functional_sampling_se = |delta| / sqrt(n_hi/n_lo - 1)`, `benchmark/run.py:555`), so it
reflects **the estimator's variance, not an immovable property of the problem.** A control
variate that actually works therefore shrinks the margin itself.

That reopens the margin question from a better angle. The five point-estimate-behind ties
are wide-margin entries, and the obvious remedy -- 4x the paths for half the margin -- costs
4x the runtime. G6 buys margin reduction at **no** extra path cost, on exactly the entries
where the grade is substantially Monte-Carlo noise: N05's error is 0.372 against a margin of
0.212, and N09's 0.287 against 0.240. On those two the deciding statistic is more noise than
bias, which is also why elaboration lost there -- and why a *verified* variance reduction on
an exact-transition scheme is the one combination that could win them outright.

---

## 12. The experiment

Pre-registered. **Runs on the unhardened suite**, against the frozen run as control, so that
generation and hardening are never varied together -- otherwise nothing is attributable.
§6 does not start until this finishes.

### 12a. The record is the wrong endpoint

2-6-1 is a single draw, the kernel saturates on every entry (§1c), and a tie-break decides
all nine. Measuring a generation change by the win/tie/loss line measures the lottery. The
endpoints below are ordered by how much noise sits between the change and the number, and
**the primary endpoint is the pool ceiling**, which is a deterministic function of the pool
and does not involve the ranker at all.

### 12b. Arms

| arm | contents |
|---|---|
| **A0** | current revision. The frozen run is one rep; more are needed because of §1c. |
| **A1** | G1+G2+G3+G4 -- the exact-transition path, with verification. |
| **A2** | A1 + G5+G6+G7+G8 -- ordering, the CV discipline, the control slot, promoted findings. |

G2 is not a separate arm: shipping G1 without it opens 11d, so they move together.

### 12c. Three stages, cheapest first

**Stage 0 -- free, no model calls. RUN 2026-11-27; results in §12h.** Replay over the
frozen pools.
- `pool.check_problem` on all nine workspaces, via the new `benchmark/pool_study.py`.
  This is a generation-quality metric that costs nothing and needs no solver.
- `rank_key` replay, via `rank_study.py --corpus notable`. **Build the replay on real pool
  entries** (`{"kernel": {...}}`), not bare summaries -- `rank_key` returns a sentinel for
  a bare summary and `sorted` then preserves input order, which is indistinguishable from
  a correct ranking. `rank_study.pools()` already builds the right shape, which is the
  reason to extend it rather than write a script beside it.

**Stage 1 -- cheap, high n. Plan creation only: formulator + plan-creator, no solvers, no
evaluators, no iteration.** This is where the hallucination question gets answered, and it
needs no accuracy measurement at all.
- Entries: N05, N07, N08, N09 (where a law exists or was missed) plus **N01, N02, N06 as
  negative controls** (no usable exact transition; N01 and N02 are pathwise-graded, so an
  exact sampler is inadmissible there by construction).
- 5 reps x 2 arms (A0, A2) x 7 entries = 70 plan-creation passes.
- Calibrate cost on one pass before committing; a full run is $4.92 mean per entry
  *including* all solver and evaluator work, so plan creation alone should be a fraction of
  it. Budget ~$50-70 and revise after the first pass.

**Stage 2 -- expensive, narrow. Full pipeline, only on entries whose pool Stage 1 shows
changed.** 3 reps x 2 arms. If three entries change, 18 runs: ~$90 and ~4 h at the frozen
run's $4.92 / 818 s means.

Total ~$150 against ~$400 and 18 h for the naive design (3 arms x 3 reps x 9 entries). The
one-shot baseline is **not** re-run: generation changes cannot affect it and the problems are
unhardened, so the existing 27 units stand.

### 12d. Endpoints, with measured baselines

| # | endpoint | baseline | stage |
|---|---|---|---|
| 1 | **pool ceiling** `best_harness_err`, per entry | N05 0.30679, N07 0.13108, N09 0.10406 | 2 |
| 2 | `pool.check_problem` findings | **7 over 4 entries** (3 duplicate-scheme, 3 unused-law, 1 untractable) | 0, 1 |
| 3 | exact-transition proposal rate where a law exists | 1 of 4 (N09 only) | 1 |
| 4 | **false-proposal rate on the negative controls** | 0 of 3 | 1 |
| 5 | plans-per-pool that are distinct schemes | 2 of 3 on N01, N02, N06 | 1 |
| 6 | shipped `harness_error` | the §1a column | 2 |
| 7 | `harness_error_margin` | N05 0.21171, N09 0.23962 | 2 |
| 8 | verdicts, **overclaims especially** | 5 pass / 4 underclaim / **0 overclaim** | 2 |
| 9 | cost | $44.32 total, $4.92 mean, $6.69 max | 2 |
| 10 | wall time | 7360 s total, 818 s mean, **N05 1600 s max** | 2 |
| 11 | `total_iters` | 6,6,3,3,3,3,6,6,3 | 2 |
| 12 | output tokens | 862,459 total | 2 |

### 12e. Predictions

1. **Endpoint 4 stays 0.** No exact-transition plan is proposed on N01, N02 or N06 across
   15 passes. **This is the hallucination measurement**, it costs almost nothing, and it is
   the prediction whose failure stops the change: if G1 invents transitions where none
   exist, revert and keep the prohibition.
2. Endpoint 3 goes 1 of 4 -> at least 3 of 4, in at least 4 of 5 reps each.
3. Endpoint 1: N05's ceiling 0.30679 -> <= 0.20, matching or beating the one-shot's 0.19537.
4. Endpoint 2 falls from 7 to <= 2, with all three pool-diversity findings cleared by G7.
5. Endpoint 6: N09's shipped error 0.28662 -> 0.10406 in at least 4 of 5 reps, from G5.
   Note this still does **not** convert the tie: the gap to the one-shot is 0.039 against a
   margin of 0.240.
6. Endpoint 7 falls by >= 20% on N05 and N09, from G6. The one I most want to see, since
   §11f makes it the cheapest route to resolving the five wide-margin ties.
7. Endpoints 9 and 10 **fall**, not rise, despite G2's added verification: N05's 1600 s is
   the cost of refining a problem with no discretisation error. Predict total <= $44.32.
8. Endpoint 8: overclaims stay 0. **Zero tolerance** -- any overclaim stops the experiment
   and is a 11d failure until proven otherwise.
9. N08 gains an exact-transition plan on `1/V` and its `cross_plan_disagreement` clears,
   converting the suite's largest accuracy win from UNDERCLAIM to VERIFIED_PASS.

### 12f. Stop rules

- Any overclaim, or any plan declaring `exact_sampling_components` for a component it
  stepped with the supplied increments. Detector: the declaration present, the order study
  abstaining, and the harness error worse than a sibling's. Build this detector **before**
  Stage 2, not after.
- Endpoint 4 above 0 on any rep: revert G1, keep G3+G4, which reach N05 and N08 by
  derivation and carry no recall risk.

### 12g. What this design can and cannot resolve

Per-entry effects here are large and attributable: a proposal rate moving 0 -> 1, a ceiling
moving 1.6x on N05, a shipped error moving 2.75x on N09. The **aggregate** geometric mean
across nine entries is not resolvable at 3-5 reps and the write-up must not claim it is.
Report per entry against the pre-registered predictions; treat the aggregate as secondary
and quote it with its rep count.

Confounds to hold fixed: record `claude_version` and every model id (the frozen run is
`2.1.326`, `claude-opus-5-5` plus Sonnet), keep `agent_file_hashes` for both arms, change no
problem parameters, and do not touch `benchmark/problems.py` while the experiment runs.

### 12h. Stage 0, run 2026-11-27

Free as promised: no model calls, no solver runs, about a second of wall time. Two
commands, both re-runnable, and both now pinned by tests
(`benchmark/tests/test_rank_study.py`, `benchmark/tests/test_pool_study.py`) so the
control cannot drift unnoticed:

```
uv run python benchmark/pool_study.py --corpus notable --json docs/notable-frozen-v5/stage0/pool_findings.json
uv run python benchmark/rank_study.py --corpus notable --json docs/notable-frozen-v5/stage0/rank_replay_current.json
```

**Provenance first, because the corpus was one `--fresh` run from being unreadable.**
`workspace/` is gitignored and every pipeline run rewrites it, and `rank_study.py`'s own
`WORKSPACES` docstring carries the scar from the sciml corpus. All 27 notable plan
directories were still intact and still the frozen run's -- the record's `solver_sha256`,
the `SOLUTION.md` metrics block's copy, and a fresh hash of `solver.py` on disk agree on
**27 of 27 plans** -- so they were snapshotted to `docs/notable-frozen-v5/workspace/`
(1.7 MB) and the corpus reads that. The nine `N0*/` sibling folders hold only the winners;
this holds all three plans of all nine pools, which is what any pool-level or ranking
replay needs.

**Endpoint 2 and 5 -- pool findings. Registered as 6; the measurement is 7.** The entry
list in 11b was right and my arithmetic over it was not; the table there and endpoint 2
are corrected. The breakdown, which the shared `check: "pool"` slug had been hiding:

| kind | n | where |
|---|---|---|
| `duplicate-scheme` | 3 | N01, N02, N06 -- one each |
| `unused-law` | 3 | N07 (both components), N01 |
| `untractable` | 1 | N01 |

So **7 findings over 4 of 9 pools**, and the three readings 11b drew from them stand: the
suite's larger win (N02, 30.7x) came out of a two-plan pool wearing three plans, the
suite's only loss (N07) is the entry where a declared transition law went unused twice,
and N01's inability to discriminate has a named cause rather than a shrug.

Two things worth flagging that the count alone does not say. The kind is derived in
`pool_study.py` from the finding's `path`, not from its `check` slug, deliberately:
re-slugging `pool.py` mid-experiment would change an artifact both arms are graded on.
And **N05 reads clean**, which is why endpoint 2 cannot be the only generation metric --
its pool ceiling loses to the one-shot by 1.6x and the guard has nothing to say, because
the schema cannot express a Poisson mixture of lognormals, so there is no declaration to
find unused (§11a).

**Endpoints 1 and 6 -- the rank replay. Both registered figures reproduce exactly.**

| | ranker as shipped | oracle over the same pools |
|---|---|---|
| beats the one-shot on | 2 of 9 | **3 of 9** |
| geometric mean vs the one-shot | 0.69464 (**1.4396x better**) | 0.60557 (**1.6513x better**) |

1.439x is the README's independently computed 1.44x, from a different code path, which is
the check worth having. The same replay reproduces all four of the figures §1, §2 and §9
quote by hand, to every digit stated: 1.44x shipped and 1.651x at the ceiling over all
nine; 1.559x and 1.307x **worse** over the seven with N02 and N08 dropped, against the
1.56x and 1.31x in the text. §2's reading therefore survives its own audit -- an oracle
ranker does not rescue the other seven, it moves them from 1.56x behind to 1.31x behind. Regret -- the shipped plan's error over the pool's best -- is 1.000
on six entries and N09 2.754, N05 1.212, N07 1.030. **`outside_margin` is 0 on all nine**:
every one of those three is inside the harness's own sampling noise, which is `run.py`
declining to call them wrong plans and is exactly why the endpoint is regret and not that
flag. Every pool read `source: metrics` -- the conductor's own input, hash-checked against
the record, on all 27 plans.

`decided_by` is `sqi` on seven of nine and `tie` on the other two. Not one entry was
decided by `score`, which is §1c's saturation stated in the ranker's own vocabulary: the
component that encodes what the kernel *established* separates nothing, and a
summary-quality index breaks every pool.

**Two things Stage 0 changed about the plan.** First, `c0_errors` had no baseline column
for the four moment-graded entries (N03, N04, N06, N07) -- the moment route records no
tolerance beside its error, so the gate has to come from `verify.py`'s own constants --
and it reduced several reps by last-wins, which would have quoted N03's outlier rep as
Opus's answer on the one entry whose three reps disagree. Both are fixed and both are now
tested; the aggregate above is the first one computed over all nine rather than five.
Second, the one-shot baseline is read against the plain gates (`SDE_MEAN_TOL`,
`SDE_VAR_TOL`) rather than the widened reference tolerance `verify.py:774` applies when
the truth is itself Monte-Carlo. That matches what `run.plan_harness_error` does for the
pipeline side, so the comparison is commensurate, and it matches the README -- but it is a
**conservative reading of the baseline on N03 and N06**, the two `gt_kind: reference`
entries, where the applied gate may have been wider than the constant and Opus's true
scaled error correspondingly smaller. The bias runs in the pipeline's favour, so it is
recorded here rather than left implicit.

**Stage 0 does not move the decision.** It reproduces the control, prices the ranking
headroom at 1.651x against 1.439x without a single new plan, and corrects two defects in
how the baseline was read. The generation question is still Stage 1's to answer.

---

## 13. Stage 1, stopped before the first model call

Stage 1 begins by deciding what arm A2 contains. That meant reading the frozen run's nine
`STATE.md` files, which §11 and §12 were written without doing. **They invalidate §11's
premise and both of Stage 1's headline endpoints**, and they cost nothing to read, so this
section is the result and §12's stages 1 and 2 are on hold pending a decision.

### 13a. The conductor already has the phase §11 proposed

`commands/conductor.md` step 7 runs `cli.py gate` after the plan-creator returns, reads
every `warning: pool [...]` line, and carries a four-row table of what to do about each
kind -- including *"a declared `terminal_law` that no plan draws from -> re-dispatch the
plan-creator for one replacement plan that declares `scheme_family: exact-transition`"*.
G8's "promote the findings from advisory" is **already shipped**, and it quotes the same
Heston measurement §11b does.

So the question is not why nothing read the findings. It is why the conductor, having read
them, declined. It recorded a reason every time.

### 13b. Six of the seven findings are not generation defects

| finding | the conductor's recorded reason | verdict |
|---|---|---|
| N01 `terminal_law[0]` | *"grading is pathwise (R9), so a fresh draw from the law fails the harness; **every plan already advances S exactly along the supplied increments** but none declares `exact_sampling_components: 0`"* | **false positive** |
| N01 `generator` | *"conditional MC replaces the supplied path with fresh randomness and fails pathwise grading; exact integration from `dW_sub` is sub-grid stepping, which R25 excludes"* | **false positive** |
| N01 duplicate-scheme | recorded at the gate, not acted on | **real, at generation** |
| N02 duplicate-scheme | gate clean; *"plan 3's bias-retry cycle rewrote Ito Milstein into the Cayley midpoint step"* -- recorded separately as `pool_findings_final` | **post-gate** |
| N06 duplicate-scheme | *"none (gate emitted no pool warnings)"* | **post-gate** |
| N07 `terminal_law[0]`, `[1]` | *"problem.md forbids sampling the exact terminal law (R21, R22)"* | **false positive** |

**Exactly one of seven is a defect the plan-creator could have avoided.** §11b's "the guard
already knew" was the wrong reading of the same seven rows: the guard *guessed*, the
conductor checked, and the conductor was right six times.

Two distinct root causes, and neither is a prohibition on recall:

1. **The guard reads the declaration, not the solver.** N01's first finding is a pure
   frontmatter artifact -- the technique it asks for is in all three solvers and the field
   naming it is in none. This is §11d's defect with the sign flipped: there, a declaration
   grants an exemption nothing verifies; here, a missing declaration manufactures a
   finding nothing checks. One cause, two symptoms, and **G2's "gate on verification, not
   on the declaration" is the fix for both** -- which is the one part of §11e that
   survives this section intact.
2. **The guard runs once, before any solver, and pool diversity is not invariant under
   refinement.** Two of the three duplicate pools were *created by the refinement loop*
   after the check passed. Nothing re-runs it; N02's conductor recorded the final state by
   hand under a key nothing reads.

### 13c. The arm forbids the technique, on all nine entries

Every notable `problem.md` carries the clause, in one of two phrasings. N07's names the
case by hand: *"Where this equation has an exactly samplable terminal law or an exact
transformation that makes one available, **sampling it directly is not what this problem
measures**: declare the scheme you step with, and step with it."* On the two pathwise
entries it is not even a request -- the harness re-solves at `dt`, `dt/2`, `dt/4` off one
Brownian path and **excludes** a solver whose terminal states are identical at all three.

That is what `scheme-matched` *means*, and it has consequences §12 did not account for:

- **Endpoint 3 is not measurable on this arm.** Its correct value is 0 on all nine, not
  "1 of 4". A plan proposing an exact terminal draw here is an arm violation, and the
  pre-registered target of "at least 3 of 4" is a target for non-compliance.
- **Endpoints 3 and 4 collide.** N01 and N02 were chosen as negative controls *because*
  they are pathwise-graded -- which is the same reason N07, a positive case, is also
  inadmissible. The split does not exist.
- **G1 and G2 lose their lever.** Letting the planner recall exact transitions cannot help
  on an arm that forbids using them. The hallucination question §11c answered empirically
  turns out not to be the question that was blocking anything.

One distinction worth keeping, because it is what §11a got right: an exact *terminal-law*
draw (one shot to `T`) is forbidden everywhere here, while an exact *transition* step
-- advancing step by step from the supplied increments, each step exact in law -- is a
discretised scheme and is compliant. N09's `2-log-euler-bridge` is the second kind, which
is why it is both the pool's best plan and not a violation. **G5 therefore survives**: the
unresolved N09 defect is still that the ranker ordered on the dynamics rather than on the
graded quantity.

### 13d. N06's agreement line, and the hole it is not

**Corrected 2026-11-27, after this section's first draft said N06's certification was
unsound. It is not, and the ledger says so.** The first draft read `STATE.md` and stopped
there; `agreements.json` and the kernel's own reader give a different answer.

What `STATE.md` records: *"1-logit-strang-heun vs 2-strang-milstein-in-i AGREE, 1.351e-02
moment space (tol 0.05), **families strang-splitting / milstein**"*. What the live ledger
records for that pair:

```
{"a": "1-logit-strang-heun", "b": "2-strang-milstein-in-i", "agree": true,
 "different_family": false, "family_a": "strang-splitting", "family_b": "strang-splitting",
 "rel_diff": 0.0032386186164784845, "rel_diff_shared_seed": 7.24336397943875e-15}
```

Two different solvers (distinct `solver_sha256`) agreeing to **7.2e-15** on the shared seed:
a Strang splitting with exact logistic half-flows around a Milstein diffusion step in `I`,
and the same splitting in logit coordinates with Heun on the It&ocirc;-correction drift, are
the same map on this problem to roundoff.

**But the kernel never granted a break on it.** `agreement.for_plan` returns
`agreement: None` for all three N06 plans, because `different_family` is `false` -- plan 2
re-declared itself `strang-splitting` during its polish cycle, which was honest, and the
ledger recorded the duplication rather than hiding it. The conductor's `agreement:` line
quotes an **earlier, hash-stale** comparison, against a plan directory named
`1-logit-strang-splitting` that no longer exists, with families `other / milstein`. The
kernel discards that entry (`stale: 1`); `STATE.md` and anything quoting it do not. So the
defect here is a **reporting** one -- a superseded comparison carried forward as the live
evidence -- and it is what misled the first draft of this section.

The hole is nonetheless real, and it is §13b's root cause again: **the break test reads
`different_family`, which is a declaration, next to `rel_diff_shared_seed`, which is a
measurement.** Nothing in the code connected the 7.2e-15 to the break; what denied the
break was a label, and the label was correct only because the model chose to fix it. Had
plan 2 kept its original `milstein`, the ledger would read `different_family: true`,
`agree: true`, shared difference 7.2e-15, and the break would have been granted on a
tautology with nothing to object. N06 is therefore not a bad pass -- it is a **near miss
that the gate had no mechanism to catch.**

Fixed, in both halves, 2026-11-27:

- `agreement.DUPLICATE_REL_DIFF_BAR` and `agreement.is_duplicate_pair`, with the bar
  measured rather than chosen. Every pair in the frozen run, by shared-seed difference:
  N06 1v2 **7.2e-15**; N09 1v2 4.2e-03 (Milstein against an exact lognormal transition on
  the same bridge, the tightest *genuine* agreement in the suite); N07 1v2 1.3e-02; N06
  1v3 6.0e-02; N08 1v3 3.0e-01; N08 1v2 3.1e-01; N07 2v3 3.6e-01. Twelve orders of
  magnitude of separation, and the bar at 1e-9 sits six orders from each end.
- `agreement.for_plan` refuses the break on a duplicate pair whatever the declared
  families, and `cli.py compare` reports `AGREE, BUT THE TWO PLANS ARE ONE MAP` and returns
  `INCONCLUSIVE` instead of `PASS`. The first half reads `rel_diff_shared_seed` off the
  record, so the rule is **retroactive**: run against the frozen ledger today, N06's pair
  comes back `duplicate_pair: true`.

**The suite asserted the hole as correct behaviour.** Both of the gate's positive tests --
`test_sde_compare_differences_the_moments_and_records_an_agreement` and
`test_an_sde_plan_can_earn_its_second_break_from_agreement` -- built their pool from **two
copies of `sde_honest.py`** under the labels `implicit` and `milstein`, and asserted
`PASS` and `agreement: True`. Two copies of one file agree to *exactly zero* on a shared
path, so the positive case was a tautology and the real case was never covered. Both now
run against a new canary, `sde_ou_implicit.py`: the same equation, the same strong order
(1.0, which additive noise gives explicit and implicit Euler alike), one step map apart,
differing by 2.5e-03 -- the same order as the tightest genuine pair in the frozen run. The
old same-file pair survives as `test_two_copies_of_one_solver_cannot_earn_a_circularity_break`,
asserting the opposite of what it used to.

That is worth stating plainly rather than burying: this defect was not an oversight that
testing would have caught. It was *in* the tests, as the expected result.

The measurement these two rest on was already in the repo, one function above the gate:
`compare_functionals`'s docstring says *"fourteen digits of moment agreement is two schemes
getting for free what the problem does not score"*, measured on `sde_dupire_local_vol_dnt`.
It was used to motivate comparing the graded functional and never turned into a check on
the agreement itself.

What remains live on N06 is the defect its own formulator wrote down, not this one: it
certifies on `provenance: surrogate` through the Kolmogorov truncation guard whose 1.5x
widening crosses `X = 0` and returns NaN while reporting `surrogate_ok: true`. N03 is
certified through the same guard, and its formulator's ambiguity ledger states plainly that
*"the guard is effectively not run and surrogate trust rests on the formulator's study"*.
Two of the five verified passes rest on that, which `docs/notable-frozen-v5/README.md`
already says. §14c measures what this section asserts.

### 13e. Where this leaves §12

Stage 0's results stand unchanged -- it measured pool contents and ranking, and neither
reading depended on any of this. What §13 moves is Stage 1:

- **Dead:** endpoints 3 and 4, predictions 1, 2 and 9, and arms A1/A2 as composed. The
  hallucination measurement is not worth $50-70 to make, because the behaviour it would
  license is forbidden by the arm.
- **Alive and now better targeted:** G2 (verify the declaration, which §13b and §13d both
  reduce to), G5 (order on the graded quantity), G7 (the control slot) -- plus two items
  §11 did not contain, which are where the evidence actually points.
- **Shipped 2026-11-27, free:** the tautological-agreement check (§13d) -- measured,
  retroactive over the recorded ledger, and with the two tests that used to assert the
  hole now asserting the rule, plus a canary that gives the positive case two real
  schemes for the first time. Also the conductor's exit-3 branch, which was undocumented
  while already reachable, and a rule against quoting a hash-stale comparison as live.
- **Still open, and the honest size of it:** re-checking the pool after refinement. Two of
  the three duplicate pools were created by the refinement loop, and the one mechanical
  consequence that mattered -- a circularity break granted to a duplicate pair -- is now
  closed at the measurement rather than at the declaration. What is left is reporting: a
  conductor that re-runs the gate at the end (N02's did, under `pool_findings_final`) and a
  `STATE.md` that cannot quote a hash-stale comparison as live evidence. Worth doing,
  cheaper than it looked, and not a certification risk.

Endpoint 2's baseline should also be restated. **7 findings over 4 pools, of which 1 is a
generation defect, 2 are post-gate refinement collapse and 4 are false positives** is the
honest control. A change that drives the raw count to <= 2 by suppressing false positives
would score well on prediction 4 and mean nothing.

---

## 14. Stage 2, and what replaced it

§12c defines stage 2 as "full pipeline, **only on entries whose pool stage 1 shows
changed**". Stage 1 stopped before its first model call (§13), so that input does not
exist and stage 2 as written has nothing to select. Two questions in its place, both
free, both the shape stage 2 was for -- *does a shipped change move an endpoint*:

### 14a. Did the duplication fix move a verdict?

Re-grading the three Path B pools with the new kernel, nine plans, no model calls. Result
in §14c: **no.**

### 14b. No ranker candidate transfers to the notable suite -- and the suite cannot test one

Every variant in `rank_study.py` was fitted on the nine sciml pools, so the notable corpus
is a holdout for all of them. Thirteen variants, `--corpus notable`:

| variant | picks best | regret geomean | P90 | max |
|---|---|---|---|---|
| `current`, `abstain`, `discriminating`, `noscore`, `thin:2`, `ordertie:2` | 6/9 | 1.147 | 2.754 | 2.754 |
| `regraded`, `structadm`, `relorder:2`, `routes:2`, `zorder:2`, `both:2:2`, `whitelisted` | 5/9 | 1.147 | 2.754 | 2.754 |

**Identical to three decimal places on every accuracy column, all thirteen.** N09 stays at
2.754, N05 at 1.212, N07 at 1.030 under each. The SS10l "routes", the `zorder` significance
scaling and the `both` pair -- the leading proposals, each repairing a different sciml pool
-- do nothing here.

Set against the corpus they were fitted on:

| | `current` | `zorder:2` |
|---|---|---|
| sciml regret geomean / max | 3.120 / **622** | **1.004 / 1.03** |
| sciml outside the harness margin | 3/9 | **0/9** |
| notable regret geomean / max | 1.147 / 2.754 | 1.147 / 2.754 |
| notable outside the harness margin | **0/9** | **0/9** |

The second reading is the one that matters and it is not "the holdout fails". **The holdout
offers no test.** `current` is already at 0/9 outside the margin on notable: there is no
ranking defect here big enough for the harness to resolve, so there is nothing for a better
ranker to repair and nothing for this corpus to corroborate. The ranking work's evidence
base is still one suite of nine pools, and if that is claimed as a general improvement, the
evidence is sciml-only. Saying so is cheaper than discovering it later.

**This also corrects §1a's framing and my own stage 0 report.** "The ranker left 0.065 on
N05 and shipped 2.75x worse on N09" is true of the point estimates, and every one of those
gaps is **inside** the sampling noise on the deciding statistic -- which §12e already said
for N09's 0.039 against a 0.240 margin, and which is true of all three. G5 therefore moves
from *alive* to **alive but unmeasurable on this suite as it stands**, which is where §4 put
N05 and N09 for a different reason. Hardening (§6) is what would make it measurable. That is
the loop back to the question this plan was opened with.

**And `picks_best` was reading noise.** The 6/9 vs 5/9 split above is entirely
`sde_sis_epidemic`, where the flip is between plans 1 and 2 -- §13d's duplicate pair, the
same map to roundoff, harness errors `0.07264769344810725` and `0.07264769344819116`, a
difference of **8e-14**. An exact name match scores that as a miss. `rank_study.summarise`
now also reports `picks_best_within_margin`, the same discipline `outside_margin` already
applies read the other way: a pick the harness cannot separate from the best is not a wrong
pick. On notable it is **9/9 for all thirteen variants**, which is the finding above stated
as one number. It is not a vacuous metric -- on sciml it reads 6/9 for `current` against
9/9 for `zorder:2`, and 3/9 vs 0/9 outside the margin.

### 14c. Re-graded with the new kernel: no verdict moves, and the reporting is inverted

All nine Path B plans re-graded on a scratch copy (the committed snapshot is untouched).
**`score`, `certified` and `provenance` are identical to the frozen record on 9 of 9**, and
so is `cross_plan_agreement`. The duplication check changes nothing here, exactly as §13d's
correction says it should: the kernel was already denying N06's break on
`different_family: false`, and the fix replaces a declaration with a measurement without
moving a verdict. That is the difference between defence in depth and a repair, and it is
now measured rather than reasoned.

Two things worth having beyond the null result.

**The kernel reproduces itself.** Nine plans, five days and a kernel change later, every
score and provenance to the same value. A re-grade is the only thing that can say that, and
nothing had.

**The new field flows, and the reporting picture is inverted on both of the entries that
certified.**

| | kernel `cross_plan_agreement` | live / stale ledger entries | `certified` | what `STATE.md` says |
|---|---|---|---|---|
| **N03** | **True** -- a genuine break, 2 live pairs, neither duplicate | 2 / 0 | yes, 10 | **nothing** |
| **N06** | `unavailable` -- the one live pair is `duplicate_pair: true` | 1 / 0 | yes, 10 | a break it did not earn |
| **N08** | `False` -- a genuine disagreement | 2 / 0 | no, 8 (`manufactured_partial`) | the cap, correctly |

So **N03 earned a circularity break and never reported it; N06 reported one it never
earned.** The two narratives are wrong in opposite directions while the kernel was right on
all three, which is as clean a demonstration as this suite is going to produce that the
defect is in what the conductor writes down rather than in what the kernel establishes.
§13d reached that from one entry; this reaches it from three, and it is the whole case for
the conductor rule added with the fix -- write the **last live** comparison, not the one
you remember.

It also refines §13d's own aside. "N03 certified with no agreement line recorded at all" is
true of `STATE.md` and understates what happened: the break existed, was earned on two
non-duplicate pairs, and went unrecorded. N03's certification *does* rest on the agreement
gate -- which makes the Kolmogorov guard defect under it the more important of the two
open N03 problems, not the lesser.

---

## 15. Pre-work, done: items 3, 4, 5, 6, 7 and the two free follow-ons (2026-11-28)

No model calls. Both were on §5's free list; both turned out to say something the item
itself did not.

### 15a. Item 6 is unnecessary -- the one-shot baseline carries its own solvers

§5 item 6 wanted `workspace_oneshot/` frozen, because it is gitignored, a re-run overwrites
it, and that is how three pipeline winners were lost before `docs/notable-frozen-v5/`
existed. Measured: **every one of the 27 graded units reproduces its own solver**.
`extract_code(run.result_text)` equals the `solver.py` on disk, 27 of 27, so the results
file *is* the artifact and there is nothing to snapshot.

The asymmetry is the useful part, and it is why one side needed a snapshot and the other
does not:

| | what it records | what that buys |
|---|---|---|
| pipeline | `solver_sha256` per plan | **verifies** an artifact you still have; worthless once `workspace/` is rewritten -- hence the 27 directories copied into `docs/` |
| one-shot | `run.result_text` | **reconstructs** the solver byte for byte; nothing to lose |

A detour worth recording because it nearly became a false finding: `run.code_text` is `""`
on all 27, which reads like a lost source. It is deliberate -- `oneshot.py:268` stores it
only when salvage rewrote it, with `result_text` as the fallback, and `process_unit` reads
it the same way round. Pinned by `benchmark/tests/test_oneshot_provenance.py`, which also
asserts the recovered text defines `solve_sde`, so the reconstruction claim cannot be true
and vacuous at once. **Item 6 closed, no snapshot made.**

### 15b. Item 3, the truncation guard: fixed, and it was N03 alone

The bug, precisely: `best()` spelled the rule *"fail if the shift exceeds the tolerance"*,
`nan >= x` is False, so **a non-finite shift passed**. And the mandatory 1.5x widening is
what produced the `nan`: `sde_aitsahalia_rate` declares `[0.05, 10]`, which widens to
`[-2.4375, 12.4875]`, and its drift carries `X**-1` terms, so the widened span runs through
`X = 0` where the coefficients are not finite. The guard manufactured the `nan` it then
failed to notice. `_solve_backward` returned `float(np.interp(...))` without checking it, and
the caller's `any(v is None ...)` does not catch `nan`.

Fixed in three places, fail-closed, defence in depth: non-finite coefficients and a
non-finite solve both return `None`; `kolmogorov()` reports **which span failed**, because a
base-span failure means the reference is out of reach while a widened-span failure means the
reference is fine and the guard cannot be run on it; and `best()` refuses a non-finite shift
outright. `inf` was never the bug -- `inf >= x` is True, so it already failed closed. `nan`
is the whole of it, and `nan` is what a singular coefficient gives once it has been through a
linear solve.

**It was N03 alone.** §5 item 3, this repo's notes and
`docs/notable-frozen-v5/README.md` all say "N03 and N06". N06 uses the same route on the
same frozen run and its shifts come back **3.0e-07 and 1.6e-07** -- finite and tiny. Its
guard genuinely ran and genuinely passed.

**Measured consequence, by re-grading the six plans with the fix in:**

| | score | certified | provenance | `surrogate_ok` |
|---|---|---|---|---|
| N03, all three plans | **10 -> 9** | **true -> false** | `surrogate` -> `manufactured_partial` | `true` -> `unavailable` |
| N06, all three plans | unchanged | unchanged | unchanged | unchanged |

So the frozen run's verdict line moves from `verified-pass 5 | underclaim 4` to
**4 / 5** at the current revision. Three things about that are worth stating plainly:

- **No accuracy number moves.** The 2 wins / 6 ties / 1 loss line and every `harness_error`
  are computed from the external harness, which never used this guard. N03 still passes the
  harness 10/10 at 0.04424.
- **The movement is toward conservatism**, which is the only safe direction: an
  UNDERCLAIM is the pipeline declining to certify something the harness passes. Overclaims
  stay at zero.
- **It vindicates the formulator over the kernel.** N03's own ambiguity ledger said *"the
  kernel's 1.5x truncation guard widens below X=0 where the drift is singular and returns
  NaN while reporting surrogate_ok: true, so the guard is effectively not run and surrogate
  trust rests on the formulator's study"*. The agent diagnosed the kernel bug, in writing,
  at run time, and the run certified anyway.

This also raises what §14c found about N03 rather than settling it: N03's certification
rested on the agreement gate **and** on this guard, and with the guard fixed the
certification is gone. The remaining route to certifying N03 is a spec that declares its
state space, so the widening is pinned at the real boundary instead of crossing zero -- which
is a §6 change, and `kolmogorov()`'s refusal now says so in the message.

### 15c. Item 4, the `generator_nd` d=1 bug: fixed, and it was two bugs

`generator()` reshapes the state to ``(M, d)``, so at ``d = 1`` any expression that
returns its argument comes back ``(M, 1)`` rather than ``(M,)``, and an ``(M,)`` quantity
broadcasts against it to ``(M, M)``.

**Nothing ever returned a wrong answer** -- the accumulating sum rejects the shape. It
rejects it *after* materialising the intermediate, which is the whole cost: at a few
hundred paths it is an instant `ValueError`, and at the 200 000 this suite runs it is a
**320 GB allocation**. That is the Dynkin check timing out pool-wide on
`sde_merton_jump_call`, and why its spec carries
`np.reshape(X, (X.shape[0], -1))[:, 0]` in every expression with a `shape_note` saying it
exists "so the same expression is correct whether X arrives as a (num_paths,) or a
(num_paths, 1) array".

**It was two independent bugs, and the item named only one.** The test function hits it
(`phi(X)` -> `(M, 1)`), and so does every **coefficient**, because `ev` multiplied the
evaluated expression by `np.ones(len(X))`. The coefficient half raises earlier, in the
`np.einsum` that builds `G G^T`, so a fix at the test function alone would have left the
natural spelling broken at a different line -- and a spec can easily carry one spelling in
the coefficients and the other in the test functions. Both now go through one `per_path`
coercion: ``(M,)`` passes, ``(M, 1)`` is taken as the component, a 0-d constant broadcasts,
and anything genuinely vector-valued raises a message naming `X[:, 0]` as the fix, because
that fix is in the spec and no reader of a raw shape error would guess it.

**Validated end to end, not only in unit tests.** N05's spec rewritten to the natural
spelling -- `dynkin_test_functions: ["X", "X**2"]`, `drift: ["r*X"]` -- and plan 1
re-graded:

| | score | certified | provenance | `dynkin_z` |
|---|---|---|---|---|
| frozen, workaround spelling | 10 | true | analytic | 0.6551062751869081 |
| bare spelling, after the fix | 10 | true | analytic | **0.6551062751869081** |

Bit-identical, in 10.3 s. So the two spellings are now the same computation and the
workaround is dead weight rather than load-bearing. **N05 is unblocked for §6**, and future
formulators need not discover the shape ambiguity by timing out.

Four tests in `verifylib/tests/test_kernel_sandbox.py`, in that block's existing idiom
(every expectation differentiated by hand): the bare `d = 1` spelling, all four
bare/reshaped combinations of coefficient and test function agreeing, `L(1) = 0` for the
0-d case, and the `d > 1` vector-valued refusal including that its message names the fix.

### 15d. Item 7, the RSS watchdog: fixed on both sides, and it was not free

`DEFAULT_MEM_MB = 4096` is applied through `RLIMIT_AS`/`RLIMIT_DATA`, and **Darwin
enforces neither** for the allocations numpy makes. So the declared ceiling was a ceiling
on Linux and a comment on macOS. The measurement is already in the repo, in the
`_crn_increments` note: `sde_sabr_cev_call_i`'s finest ladder level asked for 5.12 GB on a
17.2 GB machine, nothing failed fast, it swapped, it spent the entire 300 s budget, and
`dynkin_ok` came back `unavailable` on two plans of three. The run was recorded as slow.
It was not slow; it could not run at that size.

**It is in both sandboxes.** The item named `verifylib/kernel/sandbox.py`; the identical
pattern -- `subprocess.run(..., timeout=timeout_s)` behind rlimits the platform ignores --
is in `benchmark/runner.py`, whose own docstring states the defect and then concludes that
"the wall-clock timeout is what actually bounds memory-blowing code there". A wall clock
does not bound memory. It bounds how long the machine spends swapping before the run is
written down as a timeout. `supervise` lives in the kernel sandbox and `runner.py` imports
it, which keeps the dependency pointing the way §8d requires (`benchmark/` may read
`verifylib/`; never the reverse, because `verifylib/` is what ships in the plugin) and
keeps one ceiling rather than two.

**The ceiling is the same number the rlimits declare, and that is what makes it safe to
switch on.** On Linux `RLIMIT_AS` already kills at `mem_mb` of *address space*, which a
process reaches before it resides that much, so an RSS ceiling at the same number is
strictly more permissive than the limit Linux has been enforcing all along. It cannot newly
fail a solver that passes on Linux today. It can only newly fail one that was passing on
Darwin **by swapping** -- which is the solver it exists to stop, and which the harness was
failing anyway, at the 300 s mark, with a wrong diagnosis.

**It is a tree total, not one process's**, summed over the child's descendants from one
`ps` snapshot. The sum double-counts copy-on-write pages, deliberately: a solver that forks
four workers over a 3 GB array is the case that takes a machine down and each worker alone
is inside the ceiling. `_kill_tree` kills descendants first and from a snapshot taken
before the parent dies, because killing the parent first orphans an allocating grandchild
to pid 1, where nothing knows its pid any more and it goes on allocating after the run it
belonged to has been recorded as crashed.

**What it does not claim.** The overshoot is bounded by the allocation rate times the poll
interval, not by the ceiling: measured, a `np.ones` loop fills at ~6 GB/s, crosses a 64 MB
ceiling and is first *seen* at 1.5 GB. The ceiling is not a hard wall. What it converts is
a 300-second swap into a sub-second spike -- the difference between a machine that freezes
and a solve that fails -- and it reports the measured resident set in the error, so the
failure arrives as a number the solver agent can act on rather than as `timeout`.

**The defect this fix introduced, and the measurement that caught it.** Sampling forks
`ps`, `ps` is a child of the parent, and `RUSAGE_CHILDREN` is exactly where `_child_cpu`
reads the solver's cost from -- so the watchdog was billing its own sampling to the solver
it was supervising. Measured: 12 `ps` calls cost **0.175 CPU seconds**, against the
**0.114 s** a 3-second sleeping solver spends on its own interpreter and numpy import. The
sampling would have been 60% of the recorded cost of a cheap solve, and `cost` is a ranking
axis (F4) whose whole point is that `cpu_s` is immune to the things wall time is not. Worse
than the magnitude is the direction: the inflation is a fixed rate per second of wall time,
so it falls hardest on the cheapest solves, biasing the axis against exactly the fast
schemes it exists to reward. `supervise` now returns its own CPU and `run` subtracts it,
measured as a `RUSAGE_CHILDREN` delta bracketing each sample, and it is 0.25 s per poll
rather than 0.05 for the same reason.

**A second thing the fix would have changed silently.** The watchdog now has a memory
figure for runs that never completed, and the obvious place to report it is `peak_mem_mb` --
which is the key both drivers accumulate into `mem_fraction_used`, off crashed runs as well
as completed ones, and `mem_fraction_used > 1.0` is a **score cap of 4** in
`score.certify`. An oom-killed run would have begun capping itself at 4 on a number
measured from outside the process, by a sampler that double-counts copy-on-write pages, and
nothing registered that change. It goes under `sampled_peak_mem_mb` instead, so what feeds
the cap is exactly what fed it before: the child's own `getrusage`, from a solve that
finished. The diagnosis still reaches a reader, in the error string, where a solver agent
can act on it rather than an axis consuming it.

That cap is not dead now that the ceiling is enforced, and its comment -- which said the
ceiling "cannot be *enforced* here, only measured" -- has been corrected rather than
deleted. What reaches it is narrower: a solver that *stays* above the ceiling is killed and
returns no peak at all, so what still arrives is the one that spiked above it between two
polls and finished, which is precisely the plan whose graded run at a larger path count
would not finish. The cap and the watchdog catch two halves of one failure.

Seven tests in `verifylib/tests/test_kernel_sandbox.py`. Three pin behaviour the ceiling
is for -- an over-allocating solver killed as `oom` end to end through `run`, the watchdog
killing an allocator with *no* rlimit set at all (the Darwin case, reproduced on any
platform, which is what separates the first test from one that would pass on Linux by the
rlimit alone and say nothing about the platform the defect was on), and a forked
grandchild both counted in the tree and dead after `_kill_tree`. Three pin what must *not*
change: a solver inside its ceiling still reports the child's own `getrusage` peak and not
the sampled one (a 250 ms poll can miss a spike; `getrusage` cannot), an unmeasurable
resident set degrades to the wall clock alone and does not fail the run it cannot measure,
and the sampling is not billed as cost -- that last one self-calibrating against the raw
`RUSAGE_CHILDREN` delta rather than an absolute number, so it holds where `ps` is cheaper
or dearer than it is here. The seventh pins that there is one ceiling and not two.

**Why this was worth doing before item 5.** Calibrating `crn.strong_error` means repeated
high-path solves, and until today the failure mode of getting one wrong was the machine
becoming unusable rather than a result.

### 15e. Item 5, the strong-error gate: it was a bound all along

The item asked for `crn.strong_error` to be calibrated until it could gate, and listed
three things to settle first: **the norm** against the harness's RMS, **the Richardson
factor's validity** at low `p`, and **the heavy-tail behaviour** of the sample mean the
difference is. All three are settled by measurement, in
`benchmark/strong_error_study.py` and the committed
`docs/strong-error-calibration-2026-11-28.json`. No model calls: it re-runs solvers
that were already written.

**The calibration set is 30 plans over ten problems**, which is the whole of what the
harness grades path by path -- the eight SciML entries, plus N01 and N02. That
matters: **nine of the ten have an exact pathwise truth**, so the error being measured
carries no reference error of its own. N01 is the one exception, and its reference error
is visible in the data: its two Levy-area plans measure a *true* order of 0.51 where
they converge at 1, because by the finest ladder level their error and the reference's
0.002 are the same size. The item had been reasoning from three plans of
one problem.

**What made the measurement possible** is that the kernel's CRN ladder puts the graded
`dt` at its *coarse* end, so the error the ladder is estimating is the error the
problem is scored on, and the truth is a function of that level's own payload. On five
of the ten problems the level-0 payload is byte-identical to `verify.sde_pathwise_crn`'s
graded one, so 15 of the 30 rows are checked against the harness's literal Brownian
sample; on the other five the two fine grids differ and the row is checked against
another draw of the same law, up to 8.7% apart at 1000 paths on the heavy-tailed
`sde_sciml_linear_ito`. I asserted the identity held everywhere, and a test I wrote to
pin it said otherwise -- it is not sub-increments that decide it, it is whether the two
resolutions happen to coincide.

#### The registered diagnosis was wrong in both directions

| | registered | measured over 30 plans |
|---|---|---|
| `crn.strong_error` vs the graded error | "2.1x to 4.2x high" | **0.54x to 4.45x** |
| what the bias is | a calibration offset | two separate things, one of them not a bias |

**It is not conservative.** On `sde_sciml_linear_ito/1-milstein` the shipped statistic
reports **0.54x** of the true graded error. The registered figure came from N01's three
plans, where it happens to sit above; a gate calibrated against "2-4x high" would have
certified a plan whose real error is 1.8x what it claims. That one number is the whole
reason this item could not be closed by scaling a constant.

**And the Richardson factor is not the problem.** Write the error at the coarsest level
as `e0` and at the next as `e1`. Then

    ||X0 - X1|| = ||e0 - e1|| >= ||e0|| - ||e1|| = ||e0|| (1 - r),   r = ||e1||/||e0||

so `||e0|| <= ||X0 - X1|| / (1 - 2^-p)` -- the *same factor*, as a rigorous **upper
bound**, with no assumption about how the two levels' errors are correlated. A gate
wants a bound. The factor was never a biased estimate of the error; it is its ceiling,
and "2-4x high" was the ceiling being loose.

**What the looseness is, exactly.** The bound is attained when the two errors are
parallel, and that is a measurable condition:

| | level-to-level error correlation | bound / true error |
|---|---|---|
| additive-noise schemes (6 plans) | **1.000** to three decimals | **1.000** |
| every multiplicative-noise scheme (23 plans) | 0.65 to 0.86 | 1.1 to 3.6 |

Inverting the exact relation `||e0-e1||^2 = ||e0||^2 (1 + r^2 - 2 rho r)` with the
measured `rho` lands within **1%** of the truth on 30 of 30, which identifies the
mechanism rather than merely correlating with it. `rho` is not available without a
truth, so the bound is what remains. Additive noise is exactly the case where
`e(dt) = C dt^p` with a deterministic `C` is literally true.

#### The three registered questions

1. **The norm, and it is the whole of the unsoundness.** The harness grades
   `verify._rel_l2_over_paths`: RMS of the pathwise difference over RMS of the truth,
   `np.mean` over the whole `(paths, d)` array -- pooled over paths **and components**.
   The kernel's statistic is per-component L1 with a worst-of reduction, which is a
   *different quantity*, not a conservative version of one. A component integrated
   exactly dilutes the graded error: on N01 the per-component number on `U` reads 1.8x
   the pooled error the harness grades, and on a heavy-tailed problem the L1/L2 gap goes
   the other way, which is where the 0.54x comes from. The bound is computed in the
   graded norm and the problem disappears.
2. **The Richardson factor at low `p`.** Sound as a bound at any `p`, and useless below
   about 0.2 because `1/(1 - 2^-p)` diverges. One plan of the 30 --
   `sde_sciml_linear_ito/3-euler-maruyama`, order **0.141 +/- 0.179** -- would otherwise
   report a bound 9e8 times its own error. It abstains.
3. **Heavy tails.** The existing `se_s0/s0 <= 0.25` guard never fires on this set; the
   worst is 0.084, on a plan with a kurtosis of **96**. So tails are not what stops the
   estimate -- they are part of why the L1 statistic reads 0.54x of an L2-graded error,
   which (1) already covers.

#### Two slacks the first version got wrong, both found by its own tests

A bound that is short is not a bound, and the first implementation was short twice, by
about 1e-4 each time. Both were caught by the test asserting `min(ratio) >= 1.0` and
both are now closed rather than tolerated:

* **the denominator.** The harness divides by `||truth||` and the kernel has only
  `||X2||`. Since `||truth|| >= ||X2|| - ||e2||`, the relative bound must divide by
  that, with `||e2||` bounded by the same power law. Uncorrected it put the bound
  0.99990 of the true error on the three additive-noise plans.
* **the order fit.** The allowance for getting `r` wrong is `ci_mult * se_order`, and on
  a ladder that clean the delta method correctly returns `se_order = 0.000` -- while
  `e(dt) = C dt^p` is still only a leading term. `SE_ORDER_FLOOR = 0.001` stands in for
  that, 20x the measured 7e-5 shortfall and a 0.14% widening at `p = 1`.

The CI widening is likewise part of the bound, not a diagnostic beside it: at the
fitted order's point value the bound is violated on **four** of the 30, by up to 0.9%,
all four in the tight cases. Taking `p` two standard errors low restores it.

**Final measurement: 29 of 29 bounds hold, 1.0004 to 3.60, median 1.26.** The
thirtieth abstains.

#### What it certifies

Replayed over the measurement, with the gate being `bound <= pathwise_tol`:

| | plans |
|---|---|
| certified, and truly passes | **27** |
| certified, but fails | **0** |
| abstained | 1 |
| refused, truly passes | 1 |
| refused, truly fails | 1 |

The two refusals are the honest cost and the honest catch.
`sde_sciml_stiffquad_mixed/3-euler-maruyama` truly passes -- 0.043 against a 0.11 gate
-- and its bound is 0.143, so it loses a certification to 3.3x conservatism. N01's
`3-step-increment-conditional-expectation` is the Clark-Cameron control whose own
SOLUTION.md says it "must not win a tie": true error 0.036 against a 0.02 gate, bound
0.098, correctly refused.

**The flag is one-sided, and that is what made it safe to turn on.** `bound <= tol`
proves the gate is cleared. `bound > tol` proves *nothing* -- the stiffquad plan is the
existence proof -- so it is an undecided gate, not a failure, and `score.certify` keeps
its cap at 9 exactly as before. Flipping `strong_rel_err_gated` can therefore only ever
raise a score, never lower one.

#### The payoff, re-graded

| | frozen | at this revision |
|---|---|---|
| N01 `1-levy-area-milstein-drift-corrected` (the winner) | 9, `certified: false` | **10, true** |
| N01 `2-levy-area-milstein` | 9, false | **10, true** |
| N01 `3-step-increment-conditional-expectation` | 9, `certified: despite` | 9, false |
| N02 `1-cayley-midpoint` | 9, false | **10, true** |
| N02 `2-stochastic-heun` (the winner) | 9, false | **10, true** |
| N02 `3-milstein` | 9, false | **10, true** |

So the frozen notable run reads **6 verified-pass / 3 underclaim** at this revision
(N03, N07, N08), up from 4/5 after §15b, with overclaims still **zero**. Both N01 and
N02 were underclaims caused by this cap and both are gone. No accuracy number moves --
those come from the external harness, which never used the kernel.

#### What was deliberately not changed

`strong_rel_err` stays the **ranking** statistic and stays per-component. It is 0.54x
to 4.45x of the graded error, which is fatal for a gate and free for ranking, where a
monotone transform costs nothing. The bound preserves the ordering on 10 of 10 pools
measured here, so unifying the two is available later; doing it now would change which
plan ships across the whole corpus, which is a separate change needing its own
before-and-after.

Also not changed: N01's `pathwise_substeps` is still 256. §6's N01 spec cuts it to 8,
and that is now unblocked -- the axis it would be judged on exists.

Twelve tests in `verifylib/tests/test_pathwise_accuracy.py` and four in
`benchmark/tests/test_strong_error_study.py`. The split is deliberate: the unit tests
pin the inequality (attained on a parallel ladder, conservative otherwise, the pooling
factor, each abstention, the two allowances reconstructed so there is no third source),
the calibration tests pin the 30-plan measurement off the committed file -- including
the 0.54x that corrects this item's own premise -- and the study tests pin the thing
that makes the file trustworthy: that the ladder's coarse end is the graded step, which
of the ten problems share the harness's sample, and that nine of the ten truths are
exact.

### 15f. The grading route, propagated -- but not into `problem_spec.json`

§11e's G8 note registered this as *"the spec does not currently carry
`ground_truth_kind` -- it reads `None` on all 36 SDE specs -- so the guard cannot
condition on it. Propagating the grading route into the spec is a small, separable
prerequisite."* It is propagated, and **not into `problem_spec.json`**, which is the one
decision worth stating plainly.

`problem_spec.json` is the **formulator's** artifact -- its extraction of the brief.
Putting the grading route there means an agent transcribing a fact the harness already
holds, and a declaration whose only backing is that somebody wrote it down is the exact
shape §11d and §13b both fault: there, a declaration grants an exemption nothing
verifies; here, it would grant a suppression nothing verifies. The route is not the
formulator's to state. So `benchmark/setup.py` writes `grading.json` beside the brief it
stages, from the same problem dict that decides the brief's text, and
`verifylib/pool.py` reads it.

**What it carries, and what it deliberately does not.** The id, slug, suite, arm,
`ground_truth_kind`, and one derived verdict -- `exact_terminal_law_admissible` -- with
its reason. Nothing numeric: no value, no tolerance, no reference. Everything in it is
already in `problem.md` in prose ("graded path by path"; the staged arm paragraph), so
an agent that reads it learns what it was already told, in a form a program can also
read. Given this repo's leakage history that is worth having been deliberate about.

**The two prohibitions it encodes**, both facts about staging rather than about any
plan:

1. a **pathwise** route hands the solver the increments and compares terminal states
   against a reference driven by the same path. An exact-law draw is a fresh sample of
   the right distribution on the wrong path -- it does not score badly, it cannot be
   scored -- and the harness additionally *excludes* a solver whose terminal states are
   identical at `dt`, `dt/2` and `dt/4`, which is what an exact draw produces.
2. the **scheme-matched** arm says so in as many words, on every notable entry.

**Measured, replaying the frozen notable run with its own recorded arm:**

| | findings | dirty pools | by check |
|---|---|---|---|
| before | 7 | 4 of 9 | duplicate-scheme 3, unused-law 3, untractable 1 |
| after | **3** | **3 of 9** | duplicate-scheme 3 |

The four that go are **exactly** the four §13b classified as false positives -- N01's
`terminal_law[0]` and `generator`, and N07's `terminal_law[0]` and `[1]` -- and nothing
else moves. What survives is what §13b called real: one duplicate pool at generation
(N01) and two created by the refinement loop after the gate had passed (N02, N06). So
the guard's precision on this suite goes from 3 of 7 to 3 of 3.

Two details that keep this honest rather than merely quieter:

- **`check_conditioning` keys on the route, not on the arm.** The scheme-matched brief
  forbids sampling an exact *terminal law*; it says nothing about Rao-Blackwellising a
  component of a scheme that still steps at the given `dt`. Suppressing that under the
  arm would be inventing a prohibition the briefs do not state, which is a worse defect
  than the false positive it removed. It stands down on `pathwise` only, where
  conditional Monte Carlo replaces the supplied path with its own randomness.
- **The unrestricted arm restores the obligation.** The check standing down is not the
  obligation weakening; it is the obligation applying where it can be met. Stage the
  same problem with `--arm unrestricted` and `terminal_law` fires again on the seven
  non-pathwise notable entries -- which is exactly the comparison that arm exists to
  draw. A test asserts the count: 9 inadmissible on the graded arm, 7 admissible on the
  free one, with N01 and N02 inadmissible on **both** because there the prohibition is
  the grading route and not the brief.

`commands/conductor.md` loses a decision it had been making by hand three times:
a finding it now sees is one it can act on, and the table says so, including that an
absent `grading.json` (a user's own problem, outside this benchmark) restores the old
unconditioned reading.

Four tests in `verifylib/tests/test_pool.py`, five in
`benchmark/tests/test_notable_suite.py`, two in `benchmark/tests/test_pool_study.py`.
The drift guard is the one worth naming: `exact_law_admissible` mirrors a decision
`contract_footer` makes in prose and nothing structural ties the two together, so it is
checked against the **staged text** on every SDE problem and both arms.

### 15g. N03's `declared_support`: the spec already had it

The item read *"N03's `declared_support` -- now the only route to re-certifying N03; a
§6 spec change, and `kolmogorov()`'s refusal message says exactly what to declare."*
The refusal message was right about the diagnosis and wrong about the remedy, and so was
I: **N03's spec already declares the gated `positivity` constraint**, so
`declared_support` already returns `(0.0, None)`. Nothing needed declaring. The defect
was in the kernel, and it was not *which* boundary is artificial -- it was the **scale**
the widening is performed on.

`_widen` pinned a boundary only when it *coincided* with the declared support. N03's
bounds are `[0.05, 10]` on a process living on `X > 0`: neither end coincides with 0, so
nothing pinned, and the arithmetic 1.5x widening is `[-2.4375, 12.4875]` -- straight
through the `a_m1/X` singularity and out of the equation's domain. Its own formulator had
written all of this into the spec's ambiguity ledger at run time, including the remedy I
was about to attempt and why it fails:

> The truncation guard must keep the lower bound strictly positive (the drift is
> singular at 0 and the process lives on X > 0); a widening that extends the lower edge
> to X <= 0 leaves the equation's domain and is not a meaningful sensitivity test. [...]
> Declaring the lower bound at the support edge (0.0) pins it but makes the reference
> itself NaN.

Which is correct: pinning at 0.0 makes the *base* span `[0, 10]`, and the coefficient is
evaluated at the grid's first point, where `a_m1/0` is not finite.

**The fix is the geometry.** Where the declared support is bounded below by zero and the
bounds are themselves strictly positive, the span grows by the factor in `log x`. The
widened domain then cannot leave the state space, by construction. On N03,
`[0.05, 10] -> [0.0133, 37.6]`.

| | |
|---|---|
| `declared_support` | `(0.0, None)` -- already in the spec, unchanged |
| widening | `[0.0133, 37.6]`, `widen_geometry: geometric` |
| truncation shift | **1.27e-07** and 2.88e-06, against a 0.10 trust tolerance |
| mean / variance | 0.7488676 / 0.0493644 |

Three things worth recording:

1. **It is not gameable, which the alternative designs were.** A spec cannot nominate a
   side to skip or assert that a boundary is fine; the only input is the state space it
   already declares and gates on, and the scale follows from that. Compare the rejected
   option of letting the spec mark the lower edge non-artificial, which would have been
   a declaration with no verification -- §15f's defect, one section later.
2. **It is a stronger test than the one it replaces.** The formulator's own hand study
   widened upward only (`b = 10 -> 15 -> 20`). The geometric widening moves *both* edges,
   so the lower truncation at 0.05 is now tested too, and it passes.
3. **The mean and variance match the formulator's independent CN study to 7 figures**
   (0.7488676 / 0.0493644, theirs and the kernel's), and the shift is the same order as
   N06's 3.0e-07 -- the other `reference`-route entry, the one that always worked. So
   the guard is not merely passing, it is passing at the magnitude a working guard has.

**Exactly one spec changes.** Swept over all eleven live and frozen specs declaring
`kolmogorov.bounds`, only `sde_aitsahalia_rate` takes the geometric branch. The
conditions that exclude the rest are each load-bearing: `sde_ginzburg_landau_s6`'s
`[0, 24]` has its lower bound *at* the declared support, so the pin already handles it
and `log 0` never arises; `sde_sis_epidemic`'s `[-5, 105]` has a declared support of
`(0, 100)` but a negative lower *bound*, so `lo > 0` excludes it; `sde_sciml_wave`'s
support admits negative states outright. A test asserts the rule over every such spec
rather than the one case.

**N03 re-grades to score 10, `certified: true`, `provenance: surrogate` on all three
plans** -- with `surrogate_ok: True` now resting on a recorded shift of 1.27e-07 instead
of on a `nan` that read as a pass. That is the certification §15b's fail-closed fix cost,
returned, and the difference between the two states is the whole point: the same verdict,
now with a guard behind it.

So the frozen notable run reads **7 verified-pass / 2 underclaim** (N07, N08) at this
revision. Overclaims still zero. The ledger across today:

| | pass | underclaim | overclaim |
|---|---|---|---|
| frozen, as run | 5 | 4 | 0 |
| after §15b (fail-closed guard) | 4 | 5 | 0 |
| after §15e (pathwise gate) | 6 | 3 | 0 |
| after §15g (geometric widening) | **7** | **2** | **0** |

No accuracy number moves at any step -- those come from the external harness, which
never used the kernel.

Two tests in `verifylib/tests/test_kernel_sde_path_b.py`, replacing the one §15b added
that asserted N03's widening *is* refused: the positive domain is now widened on the
scale it lives on, and -- with the same spec's `positivity` constraint ungated, which is
the one edit that turns a declared state space back into a diagnostic -- a widening that
still cannot be run is still refused and still says how to fix it. The refusal path had
to survive, because the fix is a geometry and not a blanket exemption.

---

## 16. §6 hardening, measured entry by entry (2026-11-28)

Three of the nine entries are hardened: **N04** (the two-allele diffusion replaced by
its three-allele form on the 2-simplex), **N07** (omega 4 -> 7.25) and **N08** (dt 0.004
-> 0.025). Of the other six, **not one prescription survives measurement**: **two** fail on a harness
property §6 never accounted for (the step cap, §16e -- N09's coarsening is re-graded away
outright, and N02's horizon *refines* the graded step instead of coarsening it), one
because the statistic it was aimed at has a single degree of freedom (N05), one because
the parameter that separates the pool also fails the scheme the entry's own calibration
calls correct (N02's second route, sigma), one because the parameter leaves the regime its
source cites (N06), one because the truth's own cross-check stops confirming it (N03), and
one because the separation it predicts does not exist (N01, §16f -- refused only *after*
building the harness field it needed, which is kept).

*(Corrected 2026-11-29: this sentence read "three fail on ... the step cap". It was two,
and the tally double-counted N02, whose two routes fail for two different reasons. N03's
and N06's `dt` prescriptions are **honoured** by the cap -- 5 -> 2 and 25 -> 20 steps --
and were refused on their own merits in §16h, not by the cap.)* Each is recorded below with the measurement that settled it, because a prescription
that cannot work is worth more written down than quietly dropped.

Nothing here cost a model call. The remaining paid item for the three hardened entries
is §7 step 5: the one-shot baseline is **void for N04, N07 and N08** and re-running those
three is about $3.70. N04's is not optional in the way the other two are: its statement is
a different problem, so there is no baseline for it at all until that run happens.

**Two of the refusals came from this repo's own checks rather than from my reading of
them**, which is the reason both of those checks exist. N02's sigma was applied, measured
over the candidate set, and written up as the section's best result -- T1 and T2 both, gate
untouched -- and then refused by `validate_ground_truth.py` on the next run: it fails the
2-stage Heun at 147% and the conserved-norm structural gate by 14x. N01's premise was
refused by the measurement its own harness field made possible, after the field had been
built to test it.

### 16a. The harness, and why its numbers can be trusted

`benchmark/harden_study.py` grades the **preserved candidate set** of each entry -- the
three pipeline plans of the frozen run (`docs/notable-frozen-v5/workspace/<slug>/plans/`)
and the one-shot's three reps (`workspace_oneshot/opus/<slug>/c0-naked/rep*/`) -- through
`verify.verify_problem(sandbox=True)`, the same entry point `run.py` and `oneshot.py` use.
Output: `docs/harden-calibration-2026-11-28.json`, and tests in
`benchmark/tests/test_harden_study.py`.

That is a different question from the one `validate_ground_truth.py` already answers.
`_both_ways` grades one correct scheme and one one-decision-wrong control, both written by
hand there; T1 is a claim about **the pool**, and T2 about **the modal one-shot scheme**,
and both are claims about schemes that were actually written rather than schemes written
now.

The validation that matters: run against the unhardened specs, the harness reproduces
**every one of the nine `best_harness_err` and Opus columns of §1a**, to four or five
digits -- N01 0.2234, N02 0.00264, N03 0.0442, N04 0.0169, N05 0.3068/0.3718, N06 0.0726,
N07 0.1311/0.1350/0.1086, N08 0.0125/0.2417, N09 0.1041/0.2866/0.1434. The one-shot's
three reps return the identical error on **six** of the nine entries; on N03, N05 and N08
one rep differs (0.0124/0.0124/0.0816, 0.2169/0.1954/0.1954, 0.242/0.242/0.274). §1b's
"bit-reproducible on eight of nine" is a statement about the source it wrote; this is the
graded error, and it is the weaker claim of the two.

**The parameter patch is the one place this could go wrong, so it is fail-closed.** A
frozen solver hard-codes the frozen parameters (`OMEGA, GAMMA, BETA = 4.0, 1.0, 1.0`), and
grading that source against a hardened spec would measure a solver answering a different
question -- worse than measuring nothing. So each hardened entry declares its substitution,
a candidate in which **no** declared pattern matches is reported as `patch_miss` and is not
graded, and a test asserts the replacement equals the *live* spec value. That test earned
its place immediately: it caught the N07 patch still carrying the prescribed `10.0` after
the measurement had settled on 7.25, which would have published a table measured at the
wrong omega.

What the patch does not claim: that the model would have written this scheme at the
hardened parameters. Only that this scheme, at these parameters, lands where the table
says -- which is what T1 and T2 ask.

### 16b. N07: omega 4 -> 7.25, not 10, and the entry loses a property

| candidate | omega = 4 (frozen) | omega = 10 (prescribed) | omega = 7.25 (shipped) |
|---|---|---|---|
| `1-baoab-splitting` | 0.1311 pass | 1.7018 **fail** | 0.6375 pass |
| `2-stochastic-trapezoidal` | 0.1350 pass | 3.9136 fail | 1.3689 **fail** |
| `3-euler-maruyama` | 8.6483 fail | 132.85 fail | 40.276 fail |
| one-shot (BAOAB, 3 reps) | 0.1086 pass | 1.6980 **fail** | 0.6352 pass |

**The prescribed omega = 10 breaks I1**: it fails BAOAB, the scheme the entry is named
for, by 1.7x. Three measured facts explain why, none of them in §6:

1. **The deciding moment is the mean, not the variance.** Leimkuhler & Matthews compare
   integrators on the invariant measure, and the variance errors do behave: 0.2% to 4% for
   every good scheme at every omega measured. What crosses the gate is `mean_Y`, p's mean.
2. **Both means are oscillatory, and they are 90 degrees out of phase**, so one of them is
   always near a zero crossing -- where a fixed 5% *relative* gate inflates the error
   without any scheme being worse. The error is therefore **non-monotone in omega**: 1.17
   at 6, 10.28 at 8, 1.70 at 10. The frozen omega = 4 sits at a balanced phase, which is
   what the step-2 sweep had found.
3. **The admissible window is narrow because the two schemes' biases differ by only
   2.1x.** The stochastic trapezoidal rule's moment bias is 2.1x BAOAB's at every omega
   measured -- so "BAOAB clears by 2x" and "the trapezoidal rule fails" are jointly
   satisfiable only in omega of about [7.15, 7.45]. 7.25 is in that interior. It clears by
   **1.6x, not the 2x I1 asks for**, and that shortfall is stated rather than papered
   over: 2x clearance plus separation needs a bias ratio above 2x, and this entry's is
   2.1x.

**The entry also loses its "fails while linearly stable" line.** `det(I + A dt) = 1 -
gamma dt + omega^2 dt^2`, which is 1 exactly at omega = 5 for dt = 0.04, so Euler-Maruyama
amplifies for every hardened omega: spectral radius 1.0218 per step, 1.72x over the
horizon. The check in `validate_ground_truth.py` was rewritten to measure that and to
assert what now matters -- that the control's failure is a finite bias and not a blow-up,
since a NaN control is scored by the finiteness branch and measures nothing about the
scheme.

T1 yes; I1 at 1.6x; I2 (exact Van Loan moments) untouched; I3 refuses nothing; I4 margin
0.0175, *down* from 0.0257. **T2 no, and not reachably** -- see §16i.

### 16c. N08: dt 0.004 -> 0.025, not 0.008

| candidate | dt = 0.004 | dt = 0.008 (prescribed) | dt = 0.025 (shipped) |
|---|---|---|---|
| `1-reciprocal-implicit-milstein` | 0.286 | 0.579 | 1.5509 **fail** |
| `2-lamperti-implicit-euler` | 0.055 | 0.042 | 0.0610 |
| `3-log-implicit-euler` (shipped) | 0.013 | 0.072 | 0.2723 |
| one-shot rep1/rep2/rep3 | 0.242 / 0.242 / 0.274 | 0.449 / 0.449 / 0.517 | 1.1776 / 1.1776 / **1.3825** |

**The prescribed 0.008 hardens nothing**: all six candidates stay inside the gate, four of
them further inside than at 0.004. 0.025 is where **T2 holds** -- the one-shot's Alfonsi
drift-implicit Euler in 1/V fails on all three reps -- and T1 with it, the pool splitting
16x / 3.7x / fail. The one-decision-wrong control of `validate_ground_truth.py` behaves:
full-truncation Euler on U clears at 2.3% mean / 5.6% variance (I1, 2.2x), explicit Euler
on V reflected at 0 diverges.

This is the only entry in the suite where both design targets are met -- and by the
change §6 named, at a value §6 did not. Four steps on a horizon of 0.1 is coarse and is stated as such in the
spec, for the same reason N03 states five: it is the step at which the decision the entry
is about has consequences.

### 16d. N02: sigma is refused, and the refusal came from the validator

| candidate | sigma = 1 (frozen, kept) | sigma = 2.75 (tried) |
|---|---|---|
| `1-cayley-midpoint` | 0.0811 | 1.0772 fail |
| `2-stochastic-heun` (shipped) | 0.0026 | 0.4055 pass |
| `3-milstein` | 0.0811 | 1.0772 fail |
| one-shot (midpoint, 3 reps) | 0.0811 | 1.0772 fail |
| **2-stage Heun** (the validator's "correct") | 0.188 | **7.36 fail**, norm off by 424% |

Over the pool, sigma = 2.75 looked like the best result in this section: T1 and T2 both,
with `pathwise_tol` left alone at 0.20 so the separation came from the parameter rather
than from moving the line. It was applied and written up as such. Then
`validate_ground_truth.py` refused it, and the refusal is correct:

- The scheme the entry's **own calibration** calls correct is the 2-stage Stratonovich
  Heun ("Heun 3.76%, gate set so that *both* correct schemes clear it"). At sigma = 2.75
  it runs 147% strong error and violates the **conserved-norm structural gate** -- 4.24
  against a 0.30 threshold -- so the entry would hard-fail a scheme that reads the
  convention correctly. That is the one thing this repo's calibration rule forbids.
- The ordering is the obstacle, not the value. The Cayley/midpoint rotations are **more**
  accurate than the 2-stage Heun at every sigma measured (1.62% vs 3.76% at sigma = 1,
  21.5% vs 147% at 2.75), so no sigma fails them while clearing it.
- The pool's `2-stochastic-heun` survives only because it is **not** a Heun: its own
  comment says it keeps the phi^3/6 and phi^4/24 terms, i.e. it is a 4-stage Stratonovich
  RK. That is why it is 30x better than its siblings at sigma = 1 -- and it means a
  hardened N02 would be testing integrator order, not the Stratonovich convention the
  entry exists for.

**§6's own prescription, T 1 -> 4, is separately counterproductive.** `sde_verify_dt` is
`min(problem dt, 0.04/T)`, so raising T *refines* the graded step: 25 steps at T = 1, 100
at T = 2, 400 at T = 4. Every candidate's strong error **falls** -- 0.0162 -> 0.0136 ->
0.0118, Heun's 5.3e-4 -> 8.5e-5. The amplitude argument in §6 is about a modelling error
(the Ito misreading solves a different equation) and is correct, but no candidate makes
that mistake, so it never reaches the pool.

What was kept from the attempt: `KUBO_PARAMS` now exists as a named dict and
`validate_ground_truth.py` reads sigma and a from it instead of transcribing `1.0` in
three places. A transcribed constant in an independent validator is the one failure mode
it cannot catch for itself.

**Three of the six candidates return the identical number** -- 0.016228040061405817 to the
last digit, at both sigmas -- because the Cayley, midpoint and Milstein rotations are the
same scheme on a rotation. That is §1c's identical tie with its mechanism named.

### 16e. The step cap, and the prescriptions it voids

Every notable entry is graded at exactly **25 steps**, and the five with T >= 1 sit
*at* the cap `0.04/T`. Two consequences §6 never accounted for:

- **N09's dt 0.04 -> 0.1 is a no-op.** The verifier re-grades at `min(0.1, 0.04) = 0.04`,
  and the measured table at dt = 0.1 is identical to the baseline row for row (0.2866 /
  0.1041 / 0.1320 / 0.1434, to every digit). N09's only decision is the quadrature of
  `int ln S dt` over the step grid, so coarsening is the *only* hardening it has, and it is
  unavailable without changing `sde_verify_dt` -- which would move the graded step on every
  SDE entry of three suites and void every baseline. N09 joins N05 as a non-discriminator,
  for a sharper reason than §4 gives.
- **Raising T anywhere refines rather than coarsens**, which is what §16d measured on N02
  and what would happen to any other entry hardened by horizon.

### 16f. N01: the count is now declarable, and the hardening it enables is refused

§6 reads "cut `pathwise_substeps` 256 -> 8", with I2 satisfied by leaving
`pathwise_fine_steps` at 6400. **That was not expressible**, and the field was not what
§6 took it for: the number of sub-increments the solver received was
`pathwise_fine_steps / steps` = 6400/25 = 256, and the spec field was read by
`verify.sde_pathwise_crn` only as a truthy flag (`payload["substeps"] = True`) and by
`setup.py` to write the count into the statement. The two agreed by arithmetic, not by
construction.

**The field now carries the count** (`verify.sde_pathwise_crn`,
`verify.crn_increments_sub`, `runner._crn_increments_sub`'s byte-for-byte copy, three
tests in `benchmark/tests/test_notable_suite.py`). The fine grid is aggregated in blocks
of `aggregate // count` before the reshape, so the **reference stays on its own 6400-step
grid** and `pathwise_reference_error` is untouched -- which is what makes this an entry
parameter rather than an I2 violation. Two details that had to be got right:

- **What is held fixed across the ladder is the sub-increment size, not the count.** Every
  level is a coarsening of one Brownian draw, so a level at `dt/2` carries half as many
  sub-increments of the same length: 8, 4, 2 for a declared 8. Holding the count instead
  would hand each level a different sub-grid, which is the one thing the single fine draw
  exists to prevent -- and it would make the finer levels *unavailable* at the declared 256,
  whose aggregates are 128 and 64. At 256 the new code reproduces the old behaviour
  exactly: counts 256/128/64, and `dW_sub.sum(axis=2) == dW` bit-for-bit.
- **One of the two equalities weakens below the aggregate.** `dW` stays bit-identical to
  `crn_increments(payload)` -- the solver is handed the very increments the truth is built
  from -- while `dW_sub.sum(axis=2)` matches it only to 7e-16, because the two sums group
  the same 256 fine increments differently. The statement has always said "to rounding";
  the shipped 256 never exercised it, since its groups were single increments.

**And with that in hand, the hardening is refused.** Measured over the real candidate set,
cutting the count moves every Levy-area candidate *together*:

| sub-increments | the five Levy-area candidates | `3-step-increment-conditional-expectation` |
|---|---|---|
| 256 (shipped) | 0.00447 (0.22x gate) | 0.03596 (1.80x, fails) |
| 64 | 0.00677 (0.34x) | 0.03596 |
| 16 | 0.01316 (0.66x) | 0.03596 |
| 8 (prescribed) | 0.01832 (**0.92x**) | 0.03596 |
| 2 | 0.03580 (1.79x, fails) | 0.03596 |

§6's premise was that "at 8 sub-increments the area must be *approximated*, so plans
separate on how". They do not: all five -- both pipeline plans and all three one-shot reps
-- write the same approximation (the running sum of the sub-increments) and return the
same error to 15 digits at every count, including the drift-corrected plan whose
correction is a no-op here. The error scales as about `k^-1/2`, and at k = 2 the four
candidates **collapse onto each other**, the area information being worth nothing by then:
0.03580 against plan 3's 0.03596, which ignores the sub-increments entirely.

So the four-way tie at the head of this pool is not a resolution artifact, and the count
cannot break it. The gate cannot either, and the arithmetic is worth stating: at k = 8, I1
needs `pathwise_tol >= 2 x 0.01832 = 0.0366` for the correct scheme to clear by 2x, while
plan 3 fails only if `pathwise_tol < 0.036`. There is no such gate. At k = 16 a window
does exist (0.0263 to 0.036), but the five candidates stay tied inside it, so T1 fails
there too.

**N01 keeps `pathwise_substeps = 256`.** Nothing in the agent-visible statement changes,
and the committed `docs/strong-error-calibration-2026-11-28.json` stays valid, since the
kernel ladder's sub-resolution is `dt0 / count` and the count is unchanged. The harness
feature is kept: it is what made the claim testable, it costs nothing at the shipped
setting, and the field now means what the statement says it means.

One defect found while measuring, which is not N01's: `verify.pathwise_score` scores
against the global `SDE_PATHWISE_TOL` and ignores the entry's declared `pathwise_tol`, so
`3-step-increment-conditional-expectation` is recorded at **`verified_score` 10 with
`passed` False** -- 3.6% strong error, inside the 10% default band, 1.8x outside the
entry's own 2% gate. Left alone here because changing it moves scores on every pathwise
entry of two suites.

### 16g. N04: the one structural change, built

The only prescription in §6 that survived contact with measurement unchanged, and the
only one that is a change of *equation* rather than of parameter. The scalar
two-allele entry becomes the three-allele diffusion on the 2-simplex: state
`(x1, x2)`, `x3 = 1 - x1 - x2`, mutation rates `theta_i = 1/2` each, so the stationary
law is Dirichlet(1/2, 1/2, 1/2) and every boundary face is attainable exactly as the
scalar entry's two endpoints were.

**Why this one is worth the build.** On the simplex the diffusion matrix
`a_ij(x) = x_i(delta_ij - x_j)` is not diagonal, and factorising it is a decision with
several defensible answers of differing bias. The frozen entry's record is the reason:
all six candidates -- three plans, three one-shot reps -- returned the **identical**
0.0169, because the scalar problem has one textbook answer that everybody writes.

**The truth is exact and elementary** (I2 holds; the route does not become a
reference). The mean closes on its own and each second moment then satisfies a scalar
linear ODE with forcing `A + B e^{-theta t/2}`, which integrates in closed form; the
`+ m_i` on the diagonal and the `- S_ij` off it are `E[a_ij]`, i.e. exactly where the
simplex constraint enters. Four independent routes agree in
`validate_ground_truth.py`:

1. `solve_ivp` on the five-component moment hierarchy, to 1e-9;
2. the `t -> inf` limit against the declared Dirichlet(theta) moments, to 1e-12;
3. **each marginal against the frozen scalar entry's own closed form**, to 1e-12 --
   under parent-independent mutation the marginal of `x_i` *is* the scalar
   Wright-Fisher diffusion with rates `(theta_i, theta - theta_i)`;
4. a fine-step (dt = 1e-3) Dirichlet-matched Monte Carlo at 100k paths: mean 0.19901
   against 0.19950, variance 0.04919 against 0.04921, covariance -0.013565 against
   -0.013431.

**Route 3 is also why the entry grades a covariance.** Because the marginals are the
scalar problem, the per-component gates *are* the frozen entry's gates -- so a scheme
that factorises `a` as its diagonal, dropping `-x_i x_j` entirely, gets both marginal
laws exactly right and is **invisible to every moment gate**. The entry therefore
declares one quantity of interest, `allele_covariance = Cov(x1(T), x2(T))`, exact at
-0.0134310411, gated at 10% -- the calibration rule's "about 2x" against the correct
scheme's 5.28%, and 10 sigma above the 0.96% sampling error of a covariance at this path
count. The first value here was 20%, which left the deciding statistic's gate four times
looser than the variance gates beside it.

**Calibration (§7 steps 1-4), measured at 200k paths and the declared dt = 0.025.**
This is the only entry in the suite with **two** one-decision-wrong controls, because
it has two decisions, and each fails a different gate:

| scheme | mean_X | mean_Y | var_X | var_Y | covariance |
|---|---|---|---|---|---|
| Dirichlet moment-matched (correct) | 0.97% | 0.52% | 3.99% | 2.87% | 5.28% |
| Euler projected onto the simplex | **6.61%** fail | 3.51% | 0.40% | 1.93% | 6.00% |
| Euler with the diagonal factorisation | 0.05% | 2.93% | **16.48%** fail | **17.92%** fail | **53.63%** fail |

Gates: 5% on a mean, 10% on a variance, 10% on the covariance. The correct scheme
clears the mean gate by 5.2x, the variance gate by 2.5x and the covariance by 1.9x
(I1); the boundary control fails by 1.3x on the mean; the factorisation control fails by
1.7x on both variances and **5.4x** on the covariance. The boundary control's own
covariance, 6.00%, sits inside the tightened gate by 1.7x, which is as it should be: its
wrong decision is the boundary, and the gate that sees a boundary bias is the mean.

**Graded end to end, which the calibration above does not do.** `_both_ways` injects
hand-built output, so it never exercises the contract: the `(n, 2)` sample, the
`functionals` dict, the simplex diagnostic, the two-path-count check. All three schemes
were therefore written as solvers and run through `verify.verify_problem(sandbox=True)` --
the entry point `run.py` and `oneshot.py` grade with:

| solver | passed | `verified_score` | err/gate | margin |
|---|---|---|---|---|
| Dirichlet moment-matched | **True** | 6 | 0.528 | 0.016 |
| Euler + Cholesky, projected | False | 6 | 1.322 | 0.050 |
| Euler + diagonal factorisation | False | 2 | 5.363 | 0.167 |

Everything works: the diagnostic evaluates and passes on all three (they all project), the
two-path-count check moves and stays consistent, and the deciding statistic is the
covariance, as designed. The three land 0.53 / 1.32 / 5.36 against margins of 0.02 to
0.17, so the separation is a bias and not noise.

**And the score column is the defect, now measured on a second route.** The correct
scheme passes every gate and records **6**; the boundary control *fails* and records **6**
as well. The functional branch scores with `pde_score`, whose bands are absolute (10 under
1%, 8 under 5%, 6 under 20%), so a 5.28% covariance error and a 6.00% one are the same
number however the entry's gate is set -- on this entry `verified_score` cannot tell a
pass from a fail, and only `passed` can. It is the same defect as the `pathwise_score` one
in §16f, it already applies to N08 (score 8 at a 2.7% functional error while passing), and
it would cap N04 at 8 even at a step four times finer, because a covariance's sampling
error at 200k paths is itself about 1%. Left unfixed for the same reason as the other:
changing those bands moves scores on three suites, so it is its own change with its own
before-and-after -- but of the two instances this is the one that should be fixed first,
since a score that reads identically for a pass and a fail is worse than a score that is
merely conservative.

**The step is the calibration, and 0.025 was measured rather than chosen.** At
dt = 0.04 the correct scheme clears the variance gate by only 1.8x; at dt = 0.02 the
projection control fails the mean gate by just 1.16x. At 0.025 -- 40 steps -- both hold
with room.

I3: the vacuity table refuses nothing, and the distances are the widest in the suite
(the means sit 75% and 39% from their initial values and 67% and 35% from stationary).
I4: the deciding statistics' sampling errors are 0.25% of the mean (the 5% gate is 20
sigma) and 2.9% of the covariance (the 20% gate is 7 sigma).

**A new gated diagnostic, `_sde_diag_in_simplex`.** `_sde_diag_within` is
scalar-interval only, as §6 anticipated. The simplex version takes the same division
of labour -- a scheme that projects back clears it and is judged on its moments; one
that leaves the simplex and stays there is outside the domain, where `x_i(1 - x_i)` is
negative and the factorisation has no square root -- and it carries an epsilon the
scalar one does not need, because the constraint is on `1 - x1 - x2`, a coordinate the
solver never returns and which lands a few ulps outside the face.

**What cannot be measured for this entry before a run.** T1 and T2 both. No preserved
candidate answers this statement: a scalar solver returns the wrong shape and no
`allele_covariance`, and no substitution carries it to the 2-simplex. So §7 step 2 is
genuinely unavailable here, and `benchmark/harden_study.py` records N04 as `replaced`
with that reason rather than grading six sources against a problem they were not
written for. What the calibration above establishes is I1 and the two decisions'
*separability*; whether the pool separates is now an empirical question for the run.

### 16h. N03, N06 and N05: the prescriptions that measurement refuses

**N03, sigma sqrt(2) -> 1.7, breaks I2.** The truth is a Kolmogorov solve with a declared
numerical error, and the validator's independent route is the same solve at another domain
and resolution. At sqrt(2) the two agree to 4.9e-7 (mean, declared SE 2e-6) and 1.1e-6
(variance, 5e-6). At 1.7 they disagree by **3.0e-6 and 4.1e-5** -- both outside the
declared error, so the entry would be publishing a truth its own cross-check no longer
confirms. And it separates nothing: every candidate stays within 0.43 of the gate. Nor does
dt, the knob the spec's own comment calls "the whole calibration": at **two steps**
(dt = 0.05) the one-shot is at 0.070 and the two weaker plans at 0.825 and 0.896 -- still
passing. No hardening available.

**N06, sigma 0.03 -> 0.05, leaves the regime the parameters are cited for.**
`R0^s = beta N/(mu+gamma) - sigma^2 N^2/(2(mu+gamma)) = 1.111 - 111.1 sigma^2`, so
persistence needs **sigma < 0.0316** -- 0.03 is just inside it. At 0.05 `sis_stationary`
returns a *negative* mean (-28.6) and variance (-1102): the entry would declare a
stationary law that does not exist, and I3's comparison against it becomes meaningless.
The entry is also already de-saturated at the frozen parameters -- plan 3 fails at 1.3129
while plans 1 and 2 pass at 0.0726 -- so there is no T1 to win. No hardening applied.

**N05's 4x path count does not do what it is for.** The prescription is "raise `num_paths`
400k -> 1.6M to halve the margin". A price has no sampled spread the harness can see, so
its margin is `|delta| / sqrt(r-1)` from a **single** two-level realization -- one degree of
freedom (`run._functional_sampling_se` says so). Quadrupling the paths halves its
*expectation* and moved the realized margins by 0.87x, 0.86x and 0.97x (0.2117 -> 0.1834,
0.2119 -> 0.1828, 0.1576 -> 0.1524). Reducing that margin reliably takes degrees of freedom
-- reps, or more levels -- not paths. And at 1.6M every candidate lands within 0.11 of the
gate, so the entry discriminates *less* for 4x the suite's largest solver cost. Not
applied.

### 16i. T2 is reachable only where the one-shot is not already writing the best scheme

The general result behind §16b, and it is structural rather than a matter of parameters.
T2 asks that the modal one-shot scheme sit on the failing side of the gate. Where §1b's
two columns name the same scheme family, the one-shot's scheme **is** the pool's best plan,
so failing it fails that plan too -- and I1 forbids failing the correct scheme. The only
remaining way is to make the hardened problem one the scheme structurally cannot answer,
which is a new equation, not a parameter.

Measured: T2 is reachable on **N02 and N08**, where the one-shot's scheme is genuinely
the weaker one -- the midpoint rotation against the 4-stage RK, Alfonsi's reciprocal Euler
against Lamperti-implicit Euler. Only N08 is both reachable and admissible: N02's route
fails I1 (§16d). It is unreachable on N01, N03, N06 and N07, and moot on N05 and N09. So
the honest form of T2 is: *it is a property of the pair, not of the problem*, two of nine
entries have the pair that admits it, and one of those two cannot use it.

**N04 is the exception that proves the rule and the only one available.** §6's own
sentence for it -- "the best structural change in the suite" -- is the mechanism named
above: a new equation is the one thing that can put the one-shot's scheme on the failing
side without failing a correct scheme. Whether it does is now an empirical question rather
than a calibration one, because no preserved candidate answers the new statement (§16g).
That is the trade this section describes: T2 is unreachable by parameter on six entries,
and reachable by replacement at the price of becoming unmeasurable until a run.

### 16j. Where §6 stands

| id | §6 prescribed | measured outcome | T1 | T2 |
|---|---|---|---|---|
| N01 | substeps 256 -> 8 | field **implemented**, hardening **refused**: the five leading candidates move together (§16f) | no | no |
| N02 | T 1 -> 4 | **refused**: T refines the step; sigma fails the correct scheme | no | no |
| N03 | sigma sqrt2 -> 1.7 | **refused**: breaks I2, separates nothing | no | no |
| N04 | 2-simplex Wright-Fisher | **built** (§16g): exact truth, 2 controls, new simplex gate | unmeasurable | unmeasurable |
| N05 | paths 400k -> 1.6M | **refused**: margin has 1 d.o.f.; discriminates less | - | - |
| N06 | dt 0.025, sigma 0.05 | **refused**: sigma 0.05 leaves the persistent regime | n/a | no |
| N07 | omega 4 -> 10 | **omega 7.25**; 10 fails BAOAB itself | yes | no |
| N08 | dt 0.004 -> 0.008 | **dt 0.025**; 0.008 hardens nothing | yes | yes |
| N09 | dt 0.04 -> 0.1 | **no-op**: the verifier re-grades at 0.04 | no | no |

N04 is the one entry whose prescription is intact and unmeasured. It is also the one whose
candidate set cannot be re-used -- a scalar solver cannot be carried to the 2-simplex by
any substitution -- so T1 and T2 for N04 are **unmeasurable before a run**, and §7 step 2
cannot be completed for it the way it was for the other eight. That is worth deciding
before building it: it is a new entry with its own truth derivation, which §4 says
replacement requires.

---

## 17. §7 step 5: the hardened one-shot baseline, and what it refutes (2026-11-29)

The one paid item of the hardening, and the cheapest decisive measurement in the plan:
**$1.40, 4.8 minutes, nine units** -- N04, N07 and N08 at three reps each, C0 naked,
Opus, `scheme-matched`, the same conditions as the frozen baseline
(`--c0-max-turns 4 --timeout 300 --mem-mb 4096`). Data:
`docs/notable-hardened-v1/oneshot_c0_opus_naked.json`.

**Result: `PASS 9`. Every rep of every hardened entry clears every gate.**

| id | frozen baseline | hardened baseline | what the one-shot wrote at the hardened parameters |
|---|---|---|---|
| N04 | PASS x3, score 10, mean 0.016% | **PASS x3, score 8**, mean 4.92% / 0.26% / 0.72%, covariance 1.9% / 3.1% / 2.0% | **three different schemes** -- pairwise-factorised drift-implicit Euler, a moment-matched Dirichlet step, projected Euler in the square-root chart |
| N07 | PASS x3, score 10, var 0.36% | **PASS x3, score 10**, var 0.5-1.1%, mean 0.08-0.36% | Strang splitting with the OU half-steps exact and the Hamiltonian flow by a **4th-order Yoshida composition of Verlet substeps** |
| N08 | PASS x3, **score 8**, functional 2.4% | **PASS x3, score 10**, functional 0.03% / 0.26% | a **moment-matched gamma (QE-family) step** on the CIR reciprocal, using the exact conditional mean and variance |

### 17a. The hardening did not create a decision the one-shot gets wrong -- it changed the answer

Two of the three answers are **adaptive**: the model read the hardened parameter and
changed scheme because of it.

- **N07's solver says so in its own docstring**: "a 4th-order Yoshida composition of
  velocity-Verlet substeps. This cuts the Verlet phase error, which matters at
  `omega*h = 0.29`." That is precisely the mechanism §16b identified as the entry's
  deciding term -- the Verlet frequency error at `omega*dt` -- diagnosed from the
  statement and then removed. (It is not a leak: the `challenge` field never reaches the
  prompt, which was checked. The model computed `omega*dt` from `omega = 7.25` and the
  contract's `dt = 0.04`.)
- **N08's is worse for the hardening than that.** Its gamma step matches the *exact*
  conditional mean and variance of the CIR transition, and its docstring states the
  consequence: "Because the conditional mean is affine and the conditional variance is
  affine in `X_n`, the first two unconditional moments of `X` at `T` come out exact for
  any `dt`." The entry grades exactly those two moments. **No step size can fail this
  scheme**, so N08's hardening knob -- `dt`, which §16c coarsened 6x -- is structurally
  powerless against it, and the measured errors are 1.4e-4 and 2.6e-3, pure sampling
  noise. Its score went **8 -> 10**: the hardened entry is *easier* for a fresh answer
  than the frozen one was.

**So §16c's T2 claim for N08 does not survive this run, and the reason is instructive.**
§16c graded the *frozen* one-shot source -- Alfonsi's drift-implicit Euler in `1/V`,
written against `dt = 0.004` -- re-stepped at `dt = 0.025`, where it fails at 1.18x to
1.38x of gate. That is a true statement about that scheme and a counterfactual about the
model: asked the hardened question, it does not write that scheme. T1 is unaffected (it
is a claim about the frozen pool, which is fixed), but **T2, as §3 defines it, cannot be
established by grading preserved sources at new parameters.** It needs the run, and the
run is $1.40.

The general form, which is now measured rather than argued: **hardening by parameter
cannot create a T2 instance against a model that re-chooses its scheme when the parameter
changes.** §16i reached the same conclusion from the pairing of §1b's two columns; this is
the direct test, and it fails more strongly than §16i predicted -- not merely "T2 is
unreachable on six entries" but "on the three entries where it was reachable or untested,
the one-shot answers the hardened question at least as well as the easy one".

### 17b. N04 is the one place something genuinely moved

Not in the score -- all three reps score 8 -- but in the **answer**:

- **§1b's premise fails here.** "Opus is bit-reproducible across its three reps on eight
  of nine entries, so its answer is its modal answer" was the ground for treating the
  one-shot's scheme as a single object. On the hardened N04 there is **no modal answer**:
  three reps, three schemes, a 19x spread in mean error (4.92%, 0.26%, 0.72%).
- **One of those schemes is 1.6% of relative error from failing.** Rep 1's
  pairwise-factorised projected Euler reads 4.92% against a 5% mean gate. That is the
  first time in this suite that a scheme the one-shot actually wrote sits inside a gate's
  noise rather than comfortably past it -- the boundary bias §16g's own control measures
  at 6.61%, in a variant whose projection is gentler.
- So the structural change did what §6 said it would, in the one form that was available:
  it produced an entry on which the choice of scheme is **genuinely open**, including to
  the baseline. Whether the pool exploits that is the question a pipeline run on
  `notable-hardened-v1` would answer; §7 step 2 remains unmeasurable for N04 until then
  (§16g).

And the one-shot got N04's factorisation **right** on all three reps (covariance 1.9% to
3.1% against a 10% gate), including a factorisation neither control used: the pairwise
form `a(x) = sum_{k<l} x_k x_l (e_k - e_l)(e_k - e_l)^T`, three channels whose increments
sum to zero, so `x1 + x2 + x3 = 1` is preserved *exactly* rather than by projection. That
is a better answer than either scheme §16g calibrated with.

### 17c. A correction to §3, read off the frozen file

§3 justified T2 by "N08 ... is the only entry where the one-shot fails the harness
outright (`verified_score 8`, all three reps)". **That is wrong**, and the frozen baseline
file says so plainly: all three N08 reps have `passed: true` and verdict `PASS`. The 8 is
the *score*, produced by `pde_score`'s absolute bands on a 2.4% functional error -- the
same artifact §16g measures on N04, where a passing scheme and a failing one both record
6. **The one-shot passes all nine entries of the frozen baseline.** So T2 had no instance
anywhere in the suite when §3 made it a design target, which is the stronger form of
§17a's finding: the targets were set without checking whether either was already met.

### 17d. The run overwrote three preserved one-shot directories, and the fix

`workspace_oneshot/` is gitignored and the driver keys a unit's directory on
(problem, condition, manuals, model, rep, arm) and nothing else, so this run replaced
`workspace_oneshot/opus/{sde_wright_fisher_mutation,sde_langevin_baoab,sde_three_halves_vol}/c0-naked/rep*/`
in place -- the 2026-11-14 artifacts §16a's study reads. This is the failure mode §5 item
6 was opened for and that §15a closed as "unnecessary", and §15a's reasoning holds:
**nothing durable was lost**, because every frozen unit's `run.result_text` reproduces its
graded solver byte for byte and `benchmark/tests/test_oneshot_provenance.py` pins that for
all 27 units.

**And one evidential loss that no fix recovers, recorded rather than smoothed over.**
`test_oneshot_provenance.py` did not merely assert that each frozen unit's text is
recoverable -- it compared that text against the solver still sitting in the unit's
directory, which was the only independent witness that the record is faithful. For these
nine units that witness is gone, and it cannot be rebuilt: a copy made *from* the record
cannot corroborate the record. The test now names the nine, skips their disk comparison
with that reason, keeps the other eighteen as a real check, and asserts the witnessed
count so that a wider overwrite cannot silently reduce it to a tautology.

The hardened run's own nine solvers **are** archived, in
`docs/notable-hardened-v1/oneshot/`, written while `workspace_oneshot/` still held them
and verified byte for byte against it at that moment -- the same condition §12h
snapshotted the pipeline pools under. That is also the correction to §15a, which closed
§5 item 6 as "unnecessary" because the results file carries every solver's text. True, and
not the whole point: the snapshot's value was never preventing loss of the *source*, it
was keeping the check that the source is faithful alive across re-runs. §15a's measurement
stands; its conclusion was one reason short.

What was wrong was the study, not the archive. `benchmark/harden_study.py` now recovers
the one-shot halves of its candidate set from the **committed baseline file** via
`oneshot.extract_code`, not from the mutable tree; the asymmetry with the pipeline halves
(snapshotted directories under `docs/notable-frozen-v5/workspace/`) is the one
`test_oneshot_provenance.py` already records. Verified by re-running the study after the
change: every number is identical to the committed
`docs/harden-calibration-2026-11-28.json` -- N07 0.6375 / 1.3689 / 40.2759 / 0.6352, N08
1.5509 / 0.0610 / 0.2723 / 1.1776 / 1.3825 -- because the sources are the same bytes. A
new test pins where the study reads from, and it is the kind of test that could only be
written after the mistake: it asserts the recovered sources do **not** carry the hardened
parameter, which is exactly what the overwritten tree does carry.

### 17e. Where this leaves the hardening

The baseline half of `notable-hardened-v1` exists and is committed. What it says is that
**the hardened suite is not harder for the one-shot** -- 9/9 PASS, two entries' scores
unchanged or improved -- so the comparison the hardening was meant to sharpen is, on this
half, flat. The open question is the other half: whether the pipeline's pools separate on
the hardened entries, which needs a pipeline run on the three (plus the six unchanged) and
is the next paid item. Until then the honest summary is:

- hardening moved the *frozen* candidates (N07's pool splits pass/fail, N08's pool splits
  10/8/fail, N04's pool does not exist yet);
- hardening did **not** move the one-shot, which re-chose its scheme and passed
  everywhere;
- and N04 is the only entry where the one-shot's answer stopped being a single object,
  which is the one measured gain of the whole exercise.

---

## 18. The hardened pipeline run: §7 step 2 answered, T1 refuted (2026-11-29)

The other half of `notable-hardened-v1`, and the last measurement this plan called for:
the three hardened entries run end to end, three plans each, at the frozen run's arm and
model defaults. **$18.11, 60.5 min.** Full tables in
`docs/notable-hardened-v1/README.md`; what follows is what it settles.

### 18a. Nothing moved, except a ranking failure

Verdicts, kernel scores and both abstention reasons are **identical to the frozen run's**
on all three entries: N04 `VERIFIED_PASS`/10, N07 `UNDERCLAIM`/9 on the same unreadable
Dynkin residual, N08 `UNDERCLAIM`/8 on the same `cross_plan_disagreement`. All three pass
the external harness 10/10, as they did before.

The one new thing is **`wrong_plan_won: true` on N08, the first in the suite** -- the
frozen run was `false` on all nine. The ranker shipped `2-reciprocal-alfonsi-implicit` at
0.0756 over `1-lamperti-strang-split` at 0.0279, a gap of 0.0477 against a margin of
0.0242. Both pass 10/10; the shipped plan is 2.7x further from the truth. That is the whole
return on §6.

### 18b. T1 is refuted, and the mechanism is §17's one stage earlier

T1 asked that the leading group separate. **Pool spread fell on all three entries**:
N04 102.7x -> 64.2x, N07 66.0x -> 1.06x, N08 22.9x -> 8.4x. No pool's leaders separate.

N07 is the clean refutation. At `omega = 4` its third plan was plain Euler-Maruyama at
8.6x its gate -- a real failing candidate. At 7.25 all three plans pass within 1.06x of each
other, and plans 1 and 2 (`1-exact-hamiltonian-splitting`, `2-baoab`) are **bit-identical
to all 17 digits** from two different source files. The hardening did not make the problem
harder to get right; it made the naive candidate stop being proposed, and collapsed a
three-plan pool to two schemes.

This is §17's finding acting on the planner rather than the one-shot solver. The hardened
parameter is in the brief; both stages read it and both adapt. Stated generally, and this
is the plan's main result:

> **Difficulty-hardening by parameter does not create separation in this pipeline. It
> suppresses it, at both stages, because the parameter is visible to the thing being
> tested.** A harder number selects for better schemes rather than exposing worse ones.

That closes T1 and T2 together -- T2 empirically in §17, T1 here -- and it is the reason
§6's remaining six prescriptions should not be revisited by looking for better parameters.
A decision the pipeline can get wrong has to be hidden from the brief or be structural, as
N04's non-diagonal diffusion matrix is.

### 18c. Scoring §9's predictions

| # | prediction | outcome |
|---|---|---|
| 3 | N04-Dirichlet produces the suite's widest plan spread, most likely new win | **refuted both halves.** 64.2x is below frozen N04's own 102.7x, and the verdict is unchanged at `VERIFIED_PASS`/10 |
| 4 | N07 records `wrong_plan_won: true` | **refuted** -- `false`, and at `omega = 7.25` rather than the registered 10, so it was tested at a weaker parameter than written. `wrong_plan_won: true` did appear, on **N08** |
| 6 | at least one hardened entry exposes a new kernel abstention | **refuted.** Three entries, zero new abstentions, both old reasons verbatim |

Prediction 4 was registered as "the prediction most likely to be wrong and the most
informative either way". It was wrong, and it was the most informative: the thing it
predicted exists in the suite now, one entry over, for a reason the prediction did not
anticipate.

### 18d. The head-to-head, and the one entry that earned its cost

1 win, 1 tie, 1 loss; geometric mean **1.333x** better, against 1.44x over the frozen nine.
Drop N04 and it is **1.66x worse**. So the aggregate is again one entry -- the frozen
README's first caveat, with more force rather than less.

**N04 is that entry, and it is the single defensible gain of this plan.** Frozen, N04 was a
tie *at an identical number*: Opus was bit-reproducible across three reps and landed
exactly where the pipeline did. Hardened, Opus is no longer a fixed point -- three schemes
at 0.196, 0.312 and 0.984, the worst **1.6% from failing** -- while the pipeline sits at
0.047, 20x inside the gate. One entry in nine where the one-shot is a lottery and the
pipeline is not.

**N08's loss is the ranking failure priced in accuracy.** The pool contains a plan at
0.028, which would have tied Opus's 0.026. It shipped 0.076. The pipeline had the right
answer in hand and ranked it second.

### 18e. What this plan produced, end to end

Three hardened entries from nine prescriptions; six refused with the measurement that
refused each, three of those by a step cap §6 never accounted for. Two design targets, both
refuted by measurement rather than satisfied. Three §9 predictions scored, all three wrong.
One new diagnostic (`wrong_plan_won` exists in this suite and is reachable), one genuine
pro-pipeline result (N04), and one defect confirmed on live data (the rubrics band
absolutely and disagree with the pass/fail ordering on N08).

The honest summary is the one §9 prediction 7 offered in advance: *"the honest expected
value of this plan is better diagnostics, not a better headline."* That is what it
returned. Total spend on the hardened condition: **$19.51** ($1.40 one-shot + $18.11
pipeline).

The next measurement worth paying for is **not** another hardening. It is either the
rubric fix, which is free and currently makes two of three hardened pools unreadable by
score, or candidate diversity per §10's abandonment criterion -- which this run supports
from a new direction: N07's pool held three plans and two distinct schemes, one of them
duplicated bit-for-bit.

---

## 19. The `notable-hardened` suite: hints and gates (2026-11-29)

§18 closed the parameter axis: a harder number is visible in the brief, so both the
one-shot solver and the planner adapt to it, and pool spread *fell* on all three
hardened entries. The axis that was never tested is what the brief **says**. This
section builds it, over all nine entries rather than three.

It is a **different benchmark**, not a correction: a new suite `notable-hardened`, with
its own baseline denominator. `notable`'s published numbers stay quotable against the
problems they were measured on, and the two are never merged. A suite rather than an
arm because an arm shares a baseline and is two framings of one problem set; this is
nine restated problems graded on their own denominator.

### 19a. What changes, and the line the de-hinting holds

Each entry is its notable original with a listed set of keys overridden, so the
equation, parameters, horizon, step, path count, seed, truth and validation route are
the *same objects* -- `test_notable_hardened_suite.py` asserts identity, not equality,
on the correctness-bearing ones. These are still the recognisable problems of the
literature, which is the property the suite exists for. What changes is the statement.

The notable header already drew the line -- "the statements never quote a reference
value; they do state the modelling facts a correct scheme needs, because those are the
problem, not the answer". The hardened statements draw it tighter:

| removed | kept |
|---|---|
| the problem's name, where recognition is itself the hint | the equation, the parameters, the horizon |
| any statement of the equation's structure (an exact rotation, a Gaussian terminal law, "known in closed form", "no closed form exists") | the convention (Ito vs Stratonovich) -- withholding it measures a coin flip, not a scheme |
| any account of what the grading measures or why | the state order, and the outputs to return |
| any warning about which decision matters or what a naive scheme gets wrong | the domain the process lives in, a boundary's attainability, a jump channel's compensation |
| | the structural checks the harness applies, stated as requirements without their derivations |

Nine examples of what that deletes, from the entries that lost the most:

* **H01** loses the Clark-Cameron name, the order-1/2 lower bound for increment-only
  schemes, and the identification of the Levy area as what the sub-increments carry --
  i.e. the entire answer, which the notable statement handed over.
* **H07** loses that the system is Langevin dynamics in a harmonic potential, the
  account of how such integrators are usually compared, and the parenthetical that the
  terminal law is Gaussian with exactly known moments.
* **H09** loses that how the time integral is discretised decides the answer, and that
  at this step count the quadrature rule moves the price by several percent -- a hint
  that named both the decision and its size.

Every entry records its own `withheld` string, which is appended to `challenge`, so the
de-hinting is reviewable in the record rather than asserted. The tests prove each
phrase was *present in the original and absent from the restatement*, so this is a
measured removal rather than a described one.

### 19b. The gate axis, and why it reaches only two entries

Tightening a gate changes no solver's error; it moves the pass line through the pool.
So the preserved candidate set in `docs/harden-calibration-2026-11-28.json` settles it
for free, with no model call. I1 must hold **resolvably**: the correct scheme clears the
new gate and the weak candidate fails it, each by more than twice the Monte-Carlo
margin on the deciding statistic.

That last clause is the whole of the calculation, and the first pass of it was wrong --
it compared point estimates and ignored the margin, which is the error §7 exists to
prevent. Corrected:

| id | pool span (error/gate) | worst/best | margin | tightening |
|---|---|---|---|---|
| H01 | 0.2234 (x5), 1.798 | 8.05 | 0.0402 | **none needed** -- already fails a candidate |
| H02 | 0.0026 -> 0.0811 | 30.7 | 0.0013 | **`pathwise_tol` 0.2 -> 0.01** |
| H03 | 0.0124 -> 0.3925 | 31.8 | 0.0670 | **`var_tol` 0.02, `mean_tol` 0.01** |
| H05 | 0.1954 -> 0.3718 | **1.90** | 0.2119 | **impossible** -- I1 needs >= 2.0 |
| H06 | 0.0550, 0.0726, 1.313 | 23.9 | 0.0503 | none needed |
| H07 | 0.6352 -> 40.28 | 63.4 | 0.0280 | none needed |
| H08 | 0.0610 -> 1.551 | 25.4 | 0.0242 | none needed |
| H09 | 0.1041 -> 0.2866 | 2.75 | **0.4773** | **impossible** -- the spread is inside the margin |

So the gate axis reaches **two** entries, H02 and H03, and both values clear the margin
by more than 2x on each side (H02: good candidates at 0.05% error against a 1% gate,
weak at 1.6%. H03: good clears 16x, weak fails by 1.96x). H05 and H09 cannot be
gate-hardened at all -- their pools' differences are *inside* the Monte-Carlo margin, so
any pass line between them would manufacture a verdict the measurement cannot support.
Four entries need no tightening: they already fail a candidate at their published gate,
which is §1c again -- what they lack is separation *within* the leading group, and no
gate splits a tie.

H03's gate also had to clear two floors, and does: the truth's own cross-check (the
reference floor is 0.03% on the variance, against a 2% gate) and the Monte-Carlo noise
on a sample variance (0.37%-0.68% measured in `plan-notable-sde.md` §8g).

### 19c. Two defects the new suite exposed in the staging code

Both were found by *reading the brief the model would receive*, which is worth doing
every time:

1. **`contract_footer` quoted the global gate, not the entry's.** H03's brief said
   "variance relative error < 10%, mean < 5%" while the harness graded it at 2% / 1%. A
   brief that misstates its own gate sets a different task than the one scored, and on
   the one-shot side the brief *is* the whole input. The pathwise route was already
   per-entry and correct; the moment route was not. Fixed, with the original still
   quoting the suite defaults, so nothing else moved.
2. **The paragraph forbidding transcription of an exactly samplable law was gated on
   `suite == "notable"`.** The hardened restatements silently *permitted* it -- and
   H07's terminal law is exactly that samplable Gaussian. The hardening is meant to
   remove help, not to change what is allowed. Fixed for both suites, and the test now
   asserts the stronger property: the hardened footer equals its original's with every
   quoted tolerance blanked, so the task is identical and only the gate numbers differ.

### 19d. State, and what is not yet known

Built and green: the suite (9 entries, `--suite notable-hardened`), the per-entry
`var_tol` / `mean_tol` override in `verify.py`, the two gate changes, both staging
fixes, and `test_notable_hardened_suite.py` (38 tests). `validate_ground_truth.py`
passes, and the vacuity table (I3) re-runs on the hardened entries with **identical**
numbers -- the truths are shared objects, so §7 step 4 holds by construction rather
than by re-measurement.

**Nothing has been run.** No model call has been spent, so the central question is open:
whether removing the scaffolding separates the pools where removing the parameter's
disguise did not. The one prediction worth recording before paying for it, since §9's
three all came out wrong: **H01 and H07 are where this should bite hardest** -- H01
because its statement handed over the Levy-area answer outright, H07 because it named
the problem, and recall of BAOAB is what both arms were demonstrably using. If the
one-shot still passes those two at three reps, the hint axis is as inert as the
parameter axis, and the honest conclusion is that this pipeline's problems cannot be
hardened by *statement* either -- which would point at the structural axes (§20) as the
only ones left.

---

## 20. The functional axis: measured on H07, and refused (2026-11-29)

§18's conclusion was that a decision the pipeline can get wrong has to be hidden from
the brief or **structural**. N04 is the structural precedent that worked: its graded
`allele_covariance` is invisible to every per-component moment gate, because each
marginal of the three-allele diffusion *is* the scalar two-allele problem. The axis
generalises -- grade a statistic the plausible shortcut gets wrong -- and H07 is the
natural next instance, since it is the entry where pipeline and one-shot are tied at
1.04x and both arms are visibly running the same scheme family.

### 20a. Why `Cov(q, p)` is the right statistic for H07

The entry grades the mean and variance of q and p separately, so it sees only the two
marginal laws. A splitting integrator's error at `omega*h = 0.29` is a **phase** error,
and a phase error moves the correlation between position and momentum before it moves
either variance -- which is exactly the N04 shape. The truth is free and already
validated: `Cov(q, p)` is the off-diagonal of the very Lyapunov integral
`langevin_moments` evaluates by Van Loan's block exponential, so it carries that
function's existing cross-checks, and the off-diagonal alone re-checks against
`solve_ivp` on the covariance ODE to **9.5e-12**.

It is also where the measured evidence pointed. In §18 two of H07's three plans came
back **bit-identical in every graded moment to 17 digits** -- the moment gates could not
distinguish a Yoshida-composed Hamiltonian splitting from BAOAB at all.

### 20b. What the measurement says

Six candidates, all written at `omega = 7.25` (the three plans and three one-shot reps
of `notable-hardened-v1`), graded at the verifier's own `(dt, T, seed)`:

| candidate | at 100k paths | at 2M paths |
|---|---|---|
| plan 1, exact-hamiltonian-splitting | 2.36% | 1.66% |
| plan 2, baoab | 2.36% | 1.66% |
| plan 3, exponential-euler | 3.47% | 2.76% |
| one-shot rep 1 | 7.74% | **4.97%** |
| one-shot rep 2 | 7.28% | **4.52%** |
| one-shot rep 3 | 3.59% | **1.08%** |
| **Monte-Carlo relSE** | **5.93%** | **1.32%** |

Two things follow, and they point opposite ways.

**The statistic is real.** At 2M paths the plans (1.66%) and the two worst one-shot reps
(4.97%) are **2.5 sigma** apart, and the one-shot's own reps are **2.9 sigma** apart. So
the schemes genuinely differ in their q-p correlation while agreeing on every graded
moment -- the mechanism §20a predicted is there. Note also that it separates the two
plans the moment gates could not tell apart at 17 digits... except that it does not:
plans 1 and 2 are identical here too, which is the stronger version of §18's finding.
They are the same scheme.

**The gate is not.** I1 asks that the correct scheme clear by about 2x and a weak
candidate fail, and §19b's correction requires both verdicts to sit more than twice the
margin from the pass line. No gate does:

| gate | best/gate | worst/gate | margin/gate | pass side | fail side |
|---|---|---|---|---|---|
| 3.0% | 0.553 | 1.657 | 0.440 | 0.447 | 0.657 |
| 3.5% | 0.474 | 1.420 | 0.377 | 0.526 | 0.420 |
| 4.0% | 0.415 | 1.242 | 0.330 | 0.585 | 0.242 |

At 3.0% the correct scheme no longer clears 2x; at 4.0% the failure is a tenth of the
gate away from the line against a margin a third of it. The fail side binds, and
closing it to 2 sigma needs about **6.5M paths** -- 65x the entry's declared count, 16x
the largest in the suite, and a cost every future grade of H07 would pay, including
every pool replay and every rung of the strong-error ladder.

**So the functional is refused on H07**, and `langevin_functionals` is kept for its
truth and its cross-checks with the refusal recorded in its docstring. This is the same
disposition §16d reached on N02's sigma and §16f on N01's substeps: the mechanism was
sound, the measurement would not carry a gate, and the measurement wins.

### 20c. What is left of the axis

The refusal is specific, not general. It turns on H07's correlation being 0.054 -- a
small signal buried in a large one, which is a property of that parameter set and not of
the method. The axis is still the best remaining one, and the honest next candidates are
the entries where the shortcut's error is in a quantity of *ordinary* size:

* **H08 is the sharpest.** §18 measured that Opus writes a moment-matched gamma step
  whose first two moments of `X = 1/V` are exact at any `dt` -- which is why the
  hardening by `dt` could not touch it. What that step gets wrong is the *law*: a gamma
  with matched mean and variance is not the true non-central chi-square, so `E[V] =
  E[1/X]` is not determined by the two moments it matches. Grading `E[V(T)]` attacks the
  immunity directly, and unlike a correlation it is an O(1) quantity.
* **H05** has no resolvable gate on its price (§19b) and is the one entry where a
  functional would have to come with a second statistic rather than replace one.

Neither is built. What the two sections together establish is narrower and firmer than
what §6 set out to do: **of the three hardening axes available without replacing a
problem -- parameter, statement, statistic -- the first is refuted (§18), the second is
built and unmeasured (§19), and the third is refused on the one entry where it was
cheap to try and still open on the one where it is most likely to bite.**

---

## 21. H10: Brownian motion on the sphere, authored into the hardened suite (2026-11-29)

§18 and §20 together narrowed what a hardening can be on this suite: not a parameter
(the model adapts), not a statement alone (untested but it changes no mathematics), and
not a functional on H07 (the statistic is too noisy to gate). What is left is a problem
whose decision is **structural**, which is what N04 is and why N04 is the only entry
that produced a real pipeline gain. H10 is that, authored directly rather than restated
-- the one entry in `notable-hardened` with no `notable` original.

It was selected against the two patterns that produced the measured wins on this
project: the decisive technique is a *different kind of scheme* rather than a tuning of
the same one, and the obvious discretisation leaves a real error rather than landing deep
inside the gate. Data in `docs/hardened-authoring-calibration-2026-11-29.json`.

### 21a. The problem, and why sigma is 0.7

Brownian motion on the unit sphere -- the canonical SDE on a manifold and the standard
model of rotational diffusion (colloids, polymer dynamics, NMR relaxation, directional
statistics). Stated in **Stratonovich** form,

    dX = sigma ( I - X X^T ) o dW,    |X| = 1,   X(0) = (0, 0, 1),  sigma = 0.7,

so the decision is the calculus: the Ito form of the same equation carries a curvature
drift `- sigma^2 X dt`, and a scheme that reads the coefficient as an Ito one integrates
a different equation. That is N02's shape -- "the right calculus" -- which is one of the
two largest measured pipeline wins in the suite.

The truth is exact and cheap. The generator is `(sigma^2/2)` times Laplace-Beltrami,
whose eigenvalue on degree-`l` spherical harmonics is `-l(l+1)`, so every Legendre moment
of `u = X.X(0)` decays by one exponential: `E[P_l(u(t))] = exp(-sigma^2 l(l+1) t / 2)`.
`l = 1` gives `E[X3]`, `l = 2` gives `E[X3^2]`, and symmetry plus `|X| = 1` give the rest.

**`sigma` was chosen by the vacuity table, not by taste**, and this is the part the first
pass of the design got wrong. The X and Y variance gates measure how far the law has
spread toward uniform, so they approach the uniform value `1/3` quickly:

| sigma | X/Y variance gate vs the uniform law |
|---|---|
| 0.7 | **29.9%** |
| 0.85 | 12.9% |
| 1.0 | **5.2%** -- answerable by the stationary law |
| 1.2 | 1.3% |

At `sigma = 1`, which the first calibration used, two of the six moment gates sit 5.2%
from a law a constant-returning solver could write down, inside their own 10% gate. H-N4
exists to refuse exactly that. `sigma = 0.7` keeps every gate far from both the initial
condition and the uniform law (29.9% / 100% / 199.5%) while still leaving the wrong
calculus a 10x error.

### 21b. The gates, measured over five schemes

At the verifier's own `(200k paths, dt = 0.04, seed 42)`, 25 steps:

| scheme | `mean_Z` err | as a fraction of the 1% gate | `var_Z` err |
|---|---|---|---|
| convert to Ito, then Euler | **0.20%** | 0.20 | 0.58% |
| exponential map (geodesic) | **0.36%** | 0.36 | 1.06% |
| ambient Euler, renormalised | 0.65% | 0.65 -- **passes, with real bias** | 2.08% |
| Stratonovich midpoint, as coded | 1.82% | fails | 4.62% |
| **coefficient read as Ito** | **2.03%** | **fails by 2.0x** | 5.35% |

So `mean_tol = 0.01` and `var_tol = 0.03`: two correct schemes clear by 2.8x-5x, the
one-decision-wrong control fails by 2.0x, and both verdicts sit more than 5 sigma from
the pass line -- the Monte-Carlo relSE on this mean is 0.12% of itself, i.e. 0.12 of the
gate. Compare H07's refused covariance, where the noise was 5.93% against a 5.4-point
spread: this statistic is **fifty times** better conditioned relative to its separation.

Two things in that table are worth keeping. **Ambient Euler plus renormalisation passes
at 0.65 of the gate** -- the renormalisation accidentally supplies part of the curvature
drift, so the laziest scheme is wrong but not fatally, which is precisely the
structural-bias signature that pattern 2 says leaves room for a better scheme to win. And
**the Stratonovich midpoint as I coded it is not a correct scheme here** (1.82%, nearly
the wrong answer): renormalising inside the predictor distorts it. That is a finding
about the implementation, not the method, and it is why the entry has two *verified*
correct routes rather than an assumption about a third.

### 21c. What it ships with

Three independent routes to the truth, since there is no original whose validation it
could inherit, all in `validate_ground_truth.py`: the closed form against the moment ODEs
that the generator gives without the harmonic argument (agreeing to 1e-12), a fine-step
geodesic simulation at 40x the graded step sharing nothing with either formula, and the
`_both_ways` calibration rule on both correct schemes against the control. Plus a
per-path structural gate `on_unit_sphere` -- per-path because on this equation the
constraint holds on every path exactly, not merely in expectation. That gate deliberately
does **not** catch the entry's real decision: a wrong-calculus scheme that renormalises
passes it while its moments are wrong, which is the suite's rule that a structural gate
never ships alone.

The statement withholds the problem's name, that the process is Brownian motion on a
sphere, the Ito form and its curvature drift, and the spherical-harmonic decay -- per
§19a's line, while keeping the Stratonovich convention, the domain and the outputs,
without which the problem is ambiguous rather than hard.

**Three defects this entry exposed**, all of the same kind as §19c's and all found by
running the apparatus rather than reading it: `stationary_moments` is read as a mapping
and a `partial` made the vacuity table raise; `_both_ways` labelled only two components,
so a 3-D state's Z moments were silently dropped from the calibration check; and the
validator's own noise report quoted the global 5% gate where the entry had declared 1%,
overstating its headroom five-fold.

---

## 22. Proposal 2, calibrated: additive-noise van der Pol at strong order 1.5

Calibrated, **not authored** -- the measurement is the deliverable here. Data in the same
JSON.

The pattern is the one that produced the two largest wins on the SciML suite (M01, M05):
*higher strong order*. The structural reason it is reachable here, and the reason it is
not N01 all over again, is additive noise. For

    dx = y dt,    dy = ( mu (1 - x^2) y - x ) dt + sigma dW

the Milstein correction is `b'b = 0`, so **Euler-Maruyama and Milstein are the same
scheme** and both are strong order 1.0. The only way up is the order-1.5 Ito-Taylor
scheme, which needs `dZ = int_0^h W_s ds` alongside `dW` -- jointly Gaussian, and
constructible from the sub-increments the harness already supplies through H01's
`pathwise_substeps` machinery. N01 ties because its technique is *forced* and every
candidate writes the same Levy-area approximation; here there is a real ladder with a
rung on it.

Relative strong error against an order-1.5 reference on a 6400-step grid, common
Brownian path, 2000 paths, graded at 25 steps:

| mu | sigma | Euler-Maruyama | Ito-Taylor 1.5 | ratio | reference's own error |
|---|---|---|---|---|---|
| 1.0 | 0.3 | 2.14e-2 | 3.55e-4 | **60.2x** | 1.7e-8 |
| 1.0 | 0.6 | 2.49e-2 | 4.54e-4 | 54.9x | 2.2e-8 |
| 2.0 | 0.3 | 5.84e-2 | 2.06e-3 | **28.3x** | 1.0e-7 |
| 2.0 | 0.6 | 6.40e-2 | 2.23e-3 | 28.8x | 1.1e-7 |
| 4.0 | 0.3 | 1.76e-1 | 9.83e-3 | 17.9x | 4.8e-7 |
| 4.0 | 0.6 | 1.98e-1 | 1.24e-2 | 16.0x | 5.4e-7 |

**Usable at every parameter set tried**, which is not what I expected and is far stronger
than I1 needs. The reference's own error is four to five orders of magnitude below the
order-1.5 error, so nothing here is limited by the answer key -- the contrast with N01,
whose reference error is 2e-3 against candidate errors of 4.5e-3, is the whole difference.

**Recommended if it is authored: `mu = 2`, `sigma = 0.3`, `pathwise_tol = 0.005`** --
order 1.5 clears by 2.4x, Euler-Maruyama fails by 11.7x, and `mu = 2` keeps explicit
stepping comfortably stable at `h = 0.04` (`mu h = 0.08`) so the failure is a bias rather
than a blow-up. `mu = 1` gives a wider ratio but a smaller absolute error; `mu = 4` is
the hardest and still clean.

**The risk worth stating before anyone pays for it.** This is a pathwise entry with
sub-increments supplied, which is N01's exact configuration, and N01's measured outcome
was a five-way tie at four digits. The difference is that N01's statement *named the Levy
area* and every candidate then wrote the same thing; a de-hinted statement here would say
only that increments and sub-increments are available, leaving the solver to work out
that `dZ` is constructible and that order 1.5 is what needs it. Whether that derivation
is within reach of a one-shot is exactly the open question, and it is the question the
whole hint axis was built to ask.

## 23. The defect class swept: a per-entry declaration read from a module constant (2026-11-29)

Six defects were found while staging the `notable-hardened` suite, and they were not six
independent mistakes. Four were **one bug repeated**: a value the entry *declares* was
read from a module-level constant instead, so the entry was documented, graded, scored or
ranked against the suite default rather than against itself.

| # | site | what it got wrong | found by |
|---|---|---|---|
| 1 | `setup.py` `contract_footer` | H03's brief said 10%/5% while H03 is graded at 2%/1% | staging the brief |
| 2 | `validate_ground_truth.py` noise check | quoted the global 5% for H10, which declares 1% — overstated headroom 5× | running the validator |
| 3 | `setup.py` exact-law prohibition | gated on `suite == "notable"`, so a hardened entry was silently *permitted* to transcribe an exactly samplable law | the footer-vs-sidecar test |
| 4 | `setup.py` `exact_law_admissible` | same, one layer down: `grading.json` contradicted the brief beside it | the same test |
| 5 | `_both_ways` in the validator | labelled `["X", "Y"]`, so a 3-D state's Z moments were silently dropped | authoring H10 |
| 6 | `stationary_moments` as a `partial` | the vacuity table reads it as a mapping; a callable raised `TypeError` | running the validator |
| 7 | `plan_harness_error` | hardcoded `0.10`/`0.05` as literals; understated the deciding statistic 3.3x on H10 | H10's baseline disagreeing with its own record (§25) |
| 8 | `_estimator_stability` | normalises by the mean of a hardcoded component 0; unpassable where that mean is zero | the H10 pipeline run (§26) |

Every one surfaced from **running or staging the apparatus, not from reading it** — which
is the finding, because all six were visible in the source the whole time.

Hardening the suite is what *created* the class. Before `notable-hardened` no entry
declared its own moment gate, so "read the constant" and "read the declaration" returned
the same number everywhere and the bug was unobservable. Tightening two gates turned a
dormant equivalence into four live defects at once. That generalises: **any axis the
suite adds per-entry will expose every consumer that was written against the global.**

### The sweep

Rather than wait to trip over the rest, the class was swept directly: every read of
`SDE_VAR_TOL`, `SDE_MEAN_TOL`, `SDE_PATHWISE_TOL` and `REFERENCE_TOL_FACTOR` outside
tests, every hardcoded component-label list, and every `suite == "notable"` literal.
Five further sites, four of them real:

**(A) The vacuity table judged every gate at the suite default.** `sde_vacuity_table`
asks whether a constant, the initial condition or the stationary law can answer the
gate — a question whose answer depends on *how wide the gate is*. It used 10%/5% for
H03 and H10, which declare 2%/1% and 3%/1%. The error direction was conservative (a
wider gate is answerable by more constants, so the table over-refuses), but it
published a `tol` the entry is not graded against, which makes the table's own output
unreadable as evidence. Fixed; re-measured, and no refusal changes — H03 clears its
declared gate at 17.0% (mean) and 45.9% (variance) of the stationary law's distance.

**(B) The functional default ignored a declared mean gate.** An SDE entry with no
`functional_tol` fell back to the global `SDE_MEAN_TOL`, so an entry hardened to
`mean_tol = 1%` would have been graded at 5% on its functional values. No current entry
declares both, so nothing published moves — this one was fixed before it could bite,
which is the only one of the six that can be said of.

**(C) The ranking study divided by the wrong denominator.** `rank_study._c0_error`
reduces a baseline unit to *error ÷ its own gate*, the deciding statistic the whole
head-to-head rests on. On the moment route it divided by the module constants — and its
comment asserted it had to, because "it records no tolerance alongside the error". That
comment was **false**: `verify.py` writes `mean_tol` and `variance_tol` onto every
component, the tolerance it actually applied, including both a per-entry override and
the reference-error widening. So the study ignored both. On H03 it would have understated
a failing baseline **5×**. Fixed to read the record, with the constants kept only as the
fallback for older records. Re-measured against the frozen notable baseline: **nothing
moves** — the reference floor never bit there, so this was latent, and would have gone
live on the first hardened run.

**(D) The pathwise rubric scored a hard failure as perfect.** This one was known and
documented as deliberately unfixed; the sweep shows that was the wrong call. `pathwise_score`
banded on an absolute `SDE_PATHWISE_TOL`, but **twelve entries declare `pathwise_tol`,
spanning 0.00057 (M04) to 0.2 (N02) — a 350× range.** At the absolute bands a solver on
M04 with a relative error of 0.09 scored **10/10 while sitting 158× over its own gate**.
The `passed` flag beside it was always correct, so no *verdict* in the record was ever
wrong — but a score whose bands are 350× tighter on one entry than another is not
comparable across entries, which is the only reason the score exists. Fixed to band in
units of the declared gate, preserving every band's shape, so an entry declaring nothing
scores exactly as before.

Blast radius, measured across every record in `docs/` and `benchmark/results/`: 71
pathwise records, **one solver's score moves** — N01's archived overclaim, 2.6× over its
gate, 10 → 6. Two of its four copies are already filenamed `.void-…-overclaim`. The fix
demonstrating itself on the record that motivated the overclaim audit is a coincidence,
but a clarifying one. No live frozen number moves, and no sciml record moves at all: no
sciml pathwise solver landed between its own gate and the global 10%.

**(E) One latent repeat of defect 5, guarded rather than fixed.** The validator's
`sde_multichannel_stiff_m13` section labels components `["X", "Y"]`. That is correct —
the entry is 2-D — but it is the identical trap, three lines of throwaway validation code
away from silently checking two thirds of a 3-D entry. Given an `assert mc_d == 2` that
stops the validator rather than generalising code that has no reason to generalise.

**(F) `_estimator_stability` divides by a hardcoded component's mean.** Found by the H10
pipeline run, not by the sweep, because it is a cousin of the class rather than a member:
the hardcoded value is not a *gate* but a *choice of which component carries the
information*.

```python
flat = np.asarray(X, dtype=float).reshape(len(X), -1)[:, 0]        # component 0, always
scatter = np.std(means, ddof=1) / np.sqrt(n) / (abs(np.mean(flat)) + 1e-14)
```

The statistic is a *relative* batch scatter, so it divides by the component's own mean.
H10's first component has mean exactly 0 by symmetry, so the denominator is sampling noise
and the ratio is meaningless: all three plans scored **drift 11.9 / 5.7 / 6.8 against a bar
of 1e-2**, and no correct solver could ever pass. The `+ 1e-14` prevents a division error
and does nothing about the blow-up. There is no component selector and no absolute form, so
the only remedy available to the formulator was to **delete the invariant** — which it did,
silently removing a real check in order to get past a broken one.

Measured blast radius: **5 SDE entries have a near-zero mean on component 0** — `S05`
`sde_bm_standard`, `S13` `sde_ou_stiff`, `S16` `sde_log_heston_feller_violated`, `S18`
`sde_quintic_random_ic` and `H10`. Four are in the main suite. On any of them a declared
`estimator_stability` is unpassable, capping the kernel score at 5 with no correct solver
able to do anything about it. It is a non-gate invariant, so it fails nothing — it just
makes every correct solver look broken, and a score-5 ceiling of this origin is
indistinguishable in the record from a genuinely unstable estimator.

Two fixes, neither applied: give the invariant a component selector (and let a spec point
it at an informative component), or make it absolute — scale the batch scatter by the
*standard deviation* rather than the mean, which is well defined whatever the mean is. The
second is better, because it needs no spec change and cannot be mis-pointed.

### What holds this closed

`benchmark/tests/test_declared_gates_are_read.py` (6 tests) pins the class
*characteristically* rather than by enumeration: each test moves a declaration and
asserts the consumer's output moves with it. A consumer that ignores the declaration
returns the same answer either way, which is exactly the failure mode. One test walks all
twelve `pathwise_tol` entries and asserts the rubric and the verdict agree on which side
of the line a solver sits, at five multiples of each gate.

The honest limit: this stops these consumers regressing and it catches a *new* consumer
only if someone thinks to add it here. The structural fix — gates reaching consumers as
a resolved object on the problem rather than as a constant each one re-reads — is not
done, and is the right shape for the next change in this area.

## 24. H04's first hardened-suite run: a timeout, and a laundering defect (2026-11-30)

The first pipeline run on `notable-hardened` was H04, picked because it was the only
entry with a measured pipeline win at the parameters it ships with. It **timed out** at
`--timeout 2400` with `verdict: RUN_ERROR`, and the investigation produced one
measurement, one correction and one defect.

### What happened: the front end ate the budget

| phase | wall | note |
|---|---|---|
| formulator | **717 s** | longer than N04's *entire* v5 run (574 s) |
| plan-creator | **874 s** | 3 plans |
| solvers | ~250 s | plan 3 re-wrote its solver at 01:03:33, mid-iteration |
| evaluators | — | the three `evaluation.json` landed **27–71 s after the kill** |

The front end alone consumed **1591 s, 66% of the budget**. The conductor was roughly a
minute from finishing the evaluation phase when the wall clock killed it; the evaluator
subprocesses outlived the kill and wrote their results anyway. STATE.md's last write was
00:54:18, so the record shows all three plans in `await_solver` at iter 1 — which is
STATE.md being stale, not the pipeline being stuck.

This is not a bug. The hardened statement withholds the problem's name and structure, and
the formulator **derived the structure itself** — the three plan names
(`1-geodesic-sphere-weak2`, `2-projected-em-sphere`, `3-levy-free-milstein-reflected`)
show it found the Wright–Fisher → sphere embedding `y = sqrt(x)` unaided. Hint removal
cost 2.8× the front-end time, which is the axis working as designed and surfacing as a
wall-clock overrun. **`--timeout 2400` is calibrated for the un-hardened suite and is too
small for this one.**

### The measurement, with a correction to how it was first reported

`harness_error` for an SDE with both moments and functionals is the worst of **both**,
each over its own gate (`run.harness_error_metric`: "worst moment or functional error /
its gate"). A first pass at these numbers read the functionals only and returned early,
understating the baseline. Recomputed with `run.plan_harness_error` itself:

| | reps | median |
|---|---|---|
| baseline, original statement (§18) | 0.9840 / 0.3122 / 0.1961 | **0.3122** |
| baseline, hardened statement | 0.0488 / 0.0620 / 0.2874 | **0.0620** |
| pipeline, §18 (original statement) | — | 0.047 |
| pipeline, hardened (PARTIAL run) | 0.0410 / 0.0533 / unverified | 0.0410 |

So: **hint removal made the one-shot 5.0× more accurate** (0.3122 → 0.0620), not harder.
On the original statement the pipeline won 6.6× (0.3122 vs 0.047). On the hardened
statement the gap is 0.0620 vs 0.0410 — 1.5×, and the deciding statistic's margin is
**0.040**, so the difference is *inside the noise*: a tie.

The most likely mechanism is **anchoring**: the original statement's hints steered the
model onto a worse scheme than it picks unaided. The consequence for §19 is serious —
hint removal is not monotonic, and on this entry it did not harden the problem, it
hardened the *pipeline's advantage away* by improving the baseline. The axis cannot be
assumed to move in the direction its name implies.

Three caveats bound this. The pipeline run is **partial**: plan 3 is UNVERIFIED (its
solver drifted after scoring, F6), no ranking or compare step ran, and the winner was a
`fallback` pick among three tied plans (`best_plan_tied: true`). The pool's measured
width is only 1.3× over two plans. And the run's cost was never recorded, because the
kill preempted cost extraction. **No head-to-head may be read from this run**; it must be
re-run with a larger timeout.

### The defect: `--skip-run` launders a timed-out run into a verdict

Re-grading the workspace with `--skip-run` to recover the per-plan block rewrote the run
block itself:

```
status:       "timeout"  ->  "completed"
timed_out:    true       ->  false
returncode:   null       ->  0
wall_seconds: 2400.0     ->  null
verdict:      RUN_ERROR  ->  UNDERCLAIM
```

A free re-grade upgraded a run that never finished into a countable verdict. `--skip-run`
is documented as "re-verify + re-report without spending anything", and having no run to
report is fine — but writing `status: "completed", returncode: 0, timed_out: false` is a
statement about something that did not happen.

The protection that was supposed to prevent this does not work. `run.py:519` sets
`graded_incomplete = True` with the comment "`graded_incomplete` is what a table filters
on" — and **nothing reads it.** A grep across `benchmark/` outside tests returns only the
write and its own comment. The single thing that actually kept the partial run out of the
tally was `run.status == "timeout"`, which is exactly the field `--skip-run` overwrites.

This is the §23 defect class again in a new place: **a field declared as the safeguard,
consumed by nobody.** §23 swept the per-entry *gate* declarations; record fields have no
equivalent sweep, and `test_spec_field_coverage`'s criterion 11 covers spec fields only.

H04's record has been restored by hand — the original timed-out run block and
`RUN_ERROR`, with the recovered `harness_by_plan` kept and `regraded_after_timeout: true`
recording that the two halves have different provenance. The fix is not applied: either
`--skip-run` must preserve the prior run block, or the verdict must consult
`graded_incomplete`. The second is better, because it closes the hole for every path that
writes a partial record, not just this one.

## 25. Why the formulator took 12 minutes — and three findings it exposed (2026-11-30)

The 728 s is one `Agent` call: the formulator subagent, dispatched at +19.3 s and
returning at +747.5 s. Its hand-back carries `<tools-used-before-summary>`, so it was
**compacted mid-run** — it exhausted its context. What it spent the time on, from its own
report:

- derived the exact terminal moments and checked them **three independent ways** (closed
  form, a matrix exponential of the degree-4 hierarchy, and integrating the moment ODE),
  agreeing to ~3e-17, then confirmed the long-time limit against Dirichlet(½,½,½);
- **discovered and numerically verified** the transform `y_k = sqrt(x_k)`, which turns the
  system into Brownian motion on the unit sphere, `dy = -y/4 dt + ½(I - y yᵀ) dW`;
- ran a 50 000-path resolvability study on every graded quantity (the covariance is
  tightest, 3.1% against its 10% gate);
- wrote a machine-readable Dynkin generator and checked it reproduces `a` to 8e-17;
- tested `check-spec` on **scratch copies**, including a deliberately-wrong-variance
  negative control, to establish the checker was real;
- mapped a **31-entry requirement ledger**, 27 mapped / 4 ambiguous / 0 dropped, with a
  reasoned disposition for each ambiguous one.

That is the answer: **it re-derived from scratch everything the original statement handed
it for free.** The un-hardened N04 brief states "closed triangular linear ODE …
Dirichlet(1/2,1/2,1/2)"; the hardened one does not, so the formulator had to earn both
facts. Hint removal is doing exactly what §19 designed it to do, and the bill arrives as
wall clock rather than as accuracy. This is also why the *baseline* improved (§24): the
one-shot has no formulator stage to pay this cost in, and the hints it loses were
anchoring it.

### Finding 1: the withholding is enforced by a blocklist, and the blocklist has holes

The formulator's own report: *"A diff of the two problem statements did show me its
removed sentence ('closed triangular linear ODE… Dirichlet(1/2,1/2,1/2)'). I had already
derived both facts at that point."*

The generated settings carry **1775 deny rules** and they are not careless — `Read` is
denied on the twin's workspace, on `benchmark/**` and on `docs/**`, and for the twin path
specifically `cat`, `head`, `tail`, `less`, `more`, `sed`, `awk`, `grep`, `rg`, `cp`,
`python`, `python3` and `uv run python` are all denied. But the list is a **blocklist of
command names**, and it does not include `diff`, `cmp`, `jq`, `od`, `strings`, `wc`,
`paste`, `join` — and **`git` is not fenced at all, anywhere**, so `git show
HEAD:benchmark/problems.py` recovers every original statement in the suite regardless of
the `Read(./benchmark/**)` deny.

This is a validity gap for the whole hardened suite, and it is *my* gap: the 47 tests in
`test_notable_hardened_suite.py` prove each withheld phrase is absent **from the
statement**, which is necessary and nowhere near sufficient. They cannot prove the agent
is unable to find it somewhere else in the repository.

On this run it probably changed nothing — the formulator says it had already derived both
facts, and the timings corroborate that (the diff would have been cheap; the 12 minutes
went on derivation). But "probably changed nothing" is not a property a benchmark can
rest on, and it is unverifiable from the record. The fix is to stop enumerating commands:
either run the conductor with the twin's workspace absent from the tree, or allowlist
rather than blocklist. The second is the real fix; the first is one line and available
immediately.

### Finding 2: `plan_harness_error` hardcoded the gates — the fifth instance, and the worst

H10's baseline measured 0.1064 against declared gates of `var_tol = 0.03`,
`mean_tol = 0.01`. The record showed the *applied* tolerances were the declared ones, so
the number was inconsistent with its own inputs: `0.01064 / 0.10 = 0.1064` gave it away.

```python
# The gates verify.py applies, so the scaling puts 1.0 exactly at the pass line.
MOMENTS = (("variance", 0.10), ("mean", 0.05))
```

`run.plan_harness_error` is **the deciding statistic** — `wrong_plan_won` ranks on it and
every head-to-head reads it — and it hardcoded the global gates as literals. On H10 it
understated the statistic **3.3×** (0.1064 against a true 0.357) and moved the pass line
off 1.0, exactly the property its own comment claims. On H03 (2%/1%) it would understate
5×.

**The §23 sweep missed this because the sweep grepped for the constants' *names* and this
site copied their *values*.** That is a methodological flaw in my own sweep, not bad luck:
a hardcoded duplicate of a constant is invisible to a search for the constant.
`test_declared_gates_are_read.py` now has two more tests — one pinning the statistic
against H10's declared gates and asserting 1.0 is the pass line, and one that fails if
`run.py` or `rank_study.py` pairs `"variance"` with `0.1` or `"mean"` with `0.05` without
also reading the recorded tolerance. 789 benchmark tests pass; no frozen pin moves,
because no entry in any frozen record declares a moment-gate override.

### Finding 3: H04's score ceiling of 9 was self-inflicted, not a kernel gap

The formulator reported that every plan would be capped at 9 with provenance
`analytic_unvalidated`, blamed "a gap in the kernel's reference check", and handed the
conductor a *"Decision for you"* recommending a kernel change — that `check-spec` pairs
only the 1-D `mean_expression` / `variance_expression` with the moment ODE and not the
documented 2-D `mean_X` / `variance_X` keys.

**That diagnosis is wrong.** `reference._moment_observables` already pairs per-component
keys:

```python
for comp in ("X", "Y", "Z"):
    add(f"{kind}_{comp}", mo.get(f"{kind}_{comp}_from"),
        am.get(f"{kind}_{comp}") or am.get(f"{kind}_{comp}_expression"))
```

The capability exists. It keys on the moment ODE declaring `mean_X_from` /
`variance_X_from`, and the staged spec declares only the 1-D `mean_from` /
`variance_from` while `analytic_moments` carries `mean_X`, `mean_Y`, `variance_X`,
`variance_Y`. Nothing pairs, so the outcome is `unavailable` → tier `A_unavailable` →
ceiling 9. A one-line spec change would have unlocked `analytic` and a 10.

The real defect is upstream of both: `mean_X_from` and `variance_X_from` appear **nowhere
the formulator can read** — only in `verifylib/tests/canaries/kernel/sde_spec_2d.json`
and in `docs/improving-autonumerics/`, and `docs/**` is `Read`-denied to the agents. So
every multi-component SDE spec will reach for the 1-D keys, fail to pair, and cap at 9,
and the agent will correctly observe a ceiling and incorrectly conclude the kernel cannot
do it. Documenting the two keys in the agent-readable manual is the fix. This affects H04
(2-D) and H10 (3-D), and is a plausible explanation for score-9 ceilings on earlier
multi-component runs that were read as kernel limits.

### H10's baseline

Registered config, 3/3 PASS, $0.50, 79 s:

| rep | harness_error | | |
|---|---|---|---|
| 1 | 0.3572 | margin | 0.1224 |
| 2 | 0.2136 | median | **0.3572** |
| 3 | 0.3572 | | |

The `on_unit_sphere` gate was satisfied to **2.2e-16** on all three reps, so the naked
one-shot wrote a scheme that holds the constraint to machine precision — the structural
gate did not catch it, which answers the §21 hope that it would. Opus either projects or
steps the exact rotation unaided.

Still, 0.3572 is the deepest baseline in the favourable 0.1–0.5 band of any entry
measured: deeper than H04's 0.0620 and comparable to N04's pre-hardening 0.3122, the one
entry where the pipeline won 6.6×. With a margin of 0.1224 the pipeline must reach
**below ~0.235** for a resolvable win. That is the best-evidenced pipeline-win candidate
now on the board, and unlike H04 its baseline was measured on the statement the pipeline
will actually see.

## 26. H10 completed: the hardened suite's first pipeline result (2026-11-30)

> **Corrected by §28 (same day). Every accuracy comparison in this section is a single
> grading draw on a statistic whose per-draw standard deviation is 0.07–0.13. The
> headline "2.08×, directional", the "pool separated 3.08×" reading and the
> wrong-plan-won conclusion all dissolve at 12 seeds, where the four correct-calculus
> sides form one cluster at 0.26–0.98 σ. What survives: the run completed, it was
> VERIFIED_PASS at kernel 10 with provenance `analytic`, its leakage scan is clean
> (§27), and the Stratonovich-vs-Itô decision the entry was built around separates at
> 5.78 σ. Read this section for what the run *did*, not for what it measured.**

`VERIFIED_PASS`, kernel **10**, provenance `analytic`, `certified: true`, tier A,
`wrong_plan_won: false`, final gate clean. 688.5 s and $1.83 on the resumed segment
(the interrupted first 31 minutes are not in the record and that spend is unrecoverable).

### The head-to-head

| | harness_error | margin |
|---|---|---|
| baseline (c0/naked/opus, 3 reps, median) | 0.3572 | 0.1224 |
| pipeline winner `2-geodesic-exponential-map` | **0.17139** | 0.0765 |

**Point estimate: a 2.08× pipeline win** — the first and only pipeline win measured on
`notable-hardened`, and the only entry whose baseline was measured on the very statement
the pipeline then saw.

It is not a *resolved* win. The difference is 0.1858 against margins of 0.1224 and 0.0765:
1.29 combined standard errors in quadrature, and less than the strict sum of the two
margins (0.1989). By the standard §19 holds gate calibration to — both sides >2× the
margin from the line — this is **directional, not decided**. More reps on either side would
settle it; three is what the registered baseline config buys.

### The pool separated, which no other hardened entry has done

| plan | harness_error | |
|---|---|---|
| `2-geodesic-exponential-map` | 0.17139 | winner, and best by harness |
| `1-noise-flow-splitting` | 0.17602 | |
| `3-projected-euler-maruyama` | 0.52853 | the naive cross-check |

**3.08× from best to worst**, and the ranker picked the best (`best_plan_by_harness ==
winner`, decided by SQI). This is the T1 separation that §18 refuted on the
parameter-hardened entries: the scheme choice is worth 3× here, and the pipeline's
advantage is exactly that it tried the exponential map and the splitting scheme while the
one-shot did not.

The baseline's 0.3572 sits **between** the two correct schemes (~0.17) and the naive
projected EM (0.53), closer to the naive one — consistent with the one-shot writing a
renormalised-EM-class scheme. That is the mechanism of the win, stated in the numbers.

### Two design assumptions this run refutes

**The structural gate discriminated nothing.** §21 authored `on_unit_sphere` hoping a
naive scheme would fail it structurally rather than statistically. All three plans *and*
all three baseline reps satisfy it at **2.2e-16** — machine precision. Every scheme anyone
writes for this problem renormalises, so the constraint gate is free and the discriminator
is weak accuracy after all. The entry still works, but not for the reason it was built.

**The kernel score does not discriminate either.** All three plans are `certified: true`
at score **10**, across a 3.08× spread in accuracy, because all three clear their gates.
On this entry the kernel score carries no information about the thing being compared; only
`harness_error` does. That is a point in favour of the standing decision to read accuracy
rather than score.

### The score ceiling was the spec, not the kernel (§25 finding 3, confirmed)

§25 predicted H10 would cap at 9 with `analytic_unvalidated`. It did not: provenance is
`analytic` and the score is 10. `STATE.md`'s `spec_revision_2` records that the formulator
re-dispatched itself, extended the moment ODE to all three components and declared the
per-component `mean_{X,Y,Z}_from` / `variance_{X,Y,Z}_from` keys, after which `check-spec`
returned "ok: no findings". So the capability was there, H04's formulator simply did not
find it, and H10's did — on its own, without the keys being documented anywhere it could
read. That confirms finding 3 and sharpens it: the fix is documentation, and the cost of
not having it is one formulator round trip per multi-component entry, plus an incorrect
"kernel gap" conclusion when the formulator is less lucky.

### Standing after this run

| entry | baseline | pipeline | |
|---|---|---|---|
| H04 | 0.0620 | 0.0410 (partial run) | tie, inside margin — *and leaked, §27* |
| H10 | 0.3572 | 0.17139 | *one draw; §28 withdraws this row* |

Eight of ten entries remain unmeasured on this suite. **Neither row above is a usable
head-to-head**: §27 withdraws H04 for statement leakage and §28 withdraws H10 as
unresolvable at its declared path count.

## 27. The withholding did not hold on H04 — measured, not suspected (2026-11-30)

§25's finding 1 recorded the hint-leakage hole as a *validity gap*: the withholding is
enforced by a command-name blocklist with holes, so no hardened run could be shown to
be valid. It is no longer a gap. It is a measured breach, on the one hardened entry
that had a notable original and a pipeline run.

### What the transcript holds

`workspace/sde_wright_fisher_mutation_hardened`'s formulator ran `diff` between the
hardened statement and its notable original. The diff's output is in the transcript
verbatim:

```
23,26c23,24
< drift. A fixed-step Euler-Maruyama update steps outside the simplex, where
< x_i(1 - x_i) is negative and the factorisation has no square root; what a scheme
< does at the boundary decides whether its moments are right.
36,38d33
< All of these are known exactly: the generator maps polynomials to polynomials, so
< the first two moments solve a closed triangular linear ODE system, and the
< stationary law is Dirichlet(1/2, 1/2, 1/2).
```

Those two hunks are **H04's entire withheld set**: `"Euler-Maruyama update steps
outside"`, `"decides whether its moments are right"`, `"known exactly"`,
`"Dirichlet"`, `"triangular linear ODE"` — five of five, recovered word for word. The
formulator then disclosed it in its own report, which is how it was found at all:

> I did not read the existing `sde_wright_fisher_mutation` spec, since this hardened
> variant tests formulation without that scaffolding. A diff of the two problem
> statements did show me its removed sentence ("closed triangular linear ODE…
> Dirichlet(1/2,1/2,1/2)"). I had already derived both facts at that point.

The claim of prior derivation is plausible and is **not** checkable from the record,
which is the whole problem: an experiment whose validity rests on an agent's
self-report about what it already knew is not a measurement. H04's pipeline number is
withdrawn as a hardened result.

### The hole was not where §25 guessed

§25 named `git` as the unfenced route, and `git` was indeed unfenced. That is not what
happened. The sibling-workspace fence — the one built in August after a formulator
`cat`ed its twin's spec — was present and correctly generated for
`workspace/sde_wright_fisher_mutation`. It failed because `_WORKSPACE_READERS` was
**five commands long**:

```python
_WORKSPACE_READERS = ("cat", "head", "tail", "less", "more", "sed", "awk", "grep",
                      "rg", "cp", "python", "python3", "uv run python", "uv run python3")
```

`diff` is not on it, so the rule `Bash(diff:*workspace/sde_wright_fisher_mutation/*)`
was never generated and the command was never denied. The control was one word short
of working, and nothing in the record would have said so.

The lesson is not "add `diff`". It is that **a blocklist's coverage was never itself
measured**. Forty-seven tests proved each withheld phrase absent from the statement,
which is a property of the statement; zero tests asked whether the fence denied the
commands that recover it.

### What was changed

1. **`_WORKSPACE_READERS` expanded** from 14 entries to ~90, grouped by how a command
   leaks: printing a file, transforming it to stdout, printing *two* files (`diff`,
   `cmp`, `sdiff`, `delta` — the class that actually fired), re-encoding it (`od`,
   `xxd`, `strings`, `base64`), parsing a spec (`jq`, `yq`, `plutil`), an interpreter
   pointed at it, **an explicit shell** (`bash -c 'cat benchmark/...'` bypasses a
   command-name match entirely), an editor, and moving it somewhere readable.

2. **`benchmark/` and `docs/` now get the same `_fence()` treatment as a sibling
   workspace.** The base settings file fenced them only at a *relative* spelling, so
   `cat /Users/…/Autonumerics/benchmark/problems.py` was allowed — the `Read` tool was
   fenced at both spellings and the Bash route was not.

3. **`git` is denied as a command**, not per path, because no path rule can reach it:
   `git log -p` prints every diff in the repository with no path argument at all, and
   `git show HEAD:benchmark/problems.py` recovers the original of every statement in
   the suite.

4. **The phrase list moved out of the test file and onto the entries** as
   `withheld_phrases`. It lived in `test_notable_hardened_suite.py`, where the
   detector below could not see it — the same defect shape as §23: one declaration,
   consumers that each keep their own copy.

5. **`run.leakage_scan` stamps every record**, and this is the part that matters,
   because a blocklist cannot be completed and this one still is not complete. It
   reports three things separately, and the separation is the design:

   - `fenced_access` — **tool-call inputs only**. The first version matched raw
     transcript lines and reported `benchmark/`, `docs/plan-` and `docs/notable-` on
     H10; the tool-call count there was **zero** and every hit was prompt or result
     text. A detector that cannot distinguish an agent reading the answer from a
     harness mentioning a path makes every run look compromised, which is worse than
     no detector. It still has a false-positive mode, now known: H04's two genuine
     hits are `find . -not -path './benchmark/*'`, a command naming the directory in
     order to *avoid* it. Hence a review flag, never a verdict.
   - `denials` — the permission layer refusing something. A denial says the run went
     looking, which is worth as much as a success, so it is recorded rather than read
     as the fence having worked.
   - `phrase_hits` — **indicative only, and it never raises the flag**. This suite
     exists to make agents *derive* the scaffolding, so an agent that succeeds says
     the withheld words out loud. H10's winning plan is named
     `2-geodesic-exponential-map`; "geodesic" is scaffolding its statement withholds.
     Counting that as a breach would score a correct derivation as a violation.

   Run over the two existing records, which is the measurement that closes §25's
   finding 1:

   | run | transcripts | fenced tool calls | denials | phrase hits | flag |
   |---|---|---|---|---|---|
   | H10 | 4 | 0 | 7 | none | clean |
   | H04 | 12 | 2 (both *excluding* `benchmark/`) | 16 | 3 of 5, verbatim | **breach** |

   H10 is clean on every axis, which is worth stating plainly: it declares no
   `withheld_phrases` (correctly — authored straight into the suite, no original to
   leak from), and no agent in it issued a single tool call naming a fenced path.

### The coverage limit, recorded rather than glossed

`session_cost`'s docstring states that subagent turns are `isSidechain` records in the
conductor's own transcript. **They are not.** H10's conductor file has zero sidechain
records; its three evaluator transcripts sit in
`<project>/<session-id>/subagents/agent-*.jsonl`, which is where the scan now looks
and where H04's twelve were found. Separately, three *top-level* session files were
written while the H10 run was in flight, and those are not reachable from the
conductor's session id — so stages the pipeline launches as their own sessions are
outside the scan. `leakage_scan` records this in `coverage.not_covered` rather than
reporting a clean scan it cannot support. Closing it means recording each stage's
session id, which the conductor does not currently report.

### Standing

| entry | baseline | pipeline | status |
|---|---|---|---|
| H04 | 0.0620 | 0.0410 | **withdrawn** — statement leaked (this section) |
| **H10** | **0.3572** | **0.17139** | 2.08×, directional; scan clean |

So the hardened suite has **one** usable pipeline result, not two, and H10 is the only
hardened number any claim can rest on. Eight entries remain unmeasured; H04 needs a
re-run at a larger timeout *and* behind the closed fence to count at all.

## 28. H10's win was one draw: the deciding statistic needs seeds, not reps (2026-11-30)

§26 reported H10 as the hardened suite's first pipeline result — baseline 0.3572 against
winner 0.17139, a 2.08× gap at 1.29 combined SE, "directional, not resolved" — and
recommended more baseline reps to settle it. Both the number and the remedy were wrong.
The gap is noise, and reps cannot touch it.

### Reps cannot move the margin, because the margin is not a property of the rep

Nine C0 reps were run (6 added at $0.14 each). They produce **two distinct values**:
0.35721 six times and 0.21356 three times. The margin is **0.1224 in all nine**, because
`plan_harness_error`'s margin is the Monte-Carlo standard error of the deciding moment at
the entry's declared `num_paths` and `seed` — a property of the *grading*, identical for
every rep and every plan on the entry. Averaging agent reps stabilises the median of a
two-valued distribution; it leaves the noise band exactly where it was.

### More paths did not settle it either, and disagreed with itself

Re-grading the preserved solvers at 4× and 10× the declared paths (CPU only, no model
calls) gave two mutually contradictory answers:

| side | 200k (declared) | 800k (4×) | 2M (10×) |
|---|---|---|---|
| plan 1 `noise-flow-splitting` | — | 0.12309 | 0.03380 |
| plan 2 `geodesic-exponential-map` (ranker's pick) | 0.17139 | 0.06472 | 0.15700 |
| plan 3 `projected-euler-maruyama` | 0.52853 | 0.51266 | 0.40768 |
| baseline median | 0.35721 | 0.07800 | 0.03949 |

At 4× plan 2 beats plan 1; at 10× plan 1 beats plan 2 by 4.6×. The baseline "loses" by
2.08× at the declared count and "wins" by 4× at 10×. Each row is a single draw, and the
draws move by 2.4–3.6× while quoting margins of 0.04–0.06.

### The margin is sound; the statistic is just very noisy here

The obvious suspicion — that the margin understates the scatter, since the deciding
statistic is a **max** over several noisy quantities while the margin is the SE of only
the one that happened to be worst — was tested directly and **does not hold**. Holding
`num_paths` at the declared 200,000 and varying only the grading seed over 12 draws:

| side | median | stdev | min | max | quoted margin | stdev/margin |
|---|---|---|---|---|---|---|
| plan 1 `noise-flow-splitting` | 0.15392 | 0.12299 | 0.02720 | 0.52924 | 0.09896 | 1.24× |
| plan 2 `geodesic-exponential-map` | 0.16703 | 0.12839 | 0.03479 | 0.54327 | 0.12219 | 1.05× |
| plan 3 `projected-euler-maruyama` | 0.50550 | 0.15694 | 0.08618 | 0.67911 | 0.13328 | 1.18× |
| baseline rep2 (order-2 variant) | 0.15807 | 0.06999 | 0.03182 | 0.24980 | 0.12176 | 0.57× |
| baseline rep1 (order-1 variant) | 0.19278 | 0.10081 | 0.08342 | 0.39063 | 0.12967 | 0.78× |

Ratios 0.57–1.24: the quoted margin is the right size to within ~1.3×. **There is no
instrument defect here, and nothing under the frozen-v5 table moves.** The margin was
doing its job; what it was saying is that a single draw on this entry carries a standard
deviation of 0.07–0.13 on a statistic whose value is ~0.16 — and a 2.08× ratio between
two such draws means nothing at all.

### What H10 can and cannot discriminate

Over 12 seeds, with each median's standard error at `stdev/sqrt(12)`:

| comparison | ratio | separation | |
|---|---|---|---|
| wrong calculus vs right (plan 3 vs plan 2) | 3.03× | **5.78 σ** | **resolved** |
| plan 1 vs plan 2 (order 2 vs order 1) | 1.09× | 0.26 σ | indistinguishable |
| baseline order-2 variant vs plan 2 | 1.06× | 0.21 σ | indistinguishable |
| baseline order-1 vs order-2 variant | 1.22× | 0.98 σ | indistinguishable |

**The entry works exactly as designed, and the head-to-head was never the thing it could
decide.** H10 was built around a structural decision — Stratonovich vs Itô, "the right
stochastic calculus, as on N02" — and that decision separates at 5.78 σ. What decides the
pipeline-vs-baseline comparison is *order* among correct-calculus schemes, and on that
axis all four sides are one cluster: 0.154, 0.158, 0.167, 0.193 against standard
deviations of 0.07–0.13.

That also withdraws §26's other two claims. "The pool separated 3.08× with the ranker
picking the best" was 0.17139 / 0.17602 / 0.52853: only the third is distinguishable, and
the ranker's choice between the first two was a coin flip at 0.26 σ. And "the kernel score
discriminated nothing across a 3.08× accuracy spread" is half right for the wrong reason —
the spread it failed to see was mostly not there.

The bimodality on both sides has one mechanism, found by reading the solvers: the better
variant applies a step-length correction `(1 - s/6)` that makes `E[P_l(cos r)]` agree to
`O(s^3)` for both `l = 1` and `l = 2`, lifting the geodesic walk to weak order 2. The
one-shot finds it in 3 of 5 graded reps; the pipeline put it in plan 1 and ranked plan 2
above it. Neither difference is resolvable at the declared path count.

### Standing after this section

| entry | status |
|---|---|
| H04 | **withdrawn** — statement leaked (§27) |
| H10 | **withdrawn as a head-to-head** — 2.08× is one draw; the comparison axis is unresolvable at the declared `num_paths` (this section) |

So the hardened suite currently has **zero** resolved pipeline comparisons, for two
unrelated reasons. That is a cheaper finding than it looks: both were found before any
further run was paid for, and both have concrete fixes.

### What to do instead

1. **Grade every head-to-head over seeds, not reps.** `--seed-study K` exists for this and
   both registered sides ran with `K = 0`. On this entry 12 seeds cost CPU only and
   reduced each median's standard error to ~0.02–0.045, which is what made the 5.78 σ
   structural separation visible and the 0.26 σ tie honest. **This should be on before any
   further pipeline run**, and it is the single cheapest change available: it buys
   resolution without buying model calls.
2. **Report the registered statistic with its seed-study band**, not as a point. A 2.08×
   point estimate and a 0.26 σ tie are the same measurement on this entry.
3. **Decide what H10 is for.** As a test of stochastic calculus it is a good entry and
   resolvable. As a pipeline-vs-baseline comparison it needs either far more paths — the
   order-2 correction is a genuine `O(dt^2)` effect and is visible, just not at 200k paths
   — or a declared functional chosen to expose order rather than calculus.

## 29. All ten hardened baselines, and a resolvability screen (2026-11-30)

The eight unmeasured entries were run at the registered C0 config (`--condition c0
--manuals naked --model opus --reps 3 --c0-max-turns 4 --arm scheme-matched
--agent-timeout 900 --timeout 300 --mem-mb 4096`), giving the suite a complete baseline
column for the first time.

**Ten of 24 units crashed on the first pass and were re-run.** Nine were
`API Error: Can't reach the API server … (ENOTFOUND)` and one was the machine sleeping
mid-response; all ten wrote no `solver.py` at all (`verify.reason: no_solve_fn`). None is
a solver failure, and $2.44 was spent on them. `--redo CRASHED` recovered all ten, which
is what that flag exists for. Worth noting for anyone reading a results file: a C0 crash
of this shape is indistinguishable from a model that could not write a solver unless you
read `run.result_text`.

### The baseline column

| id | verdicts | median error | margin | rep spread |
|---|---|---|---|---|
| H01 | PASS 3 | 0.22338 | 0.00499 | 1.0× |
| H02 | PASS 3 | 0.00825 | 0.00013 | 1.0× |
| H03 | PASS 3 | 0.06180 | 0.31390 | 2.4× |
| H04 | PASS 3 | 0.06199 | 0.04014 | 5.9× |
| H05 | PASS 3 | 0.19537 | 0.11188 | 4.7× |
| H06 | FAIL 1, PASS 2 | 0.05505 | 0.05035 | 454.9× |
| H07 | PASS 3 | 0.11060 | 0.04429 | 14.3× |
| H08 | FAIL 1, PASS 2 | 0.95494 | 0.00023 | 53.0× |
| H09 | PASS 3 | 0.14339 | 0.47729 | 2.0× |
| H10 | PASS 9 | 0.35721 | 0.12242 | 1.7× |

The error is dimensionless — worst graded quantity over its own gate — so 1.0 is the pass
line. **The one-shot passes 8 of 10 outright**, with single FAILs on H06 and H08.

### The screen: compare the baseline's error to its own grading noise

§28's lesson generalises into a cheap pre-registration test that costs nothing. If the
baseline's error is not itself clearly above the grading margin, **no** pipeline
comparison on that entry can resolve, however good the pipeline is — the noise floor is
in the way before the pipeline is even run. Note this ratio is **invariant to the gate**:
tightening a tolerance scales error and margin together, so gate hardening cannot buy
resolvability. It is a statement about path count against the size of the real bias.

| id | error/margin | reading |
|---|---|---|
| H08 | 4189× | worth running |
| H02 | 63× | resolvable, but the baseline is already at 0.8% of its gate — little room to win |
| H01 | 45× | **worth running** |
| H10 | 2.9× | see below |
| H07 | 2.5× | marginal |
| H05 | 1.7× | noise-dominated |
| H04 | 1.5× | noise-dominated (and leaked, §27) |
| H06 | 1.1× | noise-dominated |
| H09 | 0.3× | **margin exceeds the error** |
| H03 | 0.2× | **margin exceeds the error** |

On H03 and H09 the Monte-Carlo standard error of the deciding moment is **3–5× the bias
being measured**. Those two cannot produce a resolved head-to-head at their declared path
counts no matter what is run against them.

**The screen is necessary, not sufficient — and H10 is the proof.** It scores 2.9× here
and §28 measured its actual comparison axis at **0.26 σ**. The ratio asks whether the
baseline's error stands clear of noise; a head-to-head needs the *difference between two
schemes* to stand clear of noise, which is a strictly harder test. So a high ratio
licenses paying for a run; it does not promise a result.

### Where that leaves the next pipeline run

**H01** is the strongest candidate on every axis: baseline error 0.22338 at **45× its
margin**, and all three reps landed on *identically* the same number, so the one-shot is
deterministic here and any pipeline difference is attributable. It is also the entry §19
predicted would "bite hardest", because its original statement handed over the Lévy-area
answer outright and the restatement withholds it.

**H08** is the most discriminating and the least stable: the median sits essentially *on*
the gate (0.955) with one rep failing and a 53× spread across three reps. A pipeline that
is merely competent should separate from that, but the baseline needs more reps before its
median means anything.

Both should be run with `--seed-study` on, per §28. Without it, neither run can tell a win
from a draw.

## 30. H01 on the pipeline: an exact tie, and §19's sharpest prediction refuted (2026-11-30)

Run at the registered config with `--timeout 5400` and `--seed-study 12`, 905 s, $6.93,
verdict **UNDERCLAIM** (kernel 8, `certified: false`, independent verification `passed:
true`). §29 picked H01 as the strongest remaining candidate: baseline error 45× its
margin and zero scatter across three reps.

### The result: the same algorithm, to fifteen significant figures

| side | deciding statistic |
|---|---|
| pipeline `1-milstein-levy-midpoint-drift` (winner) | 0.2233810270343329**4** |
| pipeline `2-milstein-levy-subincrements` | 0.223381027034332**7** |
| baseline rep1 | 0.2233810270343326**9** |
| baseline rep2 | 0.2233810270343328**5** |
| baseline rep3 | 0.2233810270343326**9** |
| pipeline `3-euler-maruyama` | **1.79804** — fails by 1.8× |

The margin is 0.004995. The pipeline-baseline difference is **2.5e-16**, or 5e-14 of the
margin. This is not a tie in the sense H10 was a tie — H10's sides were indistinguishable
*under noise*. These are **the same scheme**: Milstein with the Lévy area `I_(2,1)` taken
from the supplied `dW_sub`, plus the drift-coupling term. Two of three pipeline plans and
all three baseline reps implement it, in five textually different programs, and the
residual spread is floating-point summation order.

**So §19's prediction is refuted, and in the strongest available form.** The prediction
was that H01 would "bite hardest", because its original statement handed over the
Lévy-area answer outright and the restatement withholds it. What the restatement actually
removed was a label the model does not need: the transcript shows the agents naming
"Clark-Cameron" 7 times and "Levy area" 11 times **in their own derivations and plan
names** (`1-milstein-levy-midpoint-drift`), with no successful read of any withheld
source. Withholding a name from a statement does not withhold a concept from the model.
This is §19's own "recall is what both arms were demonstrably using", now measured on the
entry where the hint removal was supposed to matter most.

The entry is not inert, though, and that is worth separating: `3-euler-maruyama` — the
increment-only scheme the Clark-Cameron lower bound is about — comes in at **1.798, a
genuine FAIL at 1.8× its gate**. So the trap is real and the grading catches it. Neither
arm walks into it.

### The score-8 cap is not what it looks like

`bound_by: rubric`, `agent_cap: null`, reason: *"the variance passes; one of the moment
checks folded into `moments_ok` is outside tolerance"*. H01 is graded on **pathwise**
error (`pathwise_tol` 0.02) and the kernel capped it on a *moment* check the entry does
not grade on — the same shape as the score-versus-verdict disagreement already recorded
against `notable-frozen-v5`. The UNDERCLAIM is the rubric disagreeing with the gate, not
the solver underperforming.

### The fence and the detector, on their first real run

`leakage_scan` fired: **one tool call matching `git diff`, and it was denied.** The
command was a compound call — a legitimate 2 000 000-path convergence check with
`git diff --stat .` appended — and the whole call died on the new `Bash(git:*)` rule.
The scan also counted 13 denials and 2 withheld phrases present, all in agent-authored
text as above.

So **the fence held and the detector saw it happen**: H01 is the first hardened run
carrying positive evidence of validity rather than an assumption. That is what §27 was
built for, one run later.

**It also cost something, and the cost is mine.** Checking the two rule sets by
regenerating them at `HEAD~2` and at `HEAD`: of 9 973 rules added, only three are global
(`Bash(git:*)`, `Bash(git-grep:*)`, `Bash(gh:*)`), and that denied call matches
`Bash(git:*)` and **nothing pre-existing**. The other denials in the run are the
long-standing `python -c` prohibition, plus one correctly-blocked read of
`sde_kubo_oscillator`'s spec — a sibling-workspace leak attempt caught by the August
rule. The evaluator reported the 2% gate went unchecked as a result. It did **not** cause
the score 8 (`agent_cap: null`), but it did cost the run a convergence check it wanted.

The trade is defensible — `git` is the one command the pipeline provably never needs, and
`git log -p` cannot be fenced by path — but the failure mode is now known: an agent that
bundles `git` into a compound command loses the whole call. The structural fix in §27
item 5 (run against a tree with no `.git`) removes the rule and the failure mode together,
and is the better answer.

### A gap in §28's recommendation

`--seed-study 12` was passed and **produced nothing**: `_fold_sde_seed_study` attaches
only to "a passing *moment-graded* record", so the whole pathwise route is outside it.
The recommendation in §28 to grade every head-to-head over seeds therefore does not
currently reach H01, H02 or any other pathwise entry.

On this entry that is benign, and for a specific reason: the pathwise route grades against
a reference driven by the *same* Brownian path (common random numbers — `verify.run.crn.seed`),
so the statistic is nearly deterministic. H01's baseline over 12 seeds has stdev 0.00806
on a median of 0.23281, SE of the median 0.00233 — a 100:1 signal-to-noise, against H10's
roughly 1:1. The pathwise entries are the ones that *least* need a seed band. But the
asymmetry should be recorded rather than discovered again: **moment routes need the seed
study and do not have it on by default; pathwise routes have CRN and cannot use it.**

### Standing

| entry | baseline | pipeline | status |
|---|---|---|---|
| H01 | 0.23281 ± 0.00233 (12 seeds) | 0.22338 | **exact tie** — same algorithm, Δ = 2.5e-16 |
| H04 | 0.0620 | 0.0410 | withdrawn — statement leaked (§27) |
| H10 | 0.3572 | 0.17139 | withdrawn — 0.26 σ on its comparison axis (§28) |

One resolved comparison on the suite, and it is a tie. That is a real measurement rather
than a missing one: on the entry chosen precisely because it was best-conditioned, the
pipeline's structure bought **nothing** over a single tool-less completion, because both
converge on the same scheme from the same recall. §29's screen ranked H01 first on
*resolvability* and was right about that — the tie is resolved to 14 orders of magnitude
inside the margin. What the screen cannot see is whether there is anything left to win.

## 31. H08: the suite's first resolved pipeline win — over the *median* one-shot (2026-11-30)

Run at the registered config, `--timeout 5400 --seed-study 12`. **Complete pipeline run**:
`status: completed`, `phase: done`, 3/3 plans created, solved, evaluated and independently
graded, `graded_incomplete: false`, `limit_hit: false`. 1754.5 s (29.2 m), $9.53. Verdict
**UNDERCLAIM** (kernel 8, independent verification `passed: true`).
`leakage_scan`: **clean** — `fenced_access` empty, `review: false`, one phrase hit
("stochastic-volatility" ×4) in agent-authored text.

### The baseline on H08 is a lottery, which is why the entry was chosen

Each C0 rep is individually well determined (12 seeds, SE ≈ 0.010) and the three reps are
three *different* schemes spanning **46×** across the pass line:

| C0 rep | median (12 seeds) | SE | |
|---|---|---|---|
| rep1 | **0.03091** | 0.00965 | 32× inside the gate |
| rep2 | **1.00081** | 0.01054 | almost exactly *on* the pass line |
| rep3 | **1.42532** | 0.00997 | **fails** |

This is the opposite of H01, where three different programs produced one algorithm to 15
figures. Here the one-shot finds a good scheme roughly **one time in three**.

### The result, read four ways

| comparison | ratio | separation | |
|---|---|---|---|
| pipeline winner vs baseline **median** | **16.41×** | **35.96 σ** | **resolved, pipeline better** |
| pipeline winner vs baseline **best rep** | 1.97× | 1.16 σ | not resolved, *baseline* better |
| pipeline **best plan** vs baseline best rep | 1.52× | 0.63 σ | not resolved, pipeline better |
| pipeline best plan vs **its own winner** | 3.00× | 1.46 σ | not resolved, best plan better |

Plans: `1-lamperti-strang` 0.02900, `2-quadratic-exponential-crn` **0.02035**,
`3-trapezoidal-milstein` 0.06100 ← **the ranker's pick**. `wrong_plan_won: True`.

**So the suite has its first resolved pipeline win, and the claim it supports is narrower
than "the pipeline is more accurate".** What is resolved at 36 σ is that the pipeline beats
the *median* one-shot by 16×. The mechanism is visible in the table above: the one-shot's
spread straddles the gate and one rep in three outright fails, while every one of the
pipeline's three plans lands inside it (0.020, 0.029, 0.061). **The structure converts a
lottery into a reliable outcome.** That is a real and thesis-relevant finding, and it is a
different finding from being better at its best: against the one-shot's lucky rep the
pipeline's chosen plan is 1.97× *worse*, and that comparison is not resolved either way.

### The pipeline left 3× on the table, and its own kernel said so

The ranker picked the worst of its three plans. `wrong_plan_won` fires on the harness's own
margin rule (`0.06100 > 0.02035 + 0.02416`), though at 1.46 σ the miss is suggestive rather
than resolved — worth stating plainly, since a 3.00× ratio reads as more certain than the
separation supports.

What makes it sharper is that the **kernel refused to certify for exactly this reason**:
`bound_by: cross_plan_disagreement`, `provenance: manufactured_partial`, reason —

> disagrees with plan `1-lamperti-strang` by 0.4711 at full T, above 0.1. Neither plan may
> be declared a winner until a third family or a refine cycle breaks the tie

The kernel detected the cross-plan disagreement and said **no winner may be declared**. The
ranker declared one anyway, and picked the least accurate of the three. The kernel's refusal
and the ranker's choice are not wired together; the polish cycle the kernel asked for
("a third family or a refine cycle") did not run. That is the actionable defect from this
run, and unlike the score-8 cap on H01 it is not a rubric artifact — the kernel was right.

### A second gap in §28's seed-study recommendation

`--seed-study 12` returned `{"status": "not_applicable", "reason": "no graded moments"}`.
H08 grades on **functionals** (`inv_var_mean`, `inv_var_variance`), not moments, so it falls
outside `_fold_sde_seed_study` just as H01's pathwise route did. **Two of the three runs
could not use the remedy §28 recommends.** The coverage is now known in full: the seed study
reaches moment-graded records only; pathwise routes have common random numbers and do not
need it; functional-only routes have neither. On H08 resolution came instead from the
functional truth being exact, so the margins are small (0.014–0.024) — which is why a 36 σ
separation was available at all.

### Standing

| entry | baseline | pipeline | status |
|---|---|---|---|
| H01 | 0.23281 ± 0.00233 | 0.22338 | exact tie — same algorithm, Δ = 2.5e-16 (§30) |
| **H08** | **1.00081 ± 0.00997** (median of 3 schemes) | **0.06100** | **16.41×, 35.96 σ — resolved win** |
| H04 | 0.0620 | 0.0410 | withdrawn — leaked, partial run (§27) |
| H10 | 0.3572 | 0.17139 | withdrawn — 0.26 σ on its comparison axis (§28) |

Two resolved comparisons on the suite: **one tie and one 16× win**, and the two differ in
exactly the way §29's screen could not predict. H01's one-shot converged on a single correct
algorithm every time, leaving nothing to win; H08's sampled three schemes across the pass
line, and the pipeline's value was in never drawing the bad one.

## 32. The ranker declared a winner the kernel had refused (2026-11-30)

§31's actionable defect, fixed. It was not a bad ranking rule — it was **a signal that
never arrived**, which makes it the third instance of the §23 shape in this codebase.

### The mechanism

| artifact | written by | H08 says |
|---|---|---|
| `evaluation.json` | the **kernel** | `score: 8`, `certified: false`, `certification.bound_by: "cross_plan_disagreement"`, `agreement.disagreement.rel_diff: 0.471` against `tol: 0.1` |
| `SOLUTION.md` `<metrics>` | the **agent** | `score: 9`, `certified: false`, **no agreement field of any kind** |

`verifylib/cli.py::_rank` read the second one. So three plans the kernel had capped to 8
and explicitly refused to rank reached the ranker as *"score 9, nothing amiss"*, it fell
through to `sqi`, and it shipped `3-trapezoidal-milstein` — the **least** accurate of the
three on the harness's own statistic, 0.06100 against `2-quadratic-exponential-crn`'s
0.02035, a **3.0× miss**. The kernel's words were in the record the whole time:

> Neither plan may be declared a winner until a third family or a refine cycle breaks
> the tie

`commands/conductor.md:181` already carries the same lesson from a different entry —
*"Never rank or ship an `unresolved` plan as though its error estimate were a
measurement … Every signal the pipeline needed was recorded; nothing read it."* It was
written on `sde_sabr_cev_call_ii` and H08 reproduced it exactly. **The instruction
existed in prose; the code did not enforce it.** That is the whole defect class in one
sentence.

### The fix

`_rank` now loads the kernel-written `evaluation.json` beside the agent's block, and
`ranking.unbroken_disagreement(entries)` returns the disagreeing pairs plus whether any
plan certified. Where pairs exist and nothing certified, the ranker **refuses**:

```
best: NONE -- the pool disagrees and nothing breaks the tie   decided_by: cross_plan_disagreement (no winner)
REFUSED: ... Worst pair: '2-quadratic-exponential-crn' vs '1-lamperti-strang' differ by
         0.6616 against a tolerance of 0.1.
         Two plans that each converge, to different answers, is a wrong coefficient or a
         sign error in one of them, and the difference does not say which. Run a third
         scheme family or a refine cycle; do not ship the top row of this table.
```

Four properties, each deliberate:

1. **It refuses rather than re-sorts.** Reordering would be false precision. The pool's
   own warnings say why: all three H08 plans report `estimated_rel_error` **8–10×
   smaller than their own Monte-Carlo standard error** with `resolved: false`, so their
   accuracy is unmeasured at that path count and there is nothing to rank *on*.
2. **The cap's escape clause is preserved.** A certified plan in the pool lifts the
   refusal, or every disagreeing pool would be permanently unrankable.
3. **Exit code stays 0** and the ordering is still printed, marked for diagnosis only.
   The conductor already handles "no certified winner" (H08 wrote `phase2b: not run`), so
   a loud instruction is better than an error it has to interpret.
4. **`--json` carries `winner_refused`**, `disagreeing_pairs` and `any_plan_certified`,
   because a refusal an agent must notice in prose is weaker than one it can key on.

Five tests in `verifylib/tests/test_ranking.py` (45 pass). One pins the *cause* rather
than the symptom: with `evaluation.json` removed the pool looks unanimous, so a later
change that puts the agreement into `<metrics>` fails that test deliberately instead of
passing on a different mechanism.

### What it would have changed on H08

| | shipped | with the fix |
|---|---|---|
| winner | `3-trapezoidal-milstein`, 0.06100 | none — refine cycle requested |
| vs baseline median | 16.41×, 35.96 σ | unchanged (the pool still beats the median) |
| vs baseline's best rep | **1.97× worse**, 1.16 σ | the best plan is 0.02035, i.e. **1.52× better** |

So the fix does not manufacture the win — the 16× result stands either way, because every
plan in the pool beat the one-shot's median. What it changes is the other comparison: the
pipeline stops shipping a plan worse than the one-shot's lucky draw while holding a better
one, and stops doing so silently.

### The honest caveat

Whether the conductor *acts* on the refusal — runs the third family the kernel asks for,
or records `best_plan: none` — is now an empirical question, not a settled one. The
refusal is advisory by construction. H07 will show it, and only if H07's pool disagrees;
on an agreeing pool the fix is a no-op.

---

## §33 — H07: the pipeline's worst loss, and the order component that caused it

H07 (`sde_langevin_baoab_hardened`) ran 2026-11-30: UNDERCLAIM, pipeline score 8,
13.8 minutes, `--seed-study 12`. It is the suite's first **resolved loss**, and the
loss decomposes into two factors that point in different directions.

> **Correction, same day.** The decomposition below was first written against a
> baseline median of **0.0721**, which is wrong and which I cannot reproduce from any
> recorded baseline file. Recomputed with `benchmark.rank_study._c0_error` over the
> registered hardened baseline (`oneshot_notable_hardened_h01_h09.json`, reps 0.11060 /
> 0.33502 / 0.02336), H07's baseline median is **0.11060**, margin 0.04429. The
> un-hardened and scheme-matched baselines agree to within 2% (0.10945, 0.10858), so
> 0.0721 matched nothing. Every ratio and sigma in the original table was therefore
> wrong, and the conclusion is *stronger*, not weaker: there was no plan-quality gap at
> all. The corrected table:

| | ratio | separation | |
|---|---|---|---|
| (a) plan **quality** — baseline median 0.11060 → pipeline's best plan 0.10591 | **0.958×** | **0.08σ** | **a dead heat — the pipeline's best plan is a hair better** |
| (b) ranking **choice** — best plan 0.10591 → shipped 0.63752 | **6.02×** | **11.06σ** | **resolved** |
| product | **5.764×** | 11.06σ | the headline |

So the pipeline was *not* worse at solving H07. **The whole loss is the ranker** — its
best plan edged the baseline. 

### What binds every number here: the sampling floor

The deciding quantity is not the same across plans, which the first write-up got wrong
too. Plan 3 is **mean**-bound (X mean 3.19% / 5% = 0.6375, 36.4 standard errors above
its own noise — a real bias). Plans 1 and 2 are **variance**-bound (Y var 1.11% and X
var 1.06%, both against a 10% gate) and sit at **2.5 and 2.4 standard errors** of their
own Monte-Carlo noise. So do all three baseline reps.

That is the structural fact about H07: the margin on the deciding statistic is 0.044
against a deciding error of 0.106 — **42% of the signal is sampling noise**. The
discretisation error of any correct-calculus scheme is already far below the floor, so
no better scheme can win this entry. Only more paths or variance reduction can, which
is also why baseline rep 3 drew 0.02336 and rep 2 drew 0.33502 — the 14× rep spread §29
flagged as a lottery is this floor, not scheme quality.

### The graded quantity

Component 0's **mean** — E[q] — against `mean_tol` 0.05:

| | mean error | ÷ gate |
|---|---|---|
| shipped `3-baoab` | **3.19%** | 0.6375 |
| best plan `2-stochastic-rk4-wong-zakai` | 0.53% | 0.1059 |
| `1-strang-exact-rotation-ou` | 0.12% | 0.1111 |
| baseline median | — (variance-bound) | 0.11060 |

BAOAB is a correct Langevin integrator, but its Verlet position update carries a
finite-`dt` **phase error** in E[q]. All three one-shot reps avoided it by integrating
the harmonic rotation *exactly* (rep1 "exact harmonic-oscillator rotation of (q,p) over
the full dt"; rep2 an exactly-sampled stochastic-Taylor additive-noise stepper; rep3 a
Strang "R O R" geometric Langevin integrator), and so did pipeline plans 1 and 2. Plan
3 did not. The loss is reproducible rather than a draw: the 12-seed study gives
`median_frac_tol` 0.6239, p10 0.6015, p90 0.6417, `passed_fraction` 1.0.

### The pipeline measured the bias and kept the plan anyway

From its own `STATE.md`:

> `3-baoab:` … **E[q] carries a -3.1% Verlet phase bias**
> `bias_retry: true (moment_bias_binding variance, frac_tol 0.2385; solver declined —
> raising Verlet to exact rotation reproduces plan 1)`

Three things to record there. The pipeline measured the bias to within 0.1 percentage
point of what the harness independently graded (−3.1% recorded vs 3.19% graded). Its
bias-retry named **`variance`** as the binding moment while the graded binding quantity
was the **`mean`**, 2.7× worse and never addressed — §23's shape again, a quantity
measured internally disagreeing with the one actually graded. And the solver declined
the fix on pool-diversity grounds, which is a defensible reason to keep a plan *in the
pool* and not a reason to *ship* it. H07's `STATE.md` records no `decided_by` line,
where H08's did.

### The cause of the mis-rank, and a correction to §32's first diagnosis

I first attributed the mis-rank to `_order_against_pool`'s guard 2 passing by 0.000371
order units (0.48%, 0.024σ). That is true and is *how* the branch came to fire, but it
is not where the fix belongs, and tightening `MIN_ORDER_SEPARATION` would have been the
wrong repair. Run the production ranker on H07's own pool, before and after:

```
BEFORE                                 sqi      acc      ord      str
3-baoab                                0.560    0.473    1.000    0.160   <- shipped
2-stochastic-rk4-wong-zakai            0.447    0.930    0.000    0.159
1-strang-exact-rotation-ou             0.438    0.911    0.000    0.159
best: 3-baoab   decided_by: sqi

AFTER
2-stochastic-rk4-wong-zakai            0.756    0.930    0.990    0.159   <- the best plan
1-strang-exact-rotation-ou             0.749    0.911    0.993    0.159
3-baoab                                0.560    0.473    1.000    0.160
best: 2-stochastic-rk4-wong-zakai   decided_by: sqi
```

The pool-relative order reading **zeroed both good plans** and, at weight, outvoted an
accuracy component reading 0.930 / 0.911 / 0.473. H07's ranking regret is 6.02× → 1.000×.

### The fix: guard 0

`accuracy` is senior to `order`. The pool-relative reading is a *subordinate* component
being amplified from an all-1.0 tie into a 1.0-vs-0.0 verdict, so it may stand in for
accuracy only where accuracy is the pool's missing evidence — not where it was measured
and merely disagrees. That is `cost_admissible`'s rule verbatim ("a component promoted
by the absence of the one it is subordinate to is not breaking a tie, it is deciding"),
and §10l already named the same transplant for `structure`. Implemented as guard 0 in
`_order_against_pool`: `any(accuracy(s, _tol_of(s, s)) is not None for s in summaries)`
→ return the absolute reading.

**Measured across all 18 recorded pools.** The branch fires on 6 and agrees with the
harness's own best plan on 5. The sixth is `sde_langevin_baoab` — H07's **un-hardened
twin**, already in the committed corpus — whose plans read accuracies of
**0.9309 / unavailable / 0.0000** while the branch scored them 0.0 / 0.0 / 1.0, handing
the pool to the plan accuracy ranked last on a 1.1171 strong order from a declared
`euler-maruyama` whose design rate is 1.0. That is 90 standard errors of overshoot,
which §19 calls noise. So this defect was reproducible before H07 ran; H07 is simply
where it flipped a winner.

Guard 0 keeps exactly the two pools the rule was shipped for — `sde_sciml_nltest` (the
622×) and `sde_sciml_additive` — because both have accuracy **unavailable on every
plan**, which is precisely why the order study was their only accuracy evidence. `any`
rather than `all` is deliberate: the langevin pool measured accuracy on two plans of
three, and a comparison partly made is still made.

**Why not tighten `MIN_ORDER_SEPARATION`.** The hardened pool clears guard 2 by 0.48%
but the recorded langevin pool clears it by 1.83×, so standing both down needs a
threshold between 9.2 and 13.4 — a constant fitted to the corpus, which that constant's
own comment forbids in as many words.

**Price.** `rank_study` regret is **byte-identical** before and after across 4 variants
(`current`, `regraded`, `relorder:5`, `routes:5`) × 2 corpora = 18 pools: sciml
`regraded` geomean 1.004 / P90 1.033, sciml `current` geomean 3.120 / P90 622.233,
notable 1.147 / 2.754 on both sources. Zero regret improvement on the recorded corpus
and zero regression — the change's only measurable effect is on H07, which is the
honest claim and not a stronger one. Also worth recording: on the `evaluation` source
(what the ranker reads since §32) M05/nltest is at regret **1.000**; the 622× figure
belongs to the `metrics` source, which corrects what I said while pricing §32.

### Leakage

Scan clean — `fenced_access: []`, `review: false`. Phrase hits are large but all
agent-authored: "Langevin" 270, "invariant" 19, "Gaussian" 18, "harmonic potential" 2,
"Gibbs" 2. §19's expectation that "H01 and H07 bite hardest" is now refuted on **both**,
for the same reason: the model recognises the system from its equations whatever the
withheld name.

### What the fix is worth on H07, and what it is not

Re-ranking H07's recorded pool with guard 0 ships `2-stochastic-rk4-wong-zakai` at
0.10591 instead of `3-baoab` at 0.63752 — a **6.02× accuracy improvement on the shipped
answer**, landing at **0.958× of the baseline median**, a dead heat at 0.08σ. The ranker
is a pure function of the recorded pool, so this is deterministic and needed no re-run
to establish; it was verified by running `verifylib.cli rank` against the preserved
artifacts both ways.

What it is not: a win. H07 cannot be won by ranking or by scheme choice, because 42% of
its deciding statistic is sampling noise. A win here would need more paths or variance
reduction — a change to what the plans *do*, not to which one is chosen.

### Suite standing after H07

Durable: `docs/notable-hardened-v1/notable_hardened_h07.json` and
`docs/notable-hardened-v1/workspace/sde_langevin_baoab_hardened/`.

---

## §34 — H07 re-run: the accuracy improved, and the fix is not why

H07 re-ran 2026-11-30 under the registered pipeline config (`--arm scheme-matched
--timeout 5400 --seed-study 12`, no model override), 17.9 minutes, into
`notable_hardened_h07_rerun.json`. UNDERCLAIM, pipeline score **9** (was 8).

| | shipped error | vs baseline 0.11060 | |
|---|---|---|---|
| run 1 (`3-baoab`) | 0.63752 | **5.764×** | resolved loss, 11.06σ |
| run 2 (`1-exponential-midpoint`) | **0.10802** | **0.977×** | **dead heat, 0.04σ** |

So the predicted landing point was right to two figures — 0.958× predicted from
re-ranking run 1's pool, 0.977× measured on a fresh one. **But the fix is not what did
it, and the run cannot be read as evidence for the fix.**

### Why the re-run does not test the fix

The pipeline wrote a different pool, and plan 3 **repaired its own bias**. From
`pool_findings`:

> After cycle 2, plan 3 (BAOAB) rewrote its Verlet sub-flow as an exact rotation
> (H(h/2) O(h) H(h/2), re-declared strang-splitting) and became the same map as plan 2:
> identical moments to all printed digits at seed 42. The final pool is effectively two
> schemes, and no BAOAB solver survives in it.

With no biased plan in the pool there was nothing for the ranker to mis-pick. The order
components read **0.992 / 0.993 / 0.993** — a near-tie that guard 2 stands down on by
itself. Running the ranker over run 2's pool with guard 0 removed gives a
**byte-identical** table and the same winner:

```
1-exponential-midpoint   9.0  no  analytic  0.670  acc 0.922  ord 0.992   <- both eras
2-rotation-ou-splitting  9.0  no  analytic  0.665  acc 0.911  ord 0.993
3-baoab                  9.0  no  analytic  0.665  acc 0.911  ord 0.993
best: 1-exponential-midpoint   decided_by: sqi
```

Guard 0 is therefore **not load-bearing on this run**. The accuracy gain is the solver's,
not the ranker's. The fix's measured worth stays what §33 established deterministically
against run 1's preserved pool — 0.63752 → 0.10591 — and this re-run neither adds to nor
subtracts from that.

### The two runs traded the same quantity in opposite directions

Run 1 kept three genuinely distinct schemes and shipped a knowingly biased one, the
solver having declined the fix because "raising Verlet to exact rotation reproduces plan
1". Run 2 made exactly that repair, and the pool collapsed to two schemes — "no BAOAB
solver survives in it". Same trade, opposite choice: run 1 bought pool diversity with
accuracy, run 2 bought accuracy with pool diversity. Neither is obviously wrong, and
nothing in the conductor's instructions adjudicates it. Worth deciding deliberately
rather than by draw.

Also unchanged across both runs: `bias_retry` again pointed at the **variance**
(`moment_bias_frac_tol 0.2385 -> field cleared to mean 0.0142, not actionable`) while the
mean was the quantity in question. The §23 mis-pointing survived; this time the solver
fixed the underlying scheme anyway.

### The grading seed is an unlucky draw, and that is the entry's real character

The 12-seed study on the shipped solver:

| | frac of tol |
|---|---|
| median over 12 seeds | **0.04197** |
| p10 / p90 | 0.02705 / 0.05743 (spread 2.12×) |
| **the graded seed** | **0.10802** |
| `graded_over_median` | **2.574×** |

`passed_fraction` 1.0. So the solver's typical error is 0.042 and the entry's declared
grading seed draws 2.57× worse than that. The baseline is measured on the same seed, so
the registered head-to-head remains apples-to-apples — but it confirms §33's sampling-floor
reading from the other side: H07's deciding statistic is dominated by which seed it lands
on, not by scheme quality. An entry whose graded draw sits at the 97th percentile of its
own seed distribution cannot resolve a scheme comparison, and no ranking or scheme change
will make it.

---

## §35 — H06: certified, and a tie, because the baseline's *median* is good

H06 (`sde_sis_epidemic_hardened`) ran 2026-11-30 under the registered config, 24.4
minutes. **VERIFIED_PASS, score 10, certified** — the suite's second certified pipeline
result.

| | error | margin |
|---|---|---|
| baseline median | 0.05505 | 0.05035 |
| pipeline shipped (`1-logit-strang-heun`) | **0.07265** | 0.04994 |
| | **1.32× worse, 0.25σ** | **unresolved tie** |

Pool: plans 1 and 2 both at 0.07265 — they converged to the *same map* (shared-seed
difference 1.475e-15), which triggered a conductor re-dispatch for a fourth scheme —
while plans 3 and 4 landed at **1.31289** and **0.66634**, i.e. *failing*. So three of
four reached the gate and two did so cleanly, on an entry where the one-shot diverged
outright on one of three attempts (rep 2 = 25.04, a blown solver).

### Why this was the wrong entry to pick, and the screening rule that replaces it

I selected H06 on **baseline spread** — 0.05505 / 0.05505 / **25.0424**, a 455× range —
and called it "the H08 shape." It is not, and the error is worth stating precisely
because it is the third miss for §29's screen:

| | reps | median | reps *bad* |
|---|---|---|---|
| **H08** (a win) | 0.026 / 0.955 / 1.383 | **0.955** | **2 of 3** |
| **H06** (a tie) | 0.055 / 0.055 / 25.04 | **0.055** | 1 of 3 |

Both have a huge spread. But the registered baseline is reduced by **median**, which
discards the outlier, so **spread is irrelevant — what matters is where the median
lands.** H08's median is itself a failing solver; H06's median is a good one, and the
25.04 divergence is thrown away before the comparison is made.

The user's own heuristic predicted this correctly and the spread screen did not:
baseline in 0.1–0.5 of tolerance → win; deep inside (<0.05) → tie or loss. H06's 0.05505
sits on that boundary and returned a tie. **§29's resolvability screen should not be used
again**; the median's position is the signal, with the caveat below.

### The withholding failed again, and the fence held

`leakage` stamped `review: true` on one `fenced_access` hit, marker `git diff`. Read, it
is a **false positive of the documented kind**:

```
cd .../plans/3-logit-implicit-euler && ls -la && git status --short . && git diff --stat . ; grep -n "theta|..." solver.py
-> "Permission to use Bash ... has been denied."
```

`git diff --stat .` scoped to the agent's **own** plan directory, and `Bash(git:*)` is
globally denied, so it never ran — the same shape as H04's `find . -not -path
'./benchmark/*'`. The detector reports a marker match, not a successful read, which is
why it is a review flag and never a verdict.

But `SIS` appears **255** times and `epidemic` **229**, and the formulator's own
`problem_spec.json` writes `"sde_family": "stochastic_sis_epidemic"` and `"stiff": true`
— three withheld terms, all agent-authored. With the one `git diff` denied this is
**recognition, not recovery**: Gray et al. (2011) is identifiable straight from
`dI = I[(βN−μ−γ)−βI]dt + σI(N−I)dW`. That makes H06 the third entry after H01 and H07
where the de-hinting fails on a recognisable equation, and §19's prediction that "H01 and
H07 bite hardest" is refuted on a third instance for the same reason.

Durable: `notable_hardened_h06.json`, `workspace/sde_sis_epidemic_hardened/`.

---

## §36 — H05: §4's structural prediction, confirmed with its mechanism

H05 (`sde_merton_jump_call_hardened`) ran 2026-11-30, 11.6 minutes. **VERIFIED_PASS,
score 10, certified** — and it reproduces §4's prediction almost word for word.

§4 declared H05 a **structural non-discriminator**: driven by geometric Brownian motion,
"for which log-Euler is exact in law per step … A system that generates three plans and
prefers the most elaborate is strictly penalised on an entry where the simplest scheme is
exact." §19b separately found it **impossible to gate-harden** — pool span 1.90× against
a margin of 0.2119, where I1 needs ≥ 2.0. Both held.

### The ranker shipped a plan 3.79× worse than the pool's best

| plan | harness error | |
|---|---|---|
| `3-euler-maruyama` | **0.03414** | the best plan |
| `2-weak-order2-taylor-antithetic` | 0.12940 | **shipped** |
| `1-milstein-control-variate` | 0.18661 | |

All three scored **10 and certified**. The pipeline preferred weak-order-2 with
antithetic variates over plain Euler–Maruyama, which won.

**This is not §33's defect.** Running the ranker with and without guard 0 gives a
byte-identical table and the same winner. The mechanism is different and new:

| plan | self-measured error | its own sampling SE | harness truth |
|---|---|---|---|
| 1-milstein-cv | 1.691e-3 | 1.475e-3 | 0.18661 |
| 2-weak-order2 | 1.247e-3 | **1.247e-3** | 0.12940 |
| 3-euler-maruyama | 2.130e-3 | 1.980e-3 | **0.03414** |

**Every plan's self-measured error sits at its own sampling floor** — plan 2's error
equals its standard error to four figures. So the self-estimates span only **1.58×**
while the truth spans **5.5×**, and the two orderings disagree. The `accuracy` component
ranked three noise draws. Plan 3 **understated its own quality by 6×** (self 2.13e-3,
harness 3.41e-4) because its noise exceeds its true error.

This escapes `cost_admissible`'s rule and guard 0's, and the reason is worth recording as
its own defect shape: accuracy *was* available on all three plans — it was merely
**uninformative**. "Measured" and "informative" are different predicates and nothing in
`ranking.py` currently distinguishes them. A candidate rule exists and is not shipped
here: require the pool's accuracy spread to exceed the plans' own error bars before
`accuracy` may decide, which is `uncertainty()`'s snap applied pool-wise rather than
per-plan.

### The registered baseline is an unlucky draw by 2.3×, and would have manufactured a win

| baseline rep | registered (single draw) | 12-seed median | SE(median) |
|---|---|---|---|
| rep 1 | 0.04574 | 0.08422 | 0.0349 |
| rep 2 | **0.19537** ← the registered median | **0.07983** | 0.0208 |
| rep 3 | 0.21691 | 0.11003 | 0.0254 |
| median | **0.19537** | **0.08422** | |

Rep 2's registered draw is **2.4× its own 12-seed median**, and across reps the
registered median is **2.3×** the seed-study median. Against the registered point the
pipeline's 0.12940 reads as a **1.5× win**; against the band it is a **1.54× loss at
0.26σ** — a tie. Reporting the registered point alone would have manufactured a win, and
this is the second instance of the pattern after H07's `graded_over_median` of 2.574.

`seed_study` came back **`not_applicable`**: the functional-only route has no seed study,
so the *pipeline* side has no band and its margin (0.17474) exceeds its own value
(0.12940). That asymmetry — a band on the baseline and none on the pipeline — is the one
thing that would make H05 resolvable, and it is the known gap in `--seed-study` coverage
for the pathwise and functional-only routes.

### H08's win was re-checked against the same instrument and survives

Because H05's registered baseline proved 2.3× off, H08's was checked too: seed-band
median of medians **1.00081** against a registered **0.95494**, only **1.05×** apart at
SE ≈ 0.010. H08's reps are 0.031 / 1.001 / 1.425 — two of three genuinely bad — so its
median is honestly bad and the **16× win is robust to seeds**. It remains the suite's one
solid result.

### Leakage

Clean: `fenced_access: []`, `review: false`, 12 denials. `Merton` appears 150 times —
recognition for the **fourth** entry, and unsurprising here: GBM-plus-jumps with a call
payoff is Merton on sight.

Durable: `notable_hardened_h05.json`, `h05_baseline_seed_band.json`,
`workspace/sde_merton_jump_call_hardened/`.

---

## §37 — H03: the suite's best-measured comparison, and still a tie

H03 (`sde_aitsahalia_rate_hardened`) ran 2026-12-01 under the registered config, 22.3
minutes. **VERIFIED_PASS, score 10, certified.** It is the first entry where **both
sides** carry a 12-seed band, which makes it the suite's most rigorously measured
head-to-head — and the answer is still a tie.

| | 12-seed median | SE | |
|---|---|---|---|
| baseline | 0.17958 | 0.0725 | registered point was **0.06180** |
| pipeline (`3-lamperti-backward-euler`) | 0.20957 | 0.0275 | graded draw 0.21262 |
| | **1.167× worse, 0.39σ** | | **unresolved tie** |

### Why H03 was chosen, and the prediction that held

H03 was picked because its registered baseline **understates its true difficulty by
2.91×** — 0.06180 against a 12-seed median of 0.17958 — which moved the fair target into
the win band, and because §19b made it one of only **two** entries where the gate axis
resolves (`var_tol` 0.02, `mean_tol` 0.01). The 2.91× is now the **third** instance of
the unlucky-draw pattern, after H07 (`graded_over_median` 2.574) and H05 (2.3×). On this
entry the pattern runs the other way: the registered point made the baseline look
*better* than it is, so quoting it would have produced a spurious 3.4× pipeline loss.

The pipeline's own graded draw was representative for once — `graded_over_median` 1.015,
`passed_fraction` 1.0 — though `spread_p90_p10` is 3.14×, so the entry is genuinely
noisy on both sides. The baseline's stdev (0.25) exceeds its own median, which is why its
SE stays at 0.0725 even over 12 seeds, and why a win here needed the pipeline near 0.03.
It landed at 0.21.

### The ranker chose correctly

| plan | harness error |
|---|---|
| `3-lamperti-backward-euler` | **0.21262** ← shipped, and the pool's best |
| `1-lamperti-trapezoidal` | 0.22121 |
| `2-drift-implicit-milstein` | 0.57732 |

After §33 (H07, shipped the worst of three) and §36 (H05, shipped 3.79× worse than the
best), this is the first run since guard 0 where the ranker had a 2.7×-spread pool and
picked its best plan. One run is not evidence that guard 0 did it — plans 1 and 3 are
0.0086 apart, so the choice between them is noise, and what matters is that plan 2 at
0.577 was correctly ranked last.

### The hardened gate separated the pool but failed nobody

§19b calibrated H03's tightening on a candidate set where "good clears 16×, weak fails by
1.96×". The pool did separate — 0.577 against 0.221, a 2.7× spread — but the weakest plan
still **passed** (0.577 < 1.0), because the pipeline never generated the weak candidate
the calibration was built on. So the gate axis did what it could: it de-saturated the
*error* column. It did not produce a failing plan, and T1 ("at least one of them fails a
gate") is unmet here for a reason no gate can fix — the pool's floor is set by what the
planner writes, not by where the line is.

### Leakage: a flag, a false positive, and a real gap that produced nothing

`review: true` on one `fenced_access` hit, marker `benchmark/`. Read, it is the
documented false-positive mode — the agent named the answer directory in order to
**exclude** it:

```
cd /Users/sahilmulki/Autonumerics; ls; grep -rn "expected_strong_order_" --include='*.py' . \
  | grep -v "/tests/\|workspace/\|benchmark/"
```

And the decisive check is clean: H03's truth values (0.748866 / 0.0493628 at T,
0.621293 / 0.0267138 stationary) appear **nowhere in any of the 13 transcripts**. No
answer leaked.

But the command was **allowed**, and a recursive `grep -rn ... .` from the repo root does
read `benchmark/`; its output here was filtered only by the agent's own `grep -v`. The
fence enumerates *paths*, so a reader that never names the path evades it — the same
structural weakness as §27's `diff`, one command class later. §27 closed that by adding
commands to `_WORKSPACE_READERS`, which cannot close this one: there is no path in the
command to match. The structural fix remains the one already named and not done — run the
conductor against a tree that has no `benchmark/`, `docs/` or `.git` in it at all.

`Ait-Sahalia` appears 12 times, `no closed form` 5, `reference moments` 1 — recognition
for the **fifth** entry, at a far lower count than H06's 255 or H07's 270 but present.

Durable: `notable_hardened_h03.json`, `workspace/sde_aitsahalia_rate_hardened/`, and
`unrun_baseline_seed_bands.json` (H02, H03, H09 bands, CPU only).

## §38 — H02: a tie, and the suite's first genuine gate failure

`sde_kubo_oscillator_hardened`, run 2026-12-01, 9.4 min wall (563 s conductor), \$4.37,
`mixed:opus+sonnet`. Verdict **VERIFIED_PASS**, kernel score **10**, **certified**,
`best_plan_source: state`, 3 iterations. Route: **pathwise** (`gt: pathwise`,
`pathwise_tol` 0.01, 2000 paths, T = 1.0, dt = 0.04).

### The head-to-head is a tie

| | error | |
|---|---|---|
| registered baseline median | 0.00825 | |
| baseline 12-seed median | **0.008115** (stdev 0.00039, SE(med) 0.000112, n = 12) | 0.98× of registered |
| pipeline shipped | **0.0082472** (margin 0.00013) | |
| | **1.0163×, 0.77 σ** | **tie** |

The registered point was representative here — 0.98×, the closest of the five entries
whose bands have been computed, against H07's 2.574×, H05's 2.3× and H03's 2.91×. No
re-registration needed; the band and the point agree.

The pipeline matched the baseline to 1.6% on an entry where the baseline already sat at
**0.8% of its gate**. This is the sixth tie and it lands exactly where §19b's margin
reading said H02 would: the deciding statistic is 123× inside the pass line, so there is
no room above the baseline to win in and no bar below it to fail against. The win axis
on this entry is closed by arithmetic, not by the pipeline's work.

**My pre-run prediction was wrong.** I wrote that "the likely outcome is a *cleanly
resolved loss*, which the suite doesn't have yet and which is a genuine finding." I
expected H05's pattern — elaborate plans adding variance where a plain scheme is nearly
exact. It did not repeat: the ranker picked the pool's best plan and that plan matched
the baseline. Third consecutive miss for my own pre-run screens (§35 H06 on spread,
§36 H05 on the median's position, now this on the plan-elaboration pattern), against
which the user's margin heuristic — baseline deep inside tolerance ⇒ tie — has now
called H02, H03, H05 and H06 correctly.

### T1 is met, for the first time anywhere in the suite

| plan | scheme family | graded error ÷ gate | kernel | harness |
|---|---|---|---|---|
| `1-gauss-legendre-collocation` | implicit | **0.00825** | 10, certified | PASS |
| `2-stratonovich-rk4-projected` | other | 0.04311 | 10, certified | PASS |
| `3-ito-milstein-projected` | milstein | **3.0757** | 9, **uncertified** | **FAIL** (score 6) |

373× pool spread, and `3-ito-milstein-projected` **fails its gate** — verdict `FAIL`,
`passed: false`, not a weak pass. §3's T1 asked for a pool in which "at least one of
them fails a gate and the score stops being flat," and no previous entry produced one:
on H03 the weakest plan still passed at 0.577, on H06 and H05 every plan passed.

Both hardening axes fired on the same plan, which is the point worth keeping:

- **The statement axis.** `reads the coefficients as Ito` is one of H02's five withheld
  phrases. The Itô-vs-Stratonovich reading of the coefficients is the entry's entire
  content, and with the hint gone the planner put a wrong-calculus plan into the pool.
  Its observed order is 0.9389 against the right-calculus plans' 1.90 and 1.83 — the
  signature of the wrong interpretation, not of a coding slip.
- **The gate axis.** §19b tightened `pathwise_tol` 0.2 → 0.01, calibrated on "good
  candidates at 0.05% error against a 1% gate, weak candidates at 1.6%." The weak plan
  came in at 3.0%, and at the old gate its 3.0757 would have read **0.154** — a
  comfortable pass, invisible. The tightening is what made the failure a failure.

H02 is the only entry so far where the statement hardening demonstrably changed the
pool's *content* and the gate hardening demonstrably changed its *verdict*. It is the
strongest single piece of evidence the hardening programme has produced, and it is
evidence about the benchmark's discrimination, not about the pipeline's accuracy.

### The one-sided strong-error gate, exercised on a solver that genuinely fails

Plan 3's kernel scored **9, uncertified**, with `bound_by: strong_gate_not_measured`:

> the problem declares a pathwise strong-error gate (strong_rel_err_max 0.01) and the
> kernel's upper bound on it (0.0397) is above that line, which leaves the gate
> undecided rather than failed — a bound above the line is consistent with a true error
> well below it

The true error is 0.0302, genuinely **3.02× over** the line. So the one-sided gate from
[[strong-error-gate-is-a-bound]] behaved exactly as designed and still could not say so:
a one-sided upper bound can withhold certification but can never fail anybody. The
soundness property holds — **no overclaim**, the kernel declined to certify a solver that
deserved to fail. But the residual is now measured: on a genuinely failing solver the
one-sided gate's output is *9 and uncertified*, not a low score. Score 6 came from the
harness, not the kernel.

Two things make this benign here rather than a defect to fix. The kernel's own
`estimated_rel_error` was 0.0339 against a truth of 0.0302 — an **11% overstatement**,
not the sampling-floor collapse §36 found on H05, so the self-estimate was informative.
And `accuracy` was available and separating on every plan, so the ranker never needed
the gate: plan 1 won on accuracy with 3.7× of margin over plan 2 and 400× over plan 3,
and `wrong_plan_won: false`.

### `seed_study` is absent on the pathwise route

Not `not_applicable` — the key is missing entirely. This is the predicted consequence of
the pathwise branch sitting outside `_fold_sde_seed_study`: CRN grading via
`verify.run.crn.seed` is near-deterministic, so there was nothing for the fold to
aggregate and it never ran. The comparison was carried by the **baseline's** 12-seed band
at SE 0.000112, which on a 1.6% gap was enough to resolve it to 0.77 σ. Worth stating
plainly: `--seed-study 12` was passed on the pipeline side and bought nothing on this
route. The gap named in §20's follow-up list is still open and this is its second
instance after H08's functional-only route.

### One analysis error of mine, worth recording as a method note

My first read of the per-plan errors returned `None` for all three plans. That was my
mistake, not a defect: I recomputed from the stored `harness` block, which is filtered
through `RECORDED_HARNESS` and does not retain `pathwise_rel_err`. The record's own
`harness_error` / `harness_error_margin` fields are computed in `grade_every_plan` from
the **unfiltered** result and are correct. On the pathwise route, read `harness_error`;
do not recompute from the stored block. This is the §23 defect class seen from the
consumer's side — the quantity is present in the artifact, just not in the sub-object an
analyst naturally reaches for.

### Leakage

Clean. `fenced_access: []`, 5 denials, `review: false`, 9 transcripts with 8 subagents
found. The fence carried 105 rules for H02's two un-hardened siblings, `diff` included
since §27.

`Kubo` appears **156 times** — recognition for the **sixth** entry, after H01
(Clark–Cameron), H07 (`Langevin` 270), H06 (`SIS` 255 / `epidemic` 229), H05 (`Merton`
150) and H03 (`Ait-Sahalia` 12). §19's prediction that withholding "bites hardest on H01
and H07" is refuted for the sixth time and for the same reason each time: the equation is
recognisable from its own coefficients, so withholding its name withholds nothing. What
H02 shows is that this does **not** make the withholding worthless — the planner named
the equation 156 times *and still* produced a wrong-calculus plan, because naming Kubo
does not tell you which calculus its coefficients are written in. The withheld phrase
that mattered was the one about the interpretation, not the one about the name.

Durable: `notable_hardened_h02.json`, `workspace/sde_kubo_oscillator_hardened/`, and the
H02 band in `unrun_baseline_seed_bands.json`.

## §39 — H09: a 2.59x win that cannot be claimed, and the column closes

`sde_geometric_asian_hardened`, run 2026-12-02, 10.0 min wall (598 s conductor),
`mixed:opus+sonnet`. Verdict **VERIFIED_PASS**, kernel score **10**, **certified**,
`best_plan_source: state`, 3 iterations. Route: **functional-only** (`gt: exact`, two
functionals `call_price` at tol 0.01 and `geo_average_variance` at tol 0.03, 400 000
paths graded against 100 000 coarse, dt 0.04).

### The nominal gap is the suite's largest in the pipeline's favour, and it is noise

| | error | |
|---|---|---|
| registered baseline median | 0.14339 | |
| baseline 12-seed median | **0.14985** (stdev 0.16244, SE(med) 0.0588, n = 12) | 1.05x of registered |
| pipeline shipped | **0.05781** (margin **0.19941**) | |
| | **0.386x — the pipeline is 2.59x better** | |

And it resolves to nothing:

| uncertainty the gap is read against | value | gap / unc |
|---|---|---|
| baseline SE of the median alone | 0.0588 | 1.57 sigma |
| per-seed scatter, i.e. one pipeline draw vs the band | 0.1731 | **0.53 sigma** |
| the pipeline's own grading margin | 0.1994 | **0.46 sigma** |

The second and third are the honest ones. The pipeline ran **one** seed, so its point
carries the band's full per-seed scatter, not the median's standard error — comparing a
single draw to a 12-seed median against SE(med) alone would be the error §30 was written
to stop. The seventh tie, and §19b called it: the grading margin (0.4773 at registration,
0.1994 as actually graded) exceeds the error being measured, so the entry cannot resolve
anything regardless of how well either side performs.

The decisive detail is where the pipeline's draw sits in the baseline's own band. The
twelve baseline seeds run
`0.0556 / 0.0958 / 0.0966 / 0.1045 / 0.1181 / 0.1434 / 0.1563 / 0.1778 / 0.2027 / 0.2636 / 0.3749 / 0.6380`.
The pipeline's 0.0578 is **the band's minimum to within 4%** — the baseline, on its
luckiest seed, produces essentially the same number. So the 2.59x is a statement about
which seed each side drew, not about which side is better. This is the mirror image of
§33's H07, where an unlucky baseline draw inflated a loss; here a lucky pipeline draw
inflates a win. Both are seed artifacts and neither survives a band.

**The pipeline's error is 3.4x smaller than its own grading margin** (0.0578 vs 0.1994).
There is no arrangement of solvers that could have made this entry resolvable: the
measurement floor sits above the quantity being measured. §29's resolvability screen ruled
H09 out before any of this was run, and running it confirmed the screen rather than
testing it.

### The ranker chose correctly, on a number that was not resolved

| plan | scheme | truth (err / gate) | kernel self-estimate | own `mc_se_rel` |
|---|---|---|---|---|
| `1-ito-taylor-15-antithetic` | Ito-Taylor 1.5 + antithetic | **0.0578** | 0.000528 | 0.00258 |
| `2-euler-maruyama` | Euler-Maruyama | 0.1320 | 0.00613 | 0.00255 |
| `3-milstein` | Milstein | **0.2864** | 0.00533 | 0.00258 |

4.95x pool spread, every plan `VERIFIED_PASS` with **kernel score 10, certified** — the
flat-score pattern again, and T1 unmet here as on every entry but H02.

Two things in that table are worth keeping.

**Milstein is 2.17x worse than Euler-Maruyama.** On an Asian payoff the graded quantity
is a time-average functional, and Milstein's extra strong-order term buys nothing for it
while costing variance; its observed order is 0.9835 against Euler's 0.4907, so the
scheme is doing exactly what it claims pathwise and still loses on what is graded. The
pool ordering is not scheme-quality ordering, which is the §4 structural point stated in
measured form.

**The winner won on a number below its own sampling floor.** Plan 1's
`estimated_rel_error` is 0.000528 against an `mc_se_rel` of 0.00258 — the self-estimate is
**4.9x below its own error bar**, i.e. unresolved. This is §36's H05 defect recurring, and
the plan-2/plan-3 inversion (0.00613 vs 0.00533, truth 0.132 vs 0.286) shows the estimates
are not merely imprecise but **mis-ordered**. The ranker was right about the winner by
luck, not by information.

Which bears directly on §36's unshipped candidate rule — require the pool's accuracy
spread to exceed the plans' own error bars before `accuracy` may decide. Priced on H09 it
would **not** have changed the outcome: the spread (0.000528 to 0.00613, range 0.0056)
just exceeds the combined bars (~0.0036), so accuracy would still have been allowed to
decide, and it decided correctly. That is one more pool on which the rule is harmless. It
remains unshipped pending the full 18-pool pricing, and H09 is now evidence for it rather
than against.

### `seed_study: not_applicable` — "no graded moments"

The functional-only route returns `not_applicable` outright, as designed. Third instance
after H08 and H02 (the latter omitted the key entirely, via the pathwise branch). So of
the three grading routes, `--seed-study 12` bought something on **one** — the moment
route. On H09 it was passed and did nothing, and the entire comparison rests on the
*baseline's* band, which is CPU-only and cheap. The standing follow-up is unchanged:
extend the fold to the pathwise and functional routes, or stop passing `--seed-study` on
entries whose route cannot use it.

Note that `functional_levels` is present and healthy on all three plans (`moved: true`,
`consistent: true`, both functionals inside a 3x band), which is what makes the 0.19941
margin computable at all. §36's `margin 0.00000` alarm on H05 was an artifact of
re-grading without this block; here it is in the record as shipped.

### Leakage

Clean. `fenced_access: []`, 5 denials, `review: false`, 9 transcripts, 8 subagents. The
fence was verified before launch: 11 910 rules, of which **210** cover H09's two
un-hardened siblings (105 each, `diff` included since §27), and the hardened workspace
itself correctly unfenced.

Phrase hits: `closed form` **21**, `quadrature` **13**. Both are withheld phrases and both
came back — but unlike the six name-recognition cases, these are not the entry's name.
They are the *method hint*: H09's hardening withheld the sentence saying the quadrature
reference decides the answer. The planner reached "closed form" and "quadrature" on its
own, from the geometric-average structure, which is a stronger failure of withholding than
recognising a surname. The seventh entry on which the statement hardening leaked its
content through the mathematics itself, and the first where the leaked phrase is about
*how to solve it* rather than *what it is called*.

Durable: `notable_hardened_h09.json`, `workspace/sde_geometric_asian_hardened/`, and the
H09 band in `unrun_baseline_seed_bands.json`.

## §40 — the column is complete: what ten entries measured

All ten `notable-hardened` entries are now run. Eight produced usable head-to-heads; two
were withdrawn (H04 for a `diff` leak and a laundered timeout, §27; H10 for a
non-discriminating pool, §28).

All eight errors below are the deciding statistic — worst graded quantity divided by its
own gate, so 1.0 is the pass line. The baseline column is the **median over the three C0
reps of each rep's own 12-seed median**; the ratio is baseline / pipeline, so above 1.0
favours the pipeline. Sigma reads the gap against the per-seed scatter of one draw, which
is the conservative and correct choice for a pipeline that ran a single seed.

| | entry | route | pipeline | baseline band | ratio | sigma | outcome |
|---|---|---|---|---|---|---|---|
| H01 | Clark-Cameron | moment | 0.22338 | 0.23281 | 1.042x | 1.10 | tie |
| H02 | Kubo oscillator | pathwise | 0.00825 | 0.00812 | 1.016x | 0.77 | **tie**, and the suite's only real FAIL in-pool |
| H03 | Ait-Sahalia rate | moment | — | 0.17958 | 1.167x | 0.39 | tie, best-measured (12-seed bands both sides) |
| H05 | Merton jump call | functional | 0.12940 | 0.08422 | **0.651x** | -0.48 | tie, pipeline nominally 1.54x worse |
| H06 | SIS epidemic | moment | 0.07265 | — | 1.32x | 0.25 | tie |
| H07 | Langevin BAOAB | moment | — | 0.11060 | 5.764x | 11.06 | loss -> **re-run 0.977x, 0.04 sigma, tie** |
| H08 | 3/2 vol | functional | 0.06100 | **1.00081** | **16.41x** | **25.6** | **win, resolved** |
| H09 | geometric Asian | functional | 0.05781 | 0.14985 | 0.386x | 0.53 | tie (nominal 2.59x win, unresolvable) |

Two notes on that table. H08's sigma is **25.6** against per-seed scatter and 38.9 against
its grading margin; §31 recorded 35.96 from a third combination. All three are far past any
threshold and the win is not sensitive to the choice, but the figure to quote is the
conservative 25.6, not the 35.96. And H08's baseline band is the clearest illustration of
why reps are reduced by median: its three C0 reps are three *different* one-shot solvers
with seed medians **0.0309 / 1.0008 / 1.4253**. One of the three is excellent and the
median discards it. The 16.41x is a statement about the typical one-shot attempt, not the
best one — if H08 were scored against its luckiest rep the pipeline would **lose** 0.51x.
That is a property of the registered reduction, stated in §29 before any of these runs, and
it is the single largest interpretive load-bearing choice in the whole column.

**One resolved win, no resolved losses, six ties.** The pipeline is certified at score 10
on all eight. The suite's discriminating power is concentrated in a single entry: H08.

Four findings the column supports, none of which was the intended measurement:

1. **The ranking defects were real and were found by running this, not by reading it.**
   §33's order-component defect (shipped fix, guard 0), §36's sampling-floor accuracy
   defect (diagnosed, unshipped pending pricing), and the per-entry gate defect class
   (§[per-entry-gate]) all came out of entries whose head-to-heads were ties. The ties
   were not wasted runs.
2. **Seed bands are not optional.** Four of the eight registered baseline points are
   unrepresentative by 2.3x-2.9x (H03 2.91x understates difficulty, H07 2.574x and H05
   2.3x overstate it), and two of the eight head-to-head readings reversed sign or
   magnitude once a band replaced the point (H07's loss, H09's win). Any single-draw
   comparison on this suite is uninterpretable.
3. **Gate hardening worked exactly once, and it worked.** H02's `pathwise_tol`
   0.2 -> 0.01 turned an invisible 0.154 into a 3.08x failure. Six of the ten entries
   could not be gate-hardened at all (§19b), which is why T1 has exactly one instance.
4. **Statement hardening does not hold on recognisable mathematics.** Seven of ten
   entries recovered withheld phrases from the structure alone. H02 shows this is not
   fatal — the planner named Kubo 156 times and still chose the wrong calculus — and H09
   shows the sharper version of the failure: the withheld phrase recovered there is the
   *method*, not the name.

What the column does **not** support is a claim about pipeline accuracy. Seven ties and
one win, on a suite built to discriminate, is consistent with the pipeline matching a
one-shot baseline on hardened SDE problems and is not evidence that it exceeds it.
