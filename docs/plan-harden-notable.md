# Hardening the Notable Suite

**Status:** drafted 2026-11-26. **Stage 0 run 2026-11-27 (§12h). Stage 1 stopped before its
first model call (§13). Stage 2 had no input left to select on, so §14 answers the two
questions it existed to ask, free. §13 and §14 supersede parts of §11 and §12 and are the
sections to read first. Nothing in §5 or §6 started, no problem touched, and §§12-14 cost
no model calls at all.**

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
  has not touched the thing that produces ties. N08 is the proof that this is worth
  targeting: it is the only entry where the one-shot fails the harness outright
  (`verified_score 8`, all three reps), and it is the suite's second-largest win.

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
5. **Calibrate `crn.strong_error` so it can gate** -- deliverable (B). It runs 2.1x to 4.2x
   high with a bias that grows as the fitted order falls. **Blocks N01 hardening**, whose
   whole ranking axis it is, and it is the cause of the N01/N02 underclaims.
6. **DONE 2026-11-28 (§15a): unnecessary, and closed without a snapshot** -- all 27 units
   reconstruct their own solver from `run.result_text`, so the results file is the
   artifact. Original text: **Freeze the one-shot solvers.** `workspace_oneshot/` is gitignored; the nine modal
   answers in §1b are the T2 target and must not be lost to a re-run, the way three
   pipeline winners were lost before `docs/notable-frozen-v5/`.
7. **An RSS watchdog in `verifylib/kernel/sandbox.py`.** Hardened entries mean more paths
   and more steps; `mem_mb` is a documented no-op on Darwin (`sandbox.py:254`), and the
   present failure mode is the machine freezing.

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
  is a small, separable prerequisite.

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

## 15. Pre-work, done: items 3 and 6 (2026-11-28)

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
