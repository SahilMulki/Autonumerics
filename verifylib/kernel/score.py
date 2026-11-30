"""The rubrics, as code: manual §12 and §23, under plan §4c's certification table.

**Why the kernel scores at all.** The rubrics are decision tables with no
judgement in them. Manual §12 reads ``verified and converged and order_ok and
invariants_ok and constraints_ok and temporal_ok -> 10``; §23 is its SDE twin; §4c
is the same shape. Every input is a boolean the kernel already computed. Handing
those booleans to a language model and asking it to apply the table is a pure
loss: it adds no information and adds a drift surface. The measured shape of that
drift is ``workspace/pde_kuramoto_sivashinsky``, where ``observed_order: 0.003``
and ``observed_order: 10.9`` both arrived at 10.

**The agent keeps one authority, and it is asymmetric: it may cap the score
downward, never raise it.** A cap needs a machine-readable reason, and it is the
escape hatch for what no check measures -- a ``SOLUTION.md`` describing a
different scheme than ``solver.py`` implements, an answer smuggled in as a lookup
table, a plan that "converges" by returning its input. It is the shape
``benchmark/verify.py``'s ``ledger_audit`` already uses (``score_cap: 3``).
Asymmetry is what preserves the anti-drift property: an agent that cannot inflate
cannot launder a 4 into a 10, and one that can deflate can still stop a wrong 10
from shipping.

**Where §4c and manual §12 disagree, §4c wins**, because §4c is the manual
tightened and the manual is being reframed as this module's specification. The one
substantive difference: §12 gives 9 for a clean self-convergence run with no
Tier-B evidence, and §4c caps that at **8** (``self_convergence``), reserving 9
for a run with exactly one circularity break (``manufactured_partial``) and 10 for
two. Existing Path-B plans that scored 9 on self-convergence alone therefore score
8 here. That is the intended tightening, not a regression: "a 10 without a closed
form requires two independent circularity breaks", and 9 should mean one.
"""

from __future__ import annotations

from .metrics import failed, is_skip, passed
from .sde.crn import STRONG_BAND

#: Most to least, per project_manual.md. The conductor ranks on this order.
PROVENANCE_ORDER = ("analytic", "analytic_unvalidated", "surrogate", "manufactured",
                    "manufactured_partial", "self_convergence", "none")


def provenance_rank(tag):
    try:
        return PROVENANCE_ORDER.index(tag)
    except ValueError:
        return len(PROVENANCE_ORDER)


#: The evidence tier reached, highest first.
TIERS = ("A", "A_quoted", "A_unavailable", "A_prime", "B", "C", "none")


def tier_of(evidence):  # noqa: D401
    """The highest tier the run actually reached.

    ``A_quoted`` and ``A_unavailable`` are both provenance ``analytic_unvalidated``
    but they are **not** the same evidence, which is the hole guardrails §14 C4
    opened and did not price. A verbatim quote is evidence external to the pipeline
    -- someone wrote that formula in ``problem.md``, and ``schema.check_source_text``
    confirms it contains arithmetic. "The check could not run" is no evidence at
    all, and should not buy the same score. The split reads ``reference_outcome``
    from the metrics rather than the provenance tag, so C4's total order is
    untouched.
    """
    outcome = evidence.get("reference_outcome")
    if evidence.get("has_reference"):
        if outcome in ("validated", "validated_off_singularity"):
            return "A"
        if outcome == "quoted":
            return "A_quoted"
        if outcome == "unvalidated_at_feature":
            # Findings F5 (2): a closed form accepted everywhere except at the
            # declared layer or shock is A- evidence.
            return "A_unavailable"
        if isinstance(outcome, str) and outcome.split(" ", 1)[0] == "unavailable":
            # The drivers now return the bare token and carry an exception in
            # `detail` (§7.5); a metrics file written before that carries
            # "unavailable (ValueError)", and that is still "the check could not
            # run", not Tier C.
            return "A_unavailable"
    if passed(evidence.get("surrogate_ok")):
        return "A_prime"
    if passed(evidence.get("tier_b")):
        return "B"
    if evidence.get("converged_measurable"):
        return "C"
    return "none"


def d1_is_break(evidence):
    """D1 counts as a circularity break only with a validated operator.

    B and D1 break the circle in different directions -- MMS checks the
    *discretization* against a known solution of a *modified* problem, D1 checks
    the *produced field* against the *stated* operator on the real problem, where
    the shock, layer or stiffness the manufactured problem lacks actually lives.
    But they are independent only given a correct operator: a misread equation
    fools both. Rev 1 asserted the independence without the precondition.
    """
    return (evidence.get("d1_outcome") == "clean"
            and bool(evidence.get("operator_validated")))


def agreement_is_break(evidence):
    """Cross-plan agreement as the second circularity break (findings F2 (3)).

    Two independently written plans of different ``scheme_family`` agreeing at
    full ``T`` within ``tol`` is the evidence class the harness itself uses to
    certify a Route-R reference. It is recorded by ``cli.py compare`` and read
    back by the driver against the current solver hashes, never asserted by an
    agent. It substitutes for D1 only where D1 could not run or was
    ``unresolved`` -- a D1 that ran and came back ``slow`` or ``stalled`` is a
    measurement about *this* solver, and agreement does not overrule it.

    What it does not break: both plans read the same formulator's operator, so a
    mis-transcribed equation passes unanimously. MMS, the degenerate limit and D1
    share that limitation; the harness is the only spec-independent check.
    """
    return (evidence.get("cross_plan_agreement") is True
            and evidence.get("d1_outcome") not in ("slow", "stalled"))


def gates_clean(evidence):
    """D2 clean, D1 not stalled with a validated operator, and the run started
    from the declared initial condition (§5f's third gating guard)."""
    if evidence.get("gate_violation"):
        return False
    if evidence.get("ic_consistent") is False:
        return False
    return not (evidence.get("d1_outcome") == "stalled"
                and evidence.get("operator_validated"))


def ceiling(evidence):
    """Plan §4c. Returns ``(max_score, provenance, reason)``.

    Every row is a conjunction of booleans the kernel already has, which is exactly
    why it belongs in code rather than in a markdown table an agent reinterprets
    once per cycle.
    """
    if evidence.get("crashed"):
        # A crash gathered no evidence, so it carries no tier and no tag. Manual
        # §25: the absence of ground truth is a property of the problem, but a
        # crash is a property of the code, and the two must not share a label.
        return 1, "none", "the solver crashed"
    if not gates_clean(evidence):
        why = ("a gate:true structural violation" if evidence.get("gate_violation")
               else "the run did not start from the declared initial condition: the "
                    "residual, the ladder and MMS are all satisfied by a solution of "
                    "the right equation from the wrong data"
               if evidence.get("ic_consistent") is False
               else _d1_stalled_reason(evidence))
        return 3, _fallback_tag(evidence), why
    if not evidence.get("any_test_ran"):
        return 2, "none", "no test in the manual could be run"

    tier = tier_of(evidence)
    # An **abstained** order study must not cost a circularity break. `order_ok` is
    # three-valued on the SDE side since plan §11 D8: `"unavailable"` means the
    # estimator could not measure this plan, which is a property of the estimator and
    # not of the solver, and D8b decides it costs nothing. Without this a Path-B
    # plan with a clean Dynkin, stable Richardson moments and an abstaining order
    # study fell from the one-break 9 to Tier C's 8 -- the abstention costing exactly
    # the point D8b says it must not.
    #
    # PDE-side waivers never reach here as skips: `driver._order_verdict` returns a
    # bool for `waived_spec` and `waived_chaotic` alike (vacuously true), so this
    # changes nothing on that path.
    #
    # [REV 59]: this was `passed(...) or is_skip(...)`, which credited **all seven**
    # members of `SKIPS` -- including the `"unavailable"` that `_orders` returns when
    # a CRN level *crashed*. A ladder that produced no number could therefore buy
    # the circularity-break 9 that D8b reserves for a ladder that produced a number
    # the estimator could not read, and the two differ in exactly the way `ceiling`
    # already insists on thirty lines above: "a crash is a property of the code".
    order_evidence = _order_abstention_is_free(evidence.get("order_ok"))
    c_clean = passed(evidence.get("converged")) and order_evidence
    if tier == "A":
        return 10, "analytic", "Tier A: the closed form was validated against the "\
                               "spec's own operator, IC and BC"
    if tier == "A_quoted":
        return 10, "analytic_unvalidated", "Tier A-: accepted on a verbatim quote from "\
                                           "problem.md"
    if tier == "A_unavailable":
        if evidence.get("reference_outcome") == "unvalidated_at_feature":
            return 9, "analytic_unvalidated", "Tier A-: the closed form passed the residual "\
                                              "check only off the declared feature "\
                                              "(layer/shock) or off more than a few percent "\
                                              "of the domain; accepted everywhere except "\
                                              "where the problem is hard"
        return 9, "analytic_unvalidated", "Tier A-: the reference check could not run, "\
                                          "which is no evidence rather than weak evidence"
    if tier == "A_prime":
        return 10, "surrogate", "Tier A': a deterministic surrogate passed its own trust guard"
    unshadowable = evidence.get("converged") == "unshadowable"
    if tier == "B":
        if d1_is_break(evidence) and c_clean:
            return 10, "manufactured", "two independent circularity breaks: Tier B and a "\
                                       "clean D1 against a validated operator"
        if agreement_is_break(evidence) and c_clean:
            # F3 (1): `unresolved` is "the check, not the solver, is the limit" and
            # must not forfeit the 10 whenever an FD plan is in the same pool. The
            # second break then comes from cross-plan agreement, which a spectral
            # plan can actually earn.
            return 10, "manufactured", "two independent circularity breaks: Tier B and "\
                                       "agreement at full T with an independently "\
                                       f"written plan of a different scheme family (D1 "\
                                       f"is {evidence.get('d1_outcome')})"
        if c_clean:
            return 9, "manufactured_partial", "one circularity break (Tier B); D1 is "\
                                              f"{evidence.get('d1_outcome')}"
        if unshadowable:
            return 8, "manufactured_partial", "the declared horizon is unshadowable: the "\
                                              "reference-horizon ladder converged and no "\
                                              "resolution can shadow t_final, so pointwise "\
                                              "accuracy there is not certifiable"
        return 8, "manufactured_partial", "Tier B evidence, but self-convergence is not clean"
    if (d1_is_break(evidence) or agreement_is_break(evidence)) and c_clean:
        return 9, "manufactured_partial", "one circularity break (" + (
            "D1 against a validated operator" if d1_is_break(evidence)
            else "agreement at full T with a plan of a different scheme family") + \
            "); no Tier-B evidence"
    if tier == "C":
        if unshadowable:
            return 8, "self_convergence", "the declared horizon is unshadowable: no "\
                                          "resolution can shadow t_final, and there is no "\
                                          "circularity break"
        return 8, "self_convergence", "self-convergence and the gates only: no circularity "\
                                      "break, so this cannot reach 9"
    return 2, "none", "no test in the manual could be run"


#: Order-study outcomes that cost no circularity break (plan §11 D8b).
#:
#: Deliberately an allow-list and not ``is_skip``. D8b's decision is about the
#: **measured** abstention -- a ladder that ran, produced numbers, and whose own
#: error bar admits more than the band -- and about §24's cost skip, which is only
#: taken where the moments already matched an exact reference and so cannot change
#: the outcome. Everything else in :data:`metrics.SKIPS` is a property of the code
#: or the configuration rather than of the estimator: a crashed CRN level, a
#: ``faulty_probe``, a ladder with fewer than three levels. Those are the absence
#: of evidence, and the absence of evidence must not read as clean evidence.
_FREE_ORDER_SKIPS = ("unresolved", "not_run")


def _order_abstention_is_free(order_ok) -> bool:
    """Whether ``order_ok`` leaves a circularity break intact."""
    return passed(order_ok) or (isinstance(order_ok, str)
                                and order_ok in _FREE_ORDER_SKIPS)


def _d1_stalled_reason(evidence):
    """Why a stalled operator check caps at 3, in the vocabulary of the kind it ran on.

    [REV 15]: forcing Dynkin on Path A (plan §3 1b) caps the fabrication canary at 3
    correctly and surfaced it as *"D1 stalled with a validated operator: the residual
    does not fall under refinement"* -- PDE vocabulary naming neither Dynkin nor the
    order study, on an SDE. Acceptance criterion 1 asks for a reason that names one
    of them, and a reason a reader cannot act on is the half of a cap that matters.

    Same rule either way: the operator check ran, it did not come back clean, and
    the operator it was measured against is the spec's own.
    """
    if evidence.get("kind") == "sde":
        return ("the Dynkin check stalled: the paths do not satisfy the generator "
                "built from the spec's own drift and diffusion, so nothing "
                "establishes that they came from this SDE rather than from some "
                "other process with the same two terminal moments. Exact moments "
                "cannot separate those (manual §24's own argument), and the order "
                "study measures the scheme rather than the equation")
    return ("D1 stalled with a validated operator: the residual does not fall under "
            "refinement and the operator it is measured against is known to be right")


def _fallback_tag(evidence):
    """A gate violation does not change what evidence was gathered (§4c: "tag
    unchanged"), so the tag still names the tier that was reached."""
    tier = tier_of(evidence)
    return {"A": "analytic", "A_quoted": "analytic_unvalidated",
            "A_unavailable": "analytic_unvalidated", "A_prime": "surrogate",
            "B": "manufactured", "C": "self_convergence"}.get(tier, "none")


# --- the rubrics --------------------------------------------------------------

def rubric_pde_analytic(evidence):
    """``project_manual.md``'s analytic PDE rubric, for Path A. ``(score, reason)``.

    Kept separate from manual §12, which is explicitly the *no-analytic-solution*
    rubric: §12 requires Tier-B evidence for a 10, and on Path A the closed form is
    strictly better evidence than a manufactured one, so requiring MMS there would
    fail every correct Path-A plan. Running one rubric for both paths was the shape
    of the bug, not a simplification.
    """
    if evidence.get("crashed"):
        return 1, "the solver crashed"
    if evidence.get("gate_violation"):
        return 3, "a hard structural gate is violated, however accurate the field is"
    err = evidence.get("e_fine")
    tol = float(evidence.get("rel_err_tol") or 0.01)
    if err is None:
        return 2, "no error could be measured against the closed form"
    err = float(err)
    order_ok = passed(evidence.get("order_ok"))
    if err < tol and order_ok and passed(evidence.get("invariants_ok")):
        return 10, f"error {err:.3e} < {tol:g} against the closed form, order clears the "\
                   f"floor, invariants and structural constraints hold"
    if err < tol and not order_ok:
        return 7, f"error {err:.3e} clears the tolerance but the observed order does not "\
                  f"clear its floor: accurate on one grid, not converging"
    if err < tol:
        return 5, f"error {err:.3e} clears the tolerance and the order clears its floor, "\
                  f"but a declared invariant drifts materially"
    if err < 5 * tol:
        return 8, f"error {err:.3e} is within 5x the tolerance"
    if err < 20 * tol:
        return 6, f"error {err:.3e} is within 20x the tolerance"
    if err < 50 * tol:
        return 4, f"error {err:.3e} is within 50x the tolerance"
    return 2, f"the code ran but the error is {err:.3e}, at least 50x the tolerance"


#: Why a 10 needs ``dynkin_ok is True`` and not merely "Dynkin did not fail".
#:
#: [REV 60]. Plan §3 1b's whole argument is that **exact terminal moments do not
#: establish that the paths came from this SDE** -- two processes can share two
#: moments -- and that Dynkin is the only check in the manual that does. Both SDE
#: rubrics encoded half of it: a *failing* Dynkin caps at 3, and a Dynkin that
#: never produced a verdict was read as nothing at all, so the 10 rows fell back
#: to moment evidence alone. That is Finding 1's hole reached through a different
#: door, and ``_dynkin``'s own ``DYNKIN_MAX_BYTES`` docstring says the quiet part:
#: "it does not certify today, so the ladder is not run there; the guard is here
#: because 'it does not certify' is luck rather than design."
#:
#: Three doors were open. A plan whose increment array exceeds the 12 GB budget
#: (the refusal is deliberate and right -- running it at fewer paths could turn a
#: real inconsistency into a pass); a plan whose generator cannot be built or whose
#: observables run crashed; and a plan where the extrapolation ladder abstained
#: (``"unresolved"``, [REV 56]). The abstention is a correct verdict about *the
#: check* and it is still not evidence about the solver, so it does not buy a
#: certification either -- which is the distinction D8b draws for the order study,
#: applied to the one check that cannot be substituted. ``9`` rather than ``8``:
#: everything that could be measured passed, and the plan is uncertified rather
#: than suspect.
_NO_GENERATOR_EVIDENCE = {
    "unresolved": "the generator check ran and could not reach a verdict: the "
                  "residual's own convergence rate is outside the band any "
                  "extrapolation on it would need, so the leftover is the scheme's "
                  "bias rather than evidence about the generator",
    "unavailable": "the generator check could not run -- the ladder exceeded its "
                   "memory budget, the generator could not be built from the "
                   "declared drift and diffusion, or the observables run crashed",
    "not_run": "the generator check was skipped under manual §24's cost rule",
}


def _generator_evidence_gap(evidence, *, reference="the exact moments"):
    """``None`` when something establishes the paths came from *this* SDE.

    Otherwise the sentence that says what is missing. Only ``dynkin_ok is True``
    closes the gap; ``failed(dynkin_ok)`` never reaches here, because both rubrics
    cap it at 3 several rows earlier.

    ``reference`` names what the moments were compared against, since the two
    rubrics reach this from different evidence -- a closed form on Path A, a
    surrogate on Path B -- and a reason that names the wrong one is worse than a
    generic one.
    """
    outcome = evidence.get("dynkin_ok")
    if passed(outcome):
        return None
    why = _NO_GENERATOR_EVIDENCE.get(outcome if isinstance(outcome, str) else "",
                                     f"the generator check reported {outcome!r}")
    return (f"every checked moment is within tolerance of {reference} and the Monte "
            f"Carlo is resolved, but {why}. Exact terminal moments cannot separate a "
            f"correct solve from a process that shares them (manual §24's own "
            f"argument), so this is everything measurable here passing without the one "
            f"check that distinguishes this SDE -- uncertified, not suspect")


def rubric_sde_analytic(evidence):
    """``project_manual.md``'s analytic SDE rubric, plus §14's mandatory CI logic.

    Until plan §3 1a this read exactly five fields -- ``crashed``,
    ``gate_violation``, ``resolved``, ``moments_ok``, ``variance_ok`` -- and **not**
    ``dynkin_ok``, ``orders_ok`` or ``invariants_ok``. So on Path A, where 21 of the
    23 SDE problems live, the only thing measured was whether two terminal moments
    landed inside their tolerances, and a solver that drew from the exact terminal
    law and never integrated the SDE at all scored **10, certified, provenance
    analytic**.

    **Row order is `rubric_sde`'s** (findings §7.6): gate, then a Dynkin or order
    *failure*, then inconclusive. The order is not cosmetic -- it decides what a
    sign-flipped drift scores, because such a solver explodes the variance, widens
    the CI, and would otherwise land on the "MC-inconclusive, not a solver bug" row
    with a Dynkin z of ~1500.

    Three of the four new rows are transcriptions: the Dynkin row from Path B, the
    orders row from Path B (**8**, not the PDE side's 7 -- scoring the same defect 7
    here and 8 there would open a new cross-path divergence in a change whose purpose
    is closing one), and the no-reference row from the PDE analytic rubric. The
    invariants row is **not** a transcription -- neither SDE rubric read
    ``invariants_ok`` -- which is why it is here only after ``_martingale`` stopped
    discarding a declared ``expr`` and reporting ``|E[X_T] - X_0|`` instead: it was
    failing two live, pathwise-correct plans on an artifact of the evaluator.
    """
    if evidence.get("crashed"):
        return 1, "the solver crashed or returned non-finite output"
    if evidence.get("gate_violation"):
        return 4, "a gate constraint is violated"
    if failed(evidence.get("dynkin_ok")):
        return 3, "Dynkin fails: the paths do not satisfy the generator built from the "\
                  "spec's own drift and diffusion. Exact terminal moments cannot "\
                  "separate this from a correct solve -- two processes can share two "\
                  "moments -- so the usual cause is the wrong equation integrated "\
                  "correctly, a sign or a coefficient, not too few paths"
    if evidence.get("reference_evaluable") is False:
        return 2, "no moment could be measured against the closed form: the spec "\
                  "claims an analytic solution and no declared expression or "\
                  "*_value_at_T for either moment was evaluable"
    # D10: Path A has no surrogate, so the conjunction `rubric_sde`'s 8 row is
    # guarded by becomes `moments_ok and resolved and constraints_ok` -- the same
    # conjunction this rubric's own 10 row already requires, with the closed form in
    # the surrogate's place. A plan failing one of those conjuncts is handled by an
    # existing row below and must *not* fall through to Path B's unguarded 3: that
    # row exists because a Path-B plan with no surrogate and no order evidence has
    # nothing left, and a Path-A plan always has the closed form.
    if (passed(evidence.get("moments_ok")) and passed(evidence.get("resolved"))
            and passed(evidence.get("constraints_ok"))):
        if failed(evidence.get("orders_ok")):
            return 8, _orders_fail_reason(evidence)
        if failed(evidence.get("invariants_ok")):
            return 5, "the moments match the closed form and the MC is resolved, but a "\
                      "declared non-gate invariant drifts materially: the terminal "\
                      "distribution is right and a structural property the spec states "\
                      "of the *process* is not"
    if failed(evidence.get("resolved")):
        return 6, "MC-inconclusive: the error bars are too wide to decide. Raise "\
                  "num_paths -- this is not a solver bug"
    if passed(evidence.get("moments_ok")) and passed(evidence.get("resolved")):
        gap = _generator_evidence_gap(evidence)
        if gap is not None:
            # [REV 60]. The row above this one is the whole reason plan §3 1b forced
            # Dynkin onto Path A; without this the forcing only ever changed the
            # score of a plan Dynkin *failed*.
            return 9, gap
        reason = "every checked moment is within tolerance of the exact moments, and "\
                 "the estimates are MC-resolved"
        if is_skip(evidence.get("orders_ok")):
            # [REV 44]'s row, and D8b's answer to it: the abstention is **reported**
            # and does not cap. An unmeasurable strong order on heavy-tailed
            # multiplicative noise is a property of the kernel's estimator, not of
            # the solver, and charging it to the solver is the false hard-fail this
            # repo keeps rediscovering.
            reason += (f" (the order study reported {evidence['orders_ok']!r} and is "
                       f"not counted against the plan either way)")
        return 10, reason
    if passed(evidence.get("variance_ok")):
        return 8, _moments_fail_reason(evidence)
    return 4, "the variance check fails, though the code ran cleanly"


def _moments_fail_reason(evidence):
    """Which conjunct of ``moments_ok`` actually missed, on the row it lands on.

    ``moments_ok`` is a four-way conjunction -- the mean, the variance, a declared
    cross moment and a declared ``terminal_law`` (``sde/driver._compare``) -- and this
    row's wording named *the mean* for all four. Landing here at **8** is the
    intended outcome and is unchanged; only the sentence is.

    Measured 2026-11-11, the first `sciml` pipeline run (plan-sciml-benchmark §10a):
    two of three plans failed nothing but the terminal-law KS test, by 1.1% and 11%
    of its critical value, and both were told "the mean is slightly above threshold"
    with means 67x and 46x *inside* tolerance. The same guard hid an
    ``orders_ok: false`` on one of them, because the rubric reads ``orders_ok`` only
    inside the branch where ``moments_ok`` passed. A reason string that names the
    wrong check is worse than no string: it is the thing a reader acts on.
    """
    named = [(label, key) for label, key in
             (("the terminal-law shape test", "terminal_law_ok"),
              ("a declared cross moment", "cross_moment_ok"),
              ("the mean", "mean_ok"))
             if failed(evidence.get(key))]
    if named:
        reason = ("the variance passes; "
                  + " and ".join(label for label, _ in named) + " did not")
        if any(key == "terminal_law_ok" for _, key in named):
            d, crit = evidence.get("ks_statistic"), evidence.get("ks_critical")
            if isinstance(d, (int, float)) and isinstance(crit, (int, float)) and crit:
                reason += (f" (KS D = {float(d):.5f} against {float(crit):.5f}, "
                           f"{float(d) / float(crit):.2f}x the critical value)")
            reason += (". The shape test is a *distributional* check and says nothing "
                       "about pathwise accuracy -- a scheme can be strictly more "
                       "accurate path by path and still miss it")
    else:
        # Truthful rather than specific: better than naming a check at random.
        reason = ("the variance passes; one of the moment checks folded into "
                  "`moments_ok` is outside tolerance -- see its detail block for "
                  "which")
    if failed(evidence.get("orders_ok")):
        reason += (". The order study also failed and this row does not grade it: "
                   "`orders_ok` is read only where `moments_ok` passed")
    return reason


def _orders_fail_reason(evidence):
    """D1 item 2: the row fires on two different defects and they need different
    feedback. ``rubric_sde``'s wording *asserts* "a strong order near zero" without
    reading the number -- true for a solver that ignores the supplied increments,
    false for one converging more slowly than its scheme claims.

    §10k adds the third: ``crn.guards`` gates on ``shrinking and strong >= floor -
    STRONG_BAND``, a **conjunction**, so ``orders_ok: False`` does not imply a
    shortfall at all. Every branch below said "does not clear", which was the
    *opposite* of what happened on the two SciML plans that failed -- 0.983 against a
    floor of 0.5, reported to the plan author as a convergence shortfall. Now that
    the gate is one-sided an overshoot cannot reach here, but a ladder whose
    differences never shrank still can, at any order, so the number is checked
    against the bar before any claim is made about it. This is
    ``_moments_fail_reason``'s defect in the row beside it.
    """
    order, floor = evidence.get("observed_order"), evidence.get("order_floor")
    near_zero = isinstance(order, (int, float)) and abs(float(order)) < 0.25
    if near_zero:
        return ("the moments match the closed form, but the CRN order study reads a "
                f"strong order of {float(order):.3f}: the solver does not consume the "
                "supplied Brownian increments (manual §18), so nothing about its "
                "discretization was measured and it cannot be certified however well "
                "its moments match")
    measured = (f"{float(order):.3f}" if isinstance(order, (int, float)) else "unknown")
    bar = (f"{float(floor):g}" if isinstance(floor, (int, float)) else "its floor")
    if (isinstance(order, (int, float)) and isinstance(floor, (int, float))
            and float(order) >= float(floor) - STRONG_BAND):
        # At or above the bar the gate applied, so the order is not what failed. The
        # gate's other conjunct is the only thing left: `guards` requires the
        # pathwise differences to shrink across the ladder before it will read a rate
        # off them at all.
        return (f"the moments match the closed form, but the CRN order study did not "
                f"pass, and the observed strong order {measured} is not why: it is "
                f"inside the {STRONG_BAND:g} band of its floor {bar}, not short of "
                f"it. What failed is the gate's other condition -- the pathwise "
                f"differences do not shrink across the CRN ladder, so there is no "
                f"convergence for a rate fitted through them to describe. See the "
                f"`orders_ok` detail block for the per-level differences")
    return (f"the moments match the closed form, but the observed strong order "
            f"{measured} does not clear {bar} -- it falls short by more than the "
            f"{STRONG_BAND:g} band the gate allows: accurate at this dt, and not "
            f"converging at the rate the scheme claims. Euler-Maruyama and Milstein "
            f"have the same weak order, so the moment comparison cannot tell them "
            f"apart (manual §24)")


def rubric_pde(evidence):
    """Manual §12, verbatim as a decision table. ``(score, reason)``."""
    if evidence.get("crashed"):
        return 1, "the solver crashed"
    v = evidence.get
    verified, converged = passed(v("tier_b")), passed(v("converged"))
    order_ok, invariants_ok = passed(v("order_ok")), passed(v("invariants_ok"))
    constraints_ok, temporal_ok = passed(v("constraints_ok")), passed(v("temporal_ok"))
    # A check skipped for cost never counts against a plan (manual §24, §25). Only
    # temporal isolation is ever skipped for cost, and only when the plan is
    # already failing for a reason that has nothing to do with dt.
    if is_skip(v("temporal_ok")):
        temporal_ok = True

    if v("gate_violation"):
        return 3, "a hard-gate structural constraint or gate invariant is violated"
    if v("converged") == "unshadowable":
        # Findings F1 [rev]: the ladder at `chaotic_T_ref` converged, the full-T
        # pair difference did not, and the spec *declares* that no resolution can
        # shadow t_final. The honest deliverable is a statistic, not a field; the
        # feedback must not be "refine", and the score is capped where
        # self-convergence is.
        return 8, "the horizon is declared unshadowable: converged at the reference "\
                  "horizon, and pointwise accuracy at t_final is not attainable at any "\
                  "resolution. Report a statistic of the field, not the field; do not refine"
    if verified and converged and order_ok and invariants_ok and constraints_ok and temporal_ok:
        return 10, "Tier-B evidence, converged, order clears the floor, invariants and "\
                   "constraints hold, temporal error subdominant"
    if converged and order_ok and invariants_ok and constraints_ok:
        return 9, "converged and clean, with no Tier-B evidence"
    if failed(v("asymptotic")):
        return 4, "the asymptotic guards fail: the order estimate is not stable across "\
                  "the ladder"
    if order_ok and invariants_ok and not converged:
        return 7, "converging, but not yet accurate enough"
    if converged and (not temporal_ok or failed(v("non_gate_invariants_ok"))):
        return 5, ("the temporal error dominates" if not temporal_ok
                   else "a non-gate invariant drifts materially")
    if converged and invariants_ok and constraints_ok and not order_ok:
        # §12's table has no row for "accurate at this grid, but converging slower
        # than the scheme claims", and a plan in that state used to fall through to
        # the default 4 with a message about instability that was simply untrue --
        # measured on the over-diffusion and fake-second-order canaries, which
        # converge cleanly at order 1 against a floor of 1.8. The analytic rubric in
        # project_manual.md scores exactly this case 7 ("accurate on one grid, not
        # converging"), so the no-closed-form table gets the same row.
        return 7, "accurate at the finest grid, but the observed order does not clear "\
                  "its floor: it is not converging at the rate the scheme claims"
    if failed(v("shrinking")):
        return 2, "the differences do not shrink at all under refinement"
    return 4, "the run neither converged nor produced a usable order estimate"


def rubric_sde(evidence):
    """Manual §23, verbatim as a decision table. ``(score, reason)``."""
    if evidence.get("crashed"):
        return 1, "the solver crashed or returned non-finite output"
    v = evidence.get
    surrogate, moments_ok = passed(v("surrogate_ok")), passed(v("moments_ok"))
    resolved, constraints_ok = passed(v("resolved")), passed(v("constraints_ok"))
    orders_ok, dynkin_ok = passed(v("orders_ok")), passed(v("dynkin_ok"))

    # Row order (findings §7.6): gate, then a Dynkin or order *failure*, then
    # inconclusive. A sign-flipped drift explodes the variance, widens the CI and
    # used to land on the "MC-inconclusive -- not a solver bug" row with Dynkin at
    # z ~ 1500; the message was false and the feedback it drove (raise num_paths)
    # was wrong.
    if v("gate_violation"):
        return 4, "a gate constraint is violated (negative paths, support breach)"
    if failed(v("dynkin_ok")):
        return 3, "Dynkin fails: the paths do not satisfy the generator built from the "\
                  "spec's own drift and diffusion. The usual cause is the wrong equation "\
                  "integrated correctly -- a sign or a coefficient -- not too few paths"
    if passed(v("stability_ok")) or failed(v("stability_ok")):
        # D5. Where the spec declares a stability criterion, `project_manual.md` is
        # explicit that "the moment tolerances do not apply; the criterion is
        # evaluation_thresholds.stability_check", and `benchmark/verify.py`'s
        # `verify_sde_stability` scores it that way. The kernel layering it as an
        # extra gate on top of moment scoring would have graded a different problem
        # than the oracle does. These are the blow-up and domain-escape problems --
        # `sde_fene_blowup`, `sde_quintic_drift_noise` -- where there is no
        # closed-form moment to compare against and staying finite *is* the question.
        #
        # The rubric proposes 10 and `ceiling()` bounds it: with no reference and no
        # circularity break this is Tier C at 8, and a clean Dynkin earns the 9 §4c
        # puts on one break.
        if failed(v("stability_ok")):
            return 3, "the declared stability criterion fails: a terminal state is "\
                      "non-finite, or the paths left the declared domain. For this "\
                      "problem that *is* the criterion -- there are no closed-form "\
                      "moments and the moment tolerances do not apply"
        return 10, "the declared stability criterion holds: every terminal state is "\
                   "finite and inside the declared domain, which is this problem's "\
                   "whole criterion (project_manual.md's SDE stability rubric)"
    if surrogate and moments_ok and resolved and constraints_ok:
        if failed(v("orders_ok")):
            # Manual §7's rule for `override`, extended to §18's `dW`: a solver
            # that ignores the supplied Brownian increments makes the CRN ladder
            # pure noise (strong order ~0), so the order study measured nothing
            # about it, and a solver that ignores its inputs is not certified
            # above Tier C however well its moments match.
            return 8, "the moments match the surrogate, but the CRN order study reads a "\
                      "strong order near zero: the solver does not consume the supplied "\
                      "Brownian increments (manual §18), so nothing about its "\
                      "discretization was measured and it cannot be certified"
        gap = _generator_evidence_gap(evidence, reference="the surrogate")
        if gap is not None:
            # [REV 60], the Path-B half. A surrogate is an independently computed
            # reference, but it is still compared through moments, so a sampler that
            # draws from the right terminal law matches it exactly as it matches a
            # closed form. `run_dynkin` is unconditional on this path, so a skip here
            # means the check genuinely could not produce a verdict.
            return 9, gap
        return 10, "a surrogate reference passed its trust guard and the moments match it"
    if orders_ok and dynkin_ok and constraints_ok and passed(v("richardson_stable")):
        return 9, "no surrogate: the orders, Dynkin and the constraints all hold and the "\
                  "Richardson moments are stable across the ladder"
    if (is_skip(v("orders_ok")) and dynkin_ok and constraints_ok
            and passed(v("richardson_stable"))):
        # D8b on Path B. An order study that *abstained* is not an order study that
        # failed, and the rows below both assert "orders far from expectation" --
        # which is not what happened. The evidence that remains is Dynkin, the
        # constraints and a stable Richardson moment, and `ceiling()` already prices
        # the missing order study: with no circularity break this is Tier C at 8, and
        # with a clean Dynkin it is the one break §4c puts at 9.
        return 9, (f"no surrogate: Dynkin and the constraints hold and the Richardson "
                   f"moments are stable. The order study reported "
                   f"{v('orders_ok')!r} -- its own error bar admits more than the "
                   f"band, so it is not evidence either way and is not counted "
                   f"against the plan")
    if failed(v("orders_ok")):
        return 3, "the estimator is erratic in dt: orders far from expectation, or the "\
                  "differences are not shrinking. The CRN ladder is deterministic given "\
                  "its seed, so this is not a resolution problem"
    if failed(v("resolved")):
        return 6, "MC-inconclusive: the error bars are too wide to decide. Raise "\
                  "num_paths -- this is not a solver bug"
    if orders_ok and constraints_ok:
        return 7, "the Richardson-extrapolated moments are unstable, or Dynkin failed"
    if is_skip(v("orders_ok")):
        return 7, (f"the order study reported {v('orders_ok')!r} and one of Dynkin, "
                   f"the constraints or the Richardson stability did not hold. The "
                   f"order study is not what is missing")
    return 3, "the estimator is erratic in dt: orders far from expectation, or the "\
              "differences are not shrinking"


# --- composition --------------------------------------------------------------

#: Bands the certification ceiling opens up, and how wide each is. ``ceiling()``
#: answers "what class of evidence is this", which bounds the score; within that
#: bound the quality index (``verifylib/ranking.py``) decides where the plan lands.
#:
#: Only the certifying bands are widened. 3 / 2 / 1 stay single values because they
#: are *findings* -- a gate was violated, nothing ran, it crashed -- and a finding
#: does not have a quality.
BANDS = {10: 1, 9: 1, 8: 2}

#: The share of the *achievable* headroom a run needs to reach the top of a width-1
#: band. One third, which on a PDE is two decades below the tolerance
#: (``ranking.ACCURACY_DECADES`` is 6), i.e. ``estimated_rel_error <= tol / 100``.
#:
#: **Placement reads accuracy, not the composite quality index**, and that is a
#: correction rather than a simplification. The first cut compared the index against
#: 0.75, reasoning that with the certifying row's gates satisfied the other components
#: sit at 1.0 and the bar reduces to two decades. They do not sit at 1.0 -- they are
#: often *absent*, and the index renormalises over whatever was measured, so the
#: effective accuracy bar moved with which checks happened to run. Measured across
#: three frozen pools: where only accuracy and structure were measurable, accuracy
#: carried 0.35/0.55 = 64% of the weight and the 0.75 bar demanded ~3.6 decades; the
#: canary suite's deliberately **honest** control solver scored 9. A bar that tightens
#: because a plan's D1 was ``unavailable`` is the exact failure the renormalisation
#: rule exists to prevent, one level up.
#:
#: The other components do not belong in this decision anyway: ``order_ok``,
#: ``invariants_ok`` and ``constraints_ok`` are already *required* by the certifying
#: row, so pricing them again here double-counts them. The composite stays where
#: trading accuracy against cost and structure is the point -- ranking.
#:
#: **A fraction, not a fixed number of decades**, because what is achievable differs
#: by kind. A Monte Carlo estimate's accuracy is bounded by ``1/sqrt(M)``, not by its
#: scheme: measured on the canary suite's honest SDE solver, the ceiling at 50 000
#: paths against a 10% variance tolerance is **0.90 decades** and the solver sits at
#: 0.896 -- already as accurate as the path count allows. A two-decade bar is
#: unreachable there for any solver, and it scored the honest control 9.
#: ``ranking.achievable_decades`` supplies the per-kind ceiling.
#:
#: Measured: `pde_heat_1d`'s FTCS lands at 2.45 decades of 6 and Crank-Nicolson at
#: 2.59, so both reach 10; `pde_heat_2d`'s three second-order plans land at 1.99-2.00
#: and score 9, with the fourth-order plan that would have cleared it never run.
PLACEMENT_FRACTION = 1.0 / 3.0


def place(band_top, fraction, decades=None):
    """``(score, reason)`` -- where in its band a plan lands.

    ``fraction`` is ``evidence["headroom_fraction"]``: how far the run got from the
    tolerance toward the best its method and budget allow. ``decades`` is the same
    quantity unnormalised, carried only so the reason can quote it.

    ``None`` places at the **top** of the band, never the floor -- unmeasurable
    headroom is missing information, and the rule that a skipped check never counts
    against a plan applies here as it does inside the quality index. It is unreachable
    in the certifying bands anyway, since they require ``converged``, which requires
    the finite error it reads.
    """
    width = BANDS.get(band_top, 0)
    if width <= 0 or fraction is None:
        return band_top, None
    how_far = (f"{decades:.2f} decades inside the tolerance, "
               f"{fraction:.0%} of what is achievable here" if decades is not None
               else f"{fraction:.0%} of the achievable headroom")
    if width == 1:
        if fraction >= PLACEMENT_FRACTION:
            return band_top, None
        return band_top - 1, (
            f"every gate for this evidence path came back clean, so the run is "
            f"certified; its error sits {how_far}, short of the "
            f"{PLACEMENT_FRACTION:.0%} the top of the {band_top - 1}-{band_top} band "
            f"needs")
    # The Tier-C band is two wide, so it takes two bars: 6 at the tolerance line,
    # 7 one bar in, 8 at the full bar.
    steps = min(int(fraction // (PLACEMENT_FRACTION / width)), width)
    placed = band_top - width + max(steps, 0)
    if placed >= band_top:
        return band_top, None
    return placed, (f"self-convergence evidence placed at {placed} of the "
                    f"{band_top - width}-{band_top} band: {how_far}")


def certify(evidence):
    """The one function that assigns a score. Returns a dict, never a bare number.

    ``score = min(rubric, ceiling, every cap)``. The reasons are carried out so the
    review can say *which* rule bound the score rather than asserting the number.

    ``certified`` answers a different question from ``score``: *did every gate this
    problem's evidence path requires come back clean*, which is what the winner
    early-exit and ``benchmark/report.py``'s ``VERIFIED_PASS`` actually mean. Today
    it is exactly ``score >= 10``, so switching those two consumers onto it is
    inert. They are split now because the score is about to start resolving
    *quality* below the tolerance line -- a plan that merely squeaked under
    ``rel_l2_err_max`` and one three decades below it both certify, and only one of
    them should score 10. Keeping "certified" on this field means that change costs
    no extra solver cycles and does not move the benchmark's pass rate.
    """
    kind, path = evidence.get("kind", "pde"), evidence.get("path", "B")
    rubric = {("pde", "A"): rubric_pde_analytic, ("pde", "B"): rubric_pde,
              ("sde", "A"): rubric_sde_analytic, ("sde", "B"): rubric_sde}[(kind, path)]
    rubric_score, rubric_reason = rubric(evidence)
    cap, provenance, ceiling_reason = ceiling(evidence)

    caps = [{"source": "rubric", "score": rubric_score, "reason": rubric_reason},
            {"source": "certification", "score": cap, "reason": ceiling_reason}]



    not_reported = list(evidence.get("not_reported_invariants") or [])
    if not_reported:
        # Manual §8's rule for a missing invariant_trace, generalised by plan §6:
        # a declared gate the kernel cannot evaluate is not a pass and not a
        # failure, and a plan carrying one cannot be certified.
        caps.append({"source": "not_reported", "score": 9,
                     "reason": f"declared invariant(s) {not_reported} could not be "
                               f"evaluated and are reported as not_reported, never as a "
                               f"pass"})
    strong_tol = evidence.get("strong_rel_err_tol")
    if strong_tol is not None and not evidence.get("strong_rel_err_gated"):
        # The same rule as `not_reported_invariants` below, for the pathwise strong
        # error: a declared gate the kernel cannot evaluate is not a pass. The kernel
        # has no exact-path reference -- that is the harness's -- so where a problem
        # gates on strong error the moment evidence cannot stand in for it, however
        # clean it is. Certifying anyway is what produced `sde_clark_cameron`'s
        # OVERCLAIM twice: moments at 7% and 16% of their gates, strong error at 261%
        # of its own, score 10, `certified: true`.
        #
        # Capping at 9 rather than failing is deliberate and is the distinction the
        # rest of this module keeps: the plan has not been shown wrong, it has not
        # been shown right, and `rank_key` reads `score` before quality -- so a plan
        # that cannot be certified pathwise can no longer win a tie decided on
        # moments.
        #
        # **The cap keys on `strong_rel_err_gated`, not on the presence of a
        # number**, and two different numbers reach here with two different rights.
        #
        # `strong_rel_err` -- `crn.strong_error`'s per-component self-convergence
        # estimate -- is deliberately not allowed to lift this cap, and never was. It
        # is calibrated for *ranking*, where a shared bias is free. Measured over 30
        # plans it lands between 0.54x and 4.45x of the harness's graded error, so it
        # is not even reliably conservative: a gate decided by it would certify a plan
        # whose true error is 1.8x what it claims. N01's shipped plan estimates 0.0180
        # against a 0.02 gate, a 10% margin on a statistic with that spread.
        #
        # `strong_rel_err_bound` -- `crn.graded_error_bound` -- is allowed to, since
        # 2026-11-28. It is an upper bound in the norm the harness grades rather than
        # an estimate, so `bound <= tol` *proves* the gate is cleared. `bound > tol`
        # proves nothing and lands here, which is why this reason distinguishes the
        # three ways the gate can go undecided instead of calling them all "not
        # measured". See `sde/driver._strong_gate_cleared`.
        measured = evidence.get("strong_rel_err")
        bound = evidence.get("strong_rel_err_bound")
        if isinstance(bound, (int, float)) and not isinstance(bound, bool):
            why = (f"the kernel's upper bound on it ({float(bound):.3g}) is above "
                   f"that line, which leaves the gate undecided rather than failed "
                   f"-- a bound above the line is consistent with a true error well "
                   f"below it")
        elif isinstance(measured, (int, float)) and not isinstance(measured, bool):
            why = (f"the ladder could not bound it (the per-component estimate "
                   f"{float(measured):.3g} is calibrated for ranking only and may "
                   f"not certify), so the gate could not be evaluated")
        else:
            why = ("nothing measured a strong error, so the gate could not be "
                   "evaluated; moment evidence does not stand in for it")
        caps.append({"source": "strong_gate_not_measured", "score": 9,
                     "reason": (f"the problem declares a pathwise strong-error gate "
                                f"(strong_rel_err_max {strong_tol:g}) and {why}")})
    not_reported_fn = list(evidence.get("not_reported_functionals") or [])
    if not_reported_fn:
        # The same rule as above, for a declared scalar quantity of interest. A gate
        # nobody evaluated reads as evidence, which is worse than no gate at all.
        caps.append({"source": "not_reported_functional", "score": 9,
                     "reason": f"declared functional(s) {not_reported_fn} carry "
                               f"gate: true but the solver reported no value for them, "
                               f"so the gate could not be evaluated"})
    over = evidence.get("mem_fraction_used")
    if isinstance(over, (int, float)) and float(over) > 1.0:
        # A plan that cannot fit in the grader's memory ceiling has not been shown to
        # work, however good its moments are: the run that produces the graded answer
        # is the one that has to complete. `sandbox.DEFAULT_MEM_MB` is the same 4096 MB
        # `benchmark/run.py` verifies under, and `RLIMIT_AS` is advisory on macOS and
        # ignored outright for most allocations -- so until 2026-11-28 the ceiling
        # could not be *enforced* here, only measured, and this cap was the
        # measurement binding.
        #
        # It is enforced now, by the resident-set watchdog in `sandbox.supervise`,
        # and that does not make this cap dead. It narrows what reaches it: a solver
        # that *stays* above the ceiling is killed and never returns a peak at all,
        # so what still arrives here is the solver that spiked above it between two
        # 250 ms polls and finished -- which is exactly the plan whose graded run, at
        # a larger path count, would not finish. The cap and the watchdog catch the
        # two halves of one failure, and the watchdog's own sampled figure
        # deliberately does not feed this one: see `sandbox.RSS_POLL_S`.
        #
        # Capped at 4 rather than failed: the arithmetic is real and the plan may be
        # numerically correct, so this is "not demonstrated at the graded scale",
        # which is a cap's job. 4 is below the 6 an MC-inconclusive run keeps,
        # because that one needs more paths and this one cannot be given them.
        #
        # Measured on `sde_heston_call_feller` (B03, Sonnet, 2026-10-31): the winning
        # plan pre-allocated `(num_paths, Nt, 2)` and peaked at 7881 MB -- 1.92x the
        # ceiling -- at the spec's 500k paths, while the problem is graded at 2M,
        # where the same allocation is 16 GB. The harness spent its whole 300 s budget
        # thrashing and returned `crashed`; the kernel had scored it 3 on other
        # grounds and said nothing about the memory at all. Draw the increments per
        # step instead of pre-allocating the block.
        caps.append({"source": "memory", "score": 4,
                     "reason": f"peak memory was {float(over):.2f}x the grading memory "
                               f"ceiling ({evidence.get('peak_mem_mb')} MB against "
                               f"{evidence.get('mem_mb_limit')} MB). The solver cannot "
                               f"run where it is graded, and the path count it is "
                               f"graded on is larger than the one measured here. Draw "
                               f"the Brownian increments per step rather than "
                               f"pre-allocating the whole (num_paths, Nt, m) block"})
    if evidence.get("interpolated"):
        caps.append({"source": "interpolated", "score": 9,
                     "reason": "the ladder did not nest, so the order estimate rests on "
                               "interpolation and must not certify a 10 (manual §3)"})

    disagreement = evidence.get("cross_plan_disagreement")
    if isinstance(disagreement, dict):
        # Findings F2 (2): two plans that both converge individually, to *different*
        # answers, is a wrong coefficient or a sign error in one of them, and the
        # difference does not say which. The cap goes on both; a third family or
        # the next cycle breaks the tie.
        caps.append({"source": "cross_plan_disagreement", "score": 8,
                     "reason": f"disagrees with plan {disagreement.get('other')!r} "
                               f"({disagreement.get('other_family')}) by "
                               f"{disagreement.get('rel_diff')} at N={disagreement.get('N')} "
                               f"at full T, above {disagreement.get('tol')}. Neither plan "
                               f"may be declared a winner until a third family or a "
                               f"refine cycle breaks the tie"})

    milstein = evidence.get("milstein_claim")
    if isinstance(milstein, dict):
        # 2d. The plan declares a scheme the spec says cannot be implemented from the
        # increments alone, and declares no Levy-area treatment. The strong-order
        # study would eventually catch a wrong correction, but the *claim* is a
        # SOLUTION.md-versus-reality mismatch -- the class `agent_cap` exists for --
        # and a plan whose stated scheme is not the one it can have run must not
        # certify on moment agreement.
        caps.append({"source": "milstein_claim", "score": 8,
                     "reason": f"the plan declares scheme_family "
                               f"{milstein.get('family')!r} on a spec declaring "
                               f"milstein_eligible: false for the Levy-area reason, "
                               f"and no levy_area_treatment. "
                               f"{milstein.get('note')}"})

    agent_cap = evidence.get("agent_cap")
    if isinstance(agent_cap, dict) and agent_cap.get("score") is not None:
        proposed = int(agent_cap["score"])
        floor_so_far = min(c["score"] for c in caps)
        if not str(agent_cap.get("reason") or "").strip():
            # Plan §2c: a cap requires a machine-readable reason. Without one it is
            # not auditable, so it is recorded and refused rather than applied with
            # a placeholder.
            caps.append({"source": "agent_cap_rejected", "score": floor_so_far,
                         "reason": f"the agent proposed {proposed} with no reason. A cap "
                                   f"is the agent's only authority and its justification "
                                   f"is what makes it auditable (§2c); refused"})
        elif proposed > floor_so_far:
            # Recorded, and refused. The asymmetry is the whole anti-drift property.
            caps.append({"source": "agent_cap_rejected", "score": floor_so_far,
                         "reason": f"the agent proposed {proposed}, above the computed "
                                   f"{floor_so_far}. A cap may only move the score "
                                   f"downward"})
        else:
            caps.append({"source": "agent_cap", "score": proposed,
                         "reason": agent_cap.get("reason") or "capped by the evaluator "
                                                              "with no reason given"})

    # `certified` is the question the winner early-exit and VERIFIED_PASS ask: did
    # every gate this evidence path requires come back clean. It is exactly what
    # `score == 10` used to mean, so it reads every cap **except** the quality
    # placement -- including `agent_cap`, which is the one authority that must be able
    # to decertify a run that looks clean and is not.
    certified = min(c["score"] for c in caps) >= 10

    # ...and only then does quality decide where in the band the plan lands. Appended
    # last because it may only lower the score, never raise it, and because it must not
    # move `certified`.
    #
    # Only where the rubric put the run at the **top** of its band. The rows below that
    # are already accuracy-graded -- §12's 7 is "converging, not yet accurate enough" --
    # so placing them again demotes one shortfall twice. Measured: a plan whose graded
    # -grid error sits above the tolerance takes 7 from the rubric and was then placed
    # at 6 by a headroom of zero, for the same reason, stated twice.
    if rubric_score >= cap:
        placed, placement_reason = place(cap, evidence.get("headroom_fraction"),
                                        evidence.get("headroom_decades"))
        if placed < cap:
            caps.append({"source": "quality", "score": placed,
                         "reason": placement_reason})

    score = min(c["score"] for c in caps)
    binding = [c for c in caps if c["score"] == score]
    return {"score": int(score), "provenance": provenance, "tier": tier_of(evidence),
            "caps": caps, "bound_by": binding[0]["source"],
            "reason": binding[0]["reason"], "d1_is_break": d1_is_break(evidence),
            "agreement_is_break": agreement_is_break(evidence),
            "gates_clean": gates_clean(evidence),
            "certified": bool(certified),
            "headroom_decades": evidence.get("headroom_decades"),
            "headroom_fraction": evidence.get("headroom_fraction"),
            "quality": evidence.get("quality")}
