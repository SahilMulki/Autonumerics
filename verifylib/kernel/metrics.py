"""The emitted metrics dict: its shape, its skip vocabulary, and its config record.

Two things here are load-bearing beyond "somewhere to put numbers".

**The skip vocabulary is closed.** A check that did not run must be
distinguishable from one that ran and passed, at every consumer, without anyone
having to know which check it was. ``verification_manual.md`` §25 states the rule
negatively -- "a missing reference reported as a solver crash" is the first thing
that must never happen -- and the positive form is a fixed set of strings that are
never truthy and never render as a pass. :data:`SKIPS` is that set.

**Every configured value carries its source.** The evaluator agent selects the
ladder's base ``N``, which Stage-2 checks run this cycle, and which tolerances
apply (manual §24). Each of those moves the outcome and none of it used to be
recorded, so a misconfiguration was only ever visible as an odd result. Recording
``{"value": ..., "source": "spec" | "agent" | "kernel_default"}`` is cheap while
this module is being written and a rewrite once consumers exist -- plan §12a (1).
"""

from __future__ import annotations

#: A check produced no verdict. Never truthy, never a pass, never a failure.
#:
#: ``not_run``      -- skipped for cost (manual §24); by construction only when it
#:                     could not have changed the answer.
#: ``unavailable``  -- the inputs do not exist (no operator declaration, no
#:                     degenerate limit, no ``snapshots`` from the solver).
#: ``unresolved``   -- the *check* is the limit, not the solver: two kernel
#:                     stencils disagree, so the residual measures the kernel
#:                     (plan §5b).
#: ``not_reported`` -- declared by the spec, but the solver did not return what it
#:                     needs (a missing ``invariant_trace``). Caps at 9; manual §8.
#: ``waived_chaotic`` -- waived because trajectories separate past the Lyapunov
#:                     time, so the check carries no information (plan §8a).
#: ``faulty_probe`` -- an MMS probe whose own source term does not match its exact
#:                     solution. The formulator's defect, so it is skipped rather
#:                     than failed (manual §5).
#: ``unshadowable`` -- ``converged`` only: the spec declares the reporting horizon
#:                     past what any resolution shadows (``unshadowable: true``
#:                     beside ``chaotic``), the ``chaotic_T_ref`` ladder converged
#:                     and the full-``T`` pair difference did not. Pointwise
#:                     accuracy at ``T`` is not attainable at any resolution, so the
#:                     verdict is neither "refine" nor a pass. Caps at 8, as
#:                     ``self_convergence`` is capped (findings F1 [rev2]).
SKIPS = frozenset({
    "not_run", "unavailable", "unresolved", "not_reported", "waived_chaotic",
    "faulty_probe", "unshadowable",
})

#: Sources a configured value can have, in descending authority.
#:
#: ``plan`` and ``inferred`` are separate from ``spec`` because they come from a
#: different artifact and carry different weight: ``spec`` is ``problem_spec.json``,
#: ``plan`` is a field the plan-creator declared in ``SOLUTION.md``'s frontmatter,
#: and ``inferred`` is the kernel reading that plan's *free-text* ``scheme:`` and
#: guessing. The last of those selects which asymptotic guard applies, so a reader
#: has to be able to tell it apart from something a person stated.
CONFIG_SOURCES = ("spec", "plan", "agent", "inferred", "kernel_default")


def is_skip(value) -> bool:
    """True when ``value`` is a skip marker rather than a verdict."""
    return isinstance(value, str) and value in SKIPS


def passed(value) -> bool:
    """A check counts as passing only when it actually ran and said so.

    ``passed("unavailable")`` is False and so is ``passed(None)``. This is the one
    function that keeps a skip from reading as evidence, so nothing else in the
    kernel may test a check's outcome with a bare truth test.
    """
    return value is True


def failed(value) -> bool:
    """A check counts as failing only when it ran and said so."""
    return value is False


class Config:
    """The evaluator's selections, each with the source that supplied it."""

    def __init__(self):
        self._values: dict[str, dict] = {}

    def set(self, name, value, source):
        if source not in CONFIG_SOURCES:
            raise ValueError(f"config source {source!r} not one of {CONFIG_SOURCES}")
        self._values[name] = {"value": value, "source": source}
        return value

    def pick(self, name, agent, spec_value, default):
        """Resolve one value by precedence and record where it came from.

        Spec beats agent beats kernel default. The spec is the problem's own
        statement of what it needs; the agent is choosing within that; the default
        is what nobody chose. An agent that could override the spec would be able
        to relax a threshold the formulator set, which is the shape Layer 2 of the
        guardrails plan exists to stop.
        """
        if spec_value is not None:
            return self.set(name, spec_value, "spec")
        if agent is not None and name in agent:
            return self.set(name, agent[name], "agent")
        return self.set(name, default, "kernel_default")

    def get(self, name, default=None):
        entry = self._values.get(name)
        return default if entry is None else entry["value"]

    def as_dict(self):
        return dict(self._values)


def new_metrics(kind, path, config):
    """A metrics dict with every mandatory key present and nothing decided yet."""
    from . import SCHEMA_VERSION
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,                 # "pde" | "sde"
        "path": path,                 # "A" (a closed form is claimed) | "B"
        "score": None,                # filled by score.py, never by an agent
        "provenance": None,
        "agent_cap": None,            # {"score": int, "reason": str}, downward only
        "config": config.as_dict() if isinstance(config, Config) else dict(config),
        "checks": {},                 # name -> True | False | <skip>
        "notes": [],                  # human-readable, never parsed
    }


def record(metrics, name, outcome, **detail):
    """Record one check's verdict plus its diagnostics.

    ``outcome`` is ``True``, ``False`` or a member of :data:`SKIPS`. Anything else
    is a bug in the caller and is rejected here rather than silently becoming a
    truthy pass three layers downstream.
    """
    if not (outcome is True or outcome is False or is_skip(outcome)):
        raise ValueError(
            f"check {name!r} reported {outcome!r}; a check reports True, False, or "
            f"one of the skip markers {sorted(SKIPS)}")
    metrics["checks"][name] = outcome
    if detail:
        metrics.setdefault("detail", {})[name] = detail
    return outcome


def note(metrics, text):
    metrics["notes"].append(text)


#: The keys ``verification_manual.md`` §2 defines for the ``<metrics>`` block in
#: ``SOLUTION.md``, in the order they are rendered. Everything else in the metrics
#: dict is available as JSON; this is the flat view the conductor and
#: ``review.py`` parse.
BLOCK_KEYS = (
    # Which kernel graded this plan. `ranking.order` branches on it and fell back to
    # matching `scheme_family` against a hard-coded family list when it was absent --
    # so an SDE whose plan declared an unlisted family was ranked by the *PDE* rule,
    # two-sidedly against a design order that is a strong order. One of the four
    # ranker inputs this whitelist did not carry (11-sde-accuracy-fixes.md §1).
    "kind",
    "score",
    # Whether every gate this problem's evidence path requires came back clean --
    # what the winner early-exit and `benchmark/report.py`'s VERIFIED_PASS actually
    # mean. Today it is exactly `score == 10`; it is carried separately so that the
    # score can start resolving quality *below* the tolerance line without moving
    # the exit rule or the benchmark's pass rate. See `score.certify`.
    "certified",
    "provenance", "estimated_rel_error", "error_is_estimate",
    # error_horizon appears only on a chaotic problem, where Tier C is measured at
    # `chaotic_T_ref` rather than at t_final. It has to reach the *block*, not just
    # the JSON: the block is what the conductor ranks on and what REPORT.md quotes,
    # and an error measured at t = 5 must not be read as the error at t = 50.
    "error_horizon",
    # ...and on the same problem `estimated_rel_error_T` is the accuracy statistic
    # at the *requested* horizon: the relative difference between the two finest
    # full-T solves. It is what `converged` reads there, and the number REPORT.md
    # must quote as "the error at t = T" (findings F1).
    "estimated_rel_error_T",
    # The ladder level `problem.md` names (`evaluation_thresholds.graded_N`), and the
    # pair-difference estimate at that level -- the top-level GCI measures the order,
    # this measures the grid the problem is graded on (findings F4).
    "graded_N", "estimated_rel_error_graded",
    "observed_order",
    # The order estimate's own standard error. `ranking.order` reads it to decide
    # whether a pool's two best measured rates are *resolved* before it will rank one
    # against the other (plan-sciml-benchmark.md 10o), and a rate separation it cannot
    # price is one it declines to act on. It was produced by `sde/driver.py` and
    # dropped here, which is the §10h defect exactly: the ranker reads the block, so a
    # field the block does not carry makes the rule that reads it **inert in the live
    # pipeline** while still measuring correctly offline against `evaluation.json`.
    # Caught by `test_ranking_inputs_are_all_on_the_metrics_block`, which exists for
    # this and found it on the first run after the rule shipped.
    "observed_order_se",
    "order_floor",
    # Which side of `order_floor` the *pass* decision counted, as `crn.guards` decided
    # it: "two-sided", or "one-sided (...)" with the reason. Reporting only. It was
    # read by `ranking.order` and absent from this list, so the one-sided branch could
    # never fire; both halves of that are now closed -- the key is carried, and the
    # ranking is one-sided unconditionally so there is nothing conditional left to read
    # (11-sde-accuracy-fixes.md §3). A reader still needs it to know which band the
    # order check itself applied.
    "order_band",
    # The pathwise strong error, its bar, and the gate it is measured against. On a
    # pathwise-graded problem this is the quantity the problem is *scored* on, and
    # `ranking.accuracy` prefers it over the moment error for a measured reason: on
    # `sde_clark_cameron` the two order-1 plans report moment errors identical to
    # four digits, because they produce the same moments, and differ 1.9x in the
    # pathwise error the harness grades. The tolerance travels with the pair because
    # it is a spec threshold the block's reader has no other way to see, and the axis
    # is inert without it.
    #
    # Ranking only. `score.certify` keeps capping a declared pathwise gate at 9 --
    # see `crn.strong_error` for the 2-4x calibration bias that makes this number
    # good enough to order a pool and not good enough to certify one.
    "strong_rel_err", "strong_rel_err_se", "strong_rel_err_tol",
    # Which state component the strong error came off. Diagnostic: on a system where
    # one component is integrated exactly the error belongs to the other, and a
    # reader comparing two plans needs to know they are the same component.
    "strong_rel_err_component",
    # The scheme's own declared rate (`spatial_order` from SOLUTION.md frontmatter).
    # `order_floor` is a pass bar -- 1.0, and 0.0 on pde_kuramoto_sivashinsky -- so
    # `observed_order - order_floor` is not a quality margin. Against the *design*
    # order it is: a 2nd-order scheme measuring 4.0 is a ladder outside its
    # asymptotic range, which is what `richardson.guards`' `p_sane` already says.
    "design_order", "scheme_family",
    "invariants_ok", "constraints_ok",
    # The declared ordering between functionals held, or "unavailable" where no
    # ordering was declared or none could be read out of the declaration. Reported,
    # never scored: an ordering is a stronger claim about a multi-functional solver
    # than any one tolerance -- three prices can each sit inside their own gate while
    # being out of order, which is a mis-wired strike rather than an accuracy problem
    # -- and it is specific enough that naming it is the whole value.
    "cross_check_ok",
    # The relations that did not hold, so the block names them rather than making a
    # reader open the JSON to find out which ordering broke.
    "cross_check_violations",
    # F2's verdict: did every *gated* declared functional converge on the ladder.
    # A promoted check outcome like its two neighbours, and part of what
    # `converged` is computed from, so a reader of the block can tell a plan that
    # failed a functional gate from one that failed a moment check.
    "functionals_ok",
    # The largest drift any declared invariant reported. `invariants_ok: true` says
    # each one cleared its own tolerance, not whether it cleared by a hair or by six
    # decades. Reporting only: drifts of different invariants are not on one scale.
    "invariant_max_drift",
    # The comparable form: the worst declared invariant's margin below the tolerance
    # *it* was judged against, in decades. Raw drifts of different invariants are not
    # on one scale -- a mass drift of 1e-8 against a 1e-8 bar is marginal and a
    # symmetry drift of 1e-8 against 1e-4 is not -- so this, not `invariant_max_drift`,
    # is what a ranking can read. Larger is better.
    "invariant_worst_headroom",
    # Declared invariants the kernel could not evaluate. `invariants_ok: true` on its
    # own reads as "all of them held", and for an *ungated* entry whose name is not in
    # the registry and that carries no `expr`, it means "it was never looked at" --
    # §6's rule by design, but invisible until it reached the block. Measured on the
    # second-wave runs: `kdv_third_invariant` (an exact invariant of the equation) and
    # `gaussianity` were both declared, both ungated, and both silently unchecked.
    "invariants_not_reported",
    "d1_outcome", "d1_slope", "operator_validated", "reference_outcome",
    # A closed form that discretizes a quadrature or series inside the expression
    # (findings F5): named with its node count so a reader sees what "exact" rests
    # on. A flag, never a cap.
    "analytic_numerical",
    # SDE: `estimated_rel_error` is the worst over mean and variance and does not
    # say which. These name both, so the block corroborates an evaluator that
    # reports them and a reader can tell the two apart. Reporting only.
    "mean_rel_err", "variance_rel_err",
    # The graded quantity of interest: the one the problem is *scored* on wherever a
    # gated functional is declared (F3). `functional_rel_error` is the ladder's dt
    # bias plus the solver's reported sampling term, measured against the
    # functional's own `rel_tol`; the two are what `ranking.accuracy` prefers over
    # the moment error, and `functional_name` says which functional bound.
    #
    # These were computed by `sde/driver._graded_functionals` on every plan and
    # dropped here, so `ranking._functional_fraction` returned None always and
    # accuracy fell through to a state moment -- a martingale identity true by
    # construction, or a moment the spec says does not close. F3 and F12 were
    # implemented in the kernel and never reached selection
    # (11-sde-accuracy-fixes.md §1). Adding a ranker input to `ranking.py` without
    # adding it here is silent and moves ranks rather than scores, which is why
    # `test_ranking_inputs_are_on_the_block` now fails when the two lists disagree.
    "functional_name", "functional_rel_tol", "functional_rel_error",
    # The same error split into what `dt` costs and what the path count costs.
    # Reporting only -- `ranking` does not read them -- but the split is what tells a
    # refine loop whether to halve `dt` or buy paths (§5), and it is the only field
    # that distinguishes a "scheme X" plan from its "scheme X + variance reduction"
    # sibling, four of which are otherwise bit-identical across this suite (§4).
    "functional_bias_rel", "functional_se_rel",
    # ...and the one-word verdict that split implies: "sampling" | "bias" | "both" |
    # "unavailable". F19's retry instruction branches on it. It read "raise num_paths"
    # unconditionally, which is the wrong instruction on a bias-dominated plan -- more
    # paths tighten the term that is not binding, and on `sde_heston_call_feller`
    # 500k -> 2M paths moved the error the wrong way, 0.003647 -> 0.004019. See
    # `sde/driver._limited_by`.
    "functional_limited_by",
    # The same bias/sampling question asked of the **graded moments** rather than of a
    # declared functional, which most SDE problems do not have: which moment's `dt`
    # bias binds, how much of that moment's tolerance it is worth, and whether it is
    # worth an instruction (`sde/driver.MOMENT_BIAS_WORTH_SAYING`). Reporting only --
    # no gate reads them, deliberately, since they were added to a suite whose
    # verdicts were already measured.
    #
    # On the block and not only in the JSON for the §10h reason: the conductor's
    # retry branch reads the block, so a field the block does not carry makes the
    # rule that reads it inert in the live pipeline. `functional_limited_by` directly
    # above is the same field for the functional case and was added for the same
    # reason. Measured 2026-11-18: `sde_sis_epidemic` plan 1 and
    # `sde_wright_fisher_mutation` plan 1 both certified with 22% and 28% of their
    # variance tolerance sitting in removable `dt` bias, and the only moment the
    # kernel extrapolated was the mean, which carried 0.008% and 0.6%.
    "moment_bias_binding", "moment_bias_frac_tol", "moment_bias_actionable",
    # The accuracy seed study (`sde/driver._accuracy_seed_study`): how many seeds, the
    # median graded error over them, and the between-seed standard error of that
    # median. On the block because `ranking.seed_resolved` reads it -- a field the
    # block does not carry makes the rule that reads it inert, which is the §10h
    # reason `functional_limited_by` and the `moment_bias_*` fields above are here.
    # Unlike those, this one does change an outcome: it is what lets `accuracy` stop
    # returning None on a pool whose single-seed errors all sat inside their own
    # noise, so it moves the *ranking* (never a gate, and never `certified`).
    "accuracy_seeds", "accuracy_seed_median_rel_error", "accuracy_seed_median_se_rel",
    # The accuracy refinement (`sde/driver._accuracy_refine`): the same graded error
    # re-measured at more paths, where the graded one sat inside its own sampling
    # bar. On the block for the reason the three fields above are -- a field the
    # block does not carry makes the rule that reads it inert -- and the rule here
    # is `ranking.accuracy_is_resolved`, which `ranking.ranked_score` consults
    # before it lets a resolved accuracy gap overrule an unrunnable-check cap. Like
    # the seed study it moves the *ranking* only: no gate, no rubric row and never
    # `certified` reads it, and the graded run stays what was graded.
    "accuracy_refined_num_paths", "accuracy_refined_rel_error",
    "accuracy_refined_se_rel",
    # Roache's factor of safety on the reported error: 1.25 for a measured order,
    # 3.0 for one imported from an MMS probe (§7a). It sets the *pass* bar, not the
    # solver's quality, so the band placement divides it back out.
    "error_fs",
    "order_check", "asymptotic_source", "mc_se_rel", "resolved",
    # How far the extrapolated Dynkin residual sits from zero in its own standard
    # errors, worst test function. `dynkin_ok` is that distance against the
    # family-wise bar; manual §20 asks for the distance itself ("Report `z` in the
    # metrics") because it is what separates two plans that both clear the bar.
    "dynkin_z", "dynkin_bar", "ci_mult",
    "resolution_evidence", "agent_cap",
    # The solver the score belongs to. benchmark/verify.py recomputes it before
    # importing, so a file edited after scoring is graded as UNVERIFIED rather than
    # as the plan (findings F6).
    "solver_sha256",
    # `wall_time_s` is the whole evaluation -- the ladder, MMS, D1, the temporal
    # probe -- which manual §24 prices between 1.0x and 35x depending on evidence
    # path and which Stage-2 checks ran. Two plans on one problem can differ in it by
    # an order of magnitude for reasons that have nothing to do with their solvers,
    # so it is an evaluation budget, not a cost. `solve_time_s` is the solver's own
    # cost at the grid the error is quoted on, which is what a work-precision
    # comparison ("equally accurate within the error bars, so take the cheaper one")
    # actually needs.
    "solve_time_s", "wall_time_s",
    # Whether `solve_time_s` is CPU or wall time ("cpu" | "wall" | "mixed"). F4's
    # own guard: `ranking.cost` returns None for a pool that mixes the two, because
    # a forking solver's wall time is divided by its worker count and ranking a
    # mixed pool on cost ranks it on which measurement each plan happened to get.
    # Both drivers write it and it was not on the block, so the set `cost.pool` reads
    # was `{None}` on every pool and the guard has never fired -- found by
    # `test_ranking_inputs_are_all_on_the_metrics_block`, not by inspection, which is
    # the case for that test existing (11-sde-accuracy-fixes.md §1).
    "cost_source",
)


def _fmt(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return str(value)
        return f"{value:.3e}" if 0 < abs(value) < 1e-2 or abs(value) >= 1e4 else f"{value:.4f}"
    if isinstance(value, dict):
        import json
        return json.dumps(value, sort_keys=True)
    return str(value)


def render_block(metrics) -> str:
    """The ``<metrics>`` block, rendered from the kernel's own dict.

    The evaluator agent copies this verbatim. It does not retype it: ``review.py``
    requires the review's ``Score: N/10`` headline to equal ``metrics.score``
    exactly, and a headline can only be exact against a number that was not
    transcribed twice.
    """
    lines = ["<metrics>"]
    flat = flatten(metrics)
    for key in BLOCK_KEYS:
        if key not in flat:
            continue
        text = _fmt(flat[key])
        if text is not None:
            lines.append(f"{key}: {text}")
    lines.append("</metrics>")
    return "\n".join(lines)


def finalize(metrics, config):
    """Refresh the config record just before emitting.

    :func:`new_metrics` snapshots the config at creation, but several values are
    only decided *during* the run -- whether the two-level probe path was taken,
    which Stage-2 checks ran, how many levels the ladder ended up with. Those are
    exactly the values §12a (1) exists to record, and a snapshot taken before they
    are set records ``None`` for every one of them.
    """
    metrics["config"] = config.as_dict() if isinstance(config, Config) else dict(config)
    return metrics


def flatten(metrics) -> dict:
    """The block-level view: top-level scalars plus the promoted check outcomes."""
    flat = {k: v for k, v in metrics.items()
            if not isinstance(v, (dict, list)) or k == "agent_cap"}
    flat.update({k: v for k, v in metrics.get("checks", {}).items()})
    flat.update(metrics.get("summary") or {})
    return flat
