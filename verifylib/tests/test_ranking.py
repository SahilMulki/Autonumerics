"""The quality index and the ranking key.

The property that matters most here is the first one tested: **a component that
could not be measured never lowers a plan's standing.** Every other rule in this
repo says so -- manual §24/§25, `evaluator-pde.md`'s "a check skipped for cost never
counts against a plan", and the `not_reported` cap that already prices a missing
invariant once. An index that scored an absent component as zero would charge the
same defect twice and would make a cheap evaluation look like a bad solver.
"""

import json

import pytest

from verifylib import ranking as RK

TOL = 1e-2

# A plan with every component measurable and all of them good.
FULL = {"estimated_rel_error": 1e-8, "observed_order": 4.0, "design_order": 4,
        "scheme_family": "fd", "invariant_worst_headroom": 6.0,
        "d1_outcome": "clean", "d1_slope": 4.0, "solve_time_s": 1.0}


def sqi(summary, pool=()):
    return RK.sqi(summary, TOL, pool)[0]


# --- the renormalisation rule -------------------------------------------------

DROPS = {"order": ("observed_order", "design_order"),
         "structure": ("invariant_worst_headroom",),
         "consistency": ("d1_outcome", "d1_slope")}


def _without(name):
    return {k: v for k, v in FULL.items() if k not in DROPS[name]}


@pytest.mark.parametrize("drop", sorted(DROPS))
def test_an_unmeasurable_component_is_never_scored_zero(drop):
    """The index is the mean of what *was* measured, renormalised over those
    weights. What it must never be is the mean with a zero standing in for the
    missing one -- that charges a skipped check as a failed one, which every rule in
    this repo forbids."""
    thin = _without(drop)
    assert RK.components(thin, TOL)[drop] is None
    zeroed = sum(RK.WEIGHTS[k] * (RK.components(thin, TOL)[k] or 0.0)
                 for k in RK.CERT_COMPONENTS) / sum(RK.WEIGHTS.values())
    assert sqi(thin) > zeroed


@pytest.mark.parametrize("drop", sorted(DROPS))
def test_a_missing_component_leaves_the_mean_of_the_measured_ones(drop):
    """Stated exactly, because the weaker-sounding version is the true one: the
    index is a weighted *mean*, so dropping a component moves it toward the mean of
    the rest -- up if the missing one was below average, down if above. It is
    neither credited nor penalised against a fixed bar."""
    thin = _without(drop)
    parts = {k: v for k, v in RK.components(thin, TOL).items() if v is not None}
    expected = (sum(RK.WEIGHTS[k] * v for k, v in parts.items())
                / sum(RK.WEIGHTS[k] for k in parts))
    assert sqi(thin) == pytest.approx(expected)


def test_measured_and_poor_is_not_the_same_as_not_measured():
    poor = {**FULL, "invariant_worst_headroom": 0.0}      # passed exactly at its bar
    assert sqi(poor) < sqi(_without("structure"))
    assert RK.structure(poor) == 0.0 and RK.structure(_without("structure")) is None


def test_skipping_a_weak_check_cannot_buy_a_better_rank_than_the_score_allows():
    """The one place renormalisation could be gamed: `FULL`'s D1 slope is its
    weakest component, so an evaluation where D1 came back `unavailable` scores a
    *higher* index. That is harmless only because the architecture already prices it
    one level up -- a D1 that did not run forfeits a circularity break, so
    `score.ceiling` caps the plan at 9 where the reporting plan reaches 10, and the
    key reads `score` before it reads quality. This test is what keeps those two
    facts tied together."""
    reported = {**FULL, "d1_outcome": "slow"}     # fell, but under the design rate
    skipped = {**FULL, "d1_outcome": "unavailable"}
    assert sqi(skipped) > sqi(reported)          # the index alone prefers the skip...
    assert RK.rank_key({"kernel": {"score": 10, "provenance": "manufactured",
                                   "summary": reported}}) < \
           RK.rank_key({"kernel": {"score": 9, "provenance": "manufactured_partial",
                                   "summary": skipped}})   # ...the key does not


def test_an_index_with_nothing_measurable_is_none_not_zero():
    index, parts = RK.sqi({}, TOL)
    # `parts` carries `cost` for the report even though the index never reads it.
    assert index is None and set(parts) == set(RK.WEIGHTS) | {"cost"}


def test_the_weights_cover_exactly_the_index_components():
    """The partition is over the index's components, which since 2026-11-01 means
    cost is in neither set. The weights no longer sum to 1.0 and do not need to:
    :func:`sqi` divides by the sum of the *measured* weights, so the index is
    invariant under scaling all of them -- asserted below so that nobody
    "restores" the sum by rescaling and believes they changed something."""
    assert set(RK.WEIGHTS) == set(RK.CERT_COMPONENTS)
    assert "cost" not in RK.WEIGHTS
    assert "cost" not in RK.CERT_COMPONENTS

    base = dict(RK.WEIGHTS)
    index = sqi(FULL)
    try:
        RK.WEIGHTS.update({k: v / sum(base.values()) for k, v in base.items()})
        assert sum(RK.WEIGHTS.values()) == pytest.approx(1.0)
        assert sqi(FULL) == pytest.approx(index)
    finally:
        RK.WEIGHTS.clear()
        RK.WEIGHTS.update(base)


# --- accuracy -----------------------------------------------------------------

def test_the_heat_2d_spread_is_not_a_difference():
    """The case the rework exists for. Three second-order plans certified at
    1.010e-04, 1.019e-04 and 1.023e-04 against a 1e-2 tolerance, and the winner was
    picked on the 0.9% gap between the first two. On a log scale that gap is
    0.0005 of a point, and the plans tie."""
    errs = [1.010e-4, 1.019e-4, 1.023e-4]
    got = [RK.accuracy({"estimated_rel_error": e}, TOL) for e in errs]
    assert max(got) - min(got) < 0.001
    # ...while the fourth-order plan that never ran would separate by a third of the
    # whole scale.
    assert RK.accuracy({"estimated_rel_error": 1e-8}, TOL) - max(got) > 0.3


def test_accuracy_saturates_at_the_floor_and_bottoms_out_at_the_tolerance():
    assert RK.accuracy({"estimated_rel_error": TOL}, TOL) == pytest.approx(0.0)
    assert RK.accuracy({"estimated_rel_error": 1e-12}, TOL) == pytest.approx(1.0)
    assert RK.accuracy({"estimated_rel_error": 10 * TOL}, TOL) == pytest.approx(0.0)


def test_the_worse_horizon_and_graded_errors_win():
    """`estimated_rel_error` on a chaotic problem is the error at the reference
    horizon; the problem asks about T. The accuracy component must read the one the
    problem is graded on, never the flattering one."""
    summary = {"estimated_rel_error": 1e-9, "estimated_rel_error_T": 5e-3}
    assert RK.accuracy(summary, TOL) < RK.accuracy({"estimated_rel_error": 1e-9}, TOL)


def test_an_error_of_exactly_zero_is_unmeasured_not_perfect():
    """`baseline_select.looks_n_independent`'s shape: a solver computing on its own
    internal grid differs between N and 2N only by interpolation round-off, so the
    ladder reports 0.0. Under the old key that sorted *ahead* of every honestly
    measured plan."""
    assert RK.accuracy({"estimated_rel_error": 0.0}, TOL) is None


def test_an_sde_error_snaps_up_to_its_confidence_half_width():
    """Two plans whose moment errors differ by less than the Monte-Carlo noise are
    tied, and ranking them apart reads the seed. §14 makes every comparison at
    `ci_mult` standard errors; so does this."""
    a = {"estimated_rel_error": 2e-3, "mc_se_rel": 5e-3, "ci_mult": 2.0}
    b = {"estimated_rel_error": 8e-3, "mc_se_rel": 5e-3, "ci_mult": 2.0}
    assert RK.accuracy(a, 0.1) == RK.accuracy(b, 0.1)      # both snap to 1e-2
    assert RK.uncertainty(a) == pytest.approx(1e-2)
    # With no sampling error there is nothing to snap to, and the two separate.
    bare = {k: v for k, v in a.items() if k != "mc_se_rel"}
    assert RK.uncertainty(bare) is None


# --- order fidelity -----------------------------------------------------------

def test_order_charges_a_shortfall_and_never_an_overshoot():
    """Reversed 2026-11-05 (11-sde-accuracy-fixes.md §3). This asserted the opposite
    -- that a 2nd-order scheme measuring 4.0 scores 0.0, because a ladder outside its
    asymptotic range is not a better ladder.

    That is true and it is not this component's to charge. `richardson.guards`'
    `p_sane` already refuses to call such a ladder asymptotic and the *score* pays for
    it there, where an acceptance criterion can see the result; repeating the charge in
    the rank key punishes one reading twice and does it where nothing looks. What the
    two-sided distance measured in practice was distance from a **pass bar**, and a
    scheme is not better for landing on its floor exactly -- see
    `test_an_sde_converging_faster_than_its_floor_is_not_marked_down` for the pool
    where that cost the selection.
    """
    at = {"observed_order": 2.0, "design_order": 2, "scheme_family": "fd"}
    under = {**at, "observed_order": 1.0}
    assert RK.order(at) == pytest.approx(1.0)
    # Overshoot: capped at the ceiling, not charged, however far above it goes.
    assert RK.order({**at, "observed_order": 3.0}) == pytest.approx(1.0)
    assert RK.order({**at, "observed_order": 4.0}) == pytest.approx(1.0)
    # A shortfall is still charged, in proportion, and that is the whole point.
    assert RK.order(under) == pytest.approx(0.5)
    assert RK.order({**at, "observed_order": 0.0}) == pytest.approx(0.0)


def test_a_spectral_scheme_has_no_order_to_be_faithful_to():
    """Its error is not C*h^p, and its declared `spatial_order` is a D1 stencil hint
    rather than a rate -- `pde_kdv_zabusky_kruskal`'s plan 1 declares 8 and says the
    observed ladder order will be ~4. Comparing the two marked both spectral plans
    below the FD plans while their errors were five decades better."""
    spec = {"observed_order": 5.45, "design_order": 8, "scheme_family": "spectral"}
    assert RK.order(spec) is None
    assert RK.order({**spec, "observed_order": 12.0}) is None


def test_an_sde_at_or_above_its_expected_strong_order_scores_the_ceiling():
    """Also reversed 2026-11-05. This asserted `order(high) < order(em)` -- that a
    strong order of 0.89 against an expectation of 0.5 ranked *below* one of exactly
    0.5. The two-sided reading it encoded was itself a correction of a sign error that
    had sorted +0.39 ahead of 0.00, so the direction was right and the destination was
    one step too far: the fix for "distance from the correct answer, with the sign
    wrong" is a shortfall, not a distance."""
    em = {"kind": "sde", "observed_order": 0.5, "order_floor": 0.5, "design_order": 0.5}
    assert RK.order(em) == pytest.approx(1.0)
    assert RK.order({**em, "observed_order": 0.89}) == pytest.approx(1.0)
    assert RK.order({**em, "observed_order": 0.25}) == pytest.approx(0.5)


def test_a_waived_order_check_is_not_measurable():
    waived = {"observed_order": 0.1, "design_order": 4, "order_check": "waived_chaotic"}
    assert RK.order(waived) is None


def test_an_undeclared_design_order_is_not_guessed():
    """Inferring a design order from a plan's slug would let a plan rename itself
    into a better rank. Measured across `workspace/`, 82 of 104 plans declare none."""
    assert RK.order({"observed_order": 4.0, "scheme_family": "fd"}) is None


# --- structure, consistency, cost ---------------------------------------------

def test_structure_reads_headroom_not_raw_drift():
    """Raw drifts of different invariants are not on one scale, which is why the
    proposed `max invariant drift` key could not have worked."""
    assert RK.structure({"invariant_worst_headroom": 3.0}) == pytest.approx(1.0)
    assert RK.structure({"invariant_worst_headroom": 0.0}) == pytest.approx(0.0)
    assert RK.structure({"invariant_max_drift": 1e-16}) is None   # not the comparable form


def test_consistency_is_a_slope_never_a_magnitude():
    """Manual §25 puts a residual reported as a magnitude on the never-happen list;
    §26 explains there can be no calibrated threshold for one."""
    fast = {"d1_outcome": "clean", "d1_slope": 4.0, "design_order": 4}
    slow = {"d1_outcome": "slow", "d1_slope": 1.0, "design_order": 4}
    assert RK.consistency(fast) > RK.consistency(slow)
    for skipped in ("unresolved", "unavailable"):
        assert RK.consistency({"d1_outcome": skipped, "d1_slope": 0.1}) is None
    # `clean` with no finite slope is the round-off floor: the best outcome.
    assert RK.consistency({"d1_outcome": "clean", "design_order": 4}) == 1.0


def test_the_sde_consistency_component_inverts_the_dynkin_distance():
    near = {"dynkin_z": 0.2, "dynkin_bar": 2.43}
    far = {"dynkin_z": 2.4, "dynkin_bar": 2.43}
    assert RK.consistency(near) > RK.consistency(far)
    assert RK.consistency(far) == pytest.approx(0.0123, abs=1e-3)


def test_cost_is_pool_relative_and_undefined_for_a_singleton():
    pool = [{"solve_time_s": 0.1}, {"solve_time_s": 1.0}, {"solve_time_s": 10.0}]
    assert RK.cost(pool[0], pool) == pytest.approx(1.0)
    assert RK.cost(pool[-1], pool) == pytest.approx(0.0)
    assert RK.cost(pool[1], pool) == pytest.approx(0.5)      # log-scaled midpoint
    assert RK.cost(pool[0], pool[:1]) is None


def test_cost_reads_the_solver_not_the_evaluation():
    """`wall_time_s` bundles the ladder, MMS, D1 and the temporal probe, which §24
    prices between 1.0x and 35x by evidence path. Measured on
    `pde_heat_1d/3-fd4-rk4`: solve 0.28 s against evaluation 1.20 s."""
    pool = [{"wall_time_s": 1.0}, {"wall_time_s": 30.0}]
    assert RK.cost(pool[0], pool) is None


# --- the key ------------------------------------------------------------------

def _entry(score, provenance, **summary):
    return {"kernel": {"score": score, "provenance": provenance,
                       "summary": {"solve_time_s": 1.0, **summary}}}


def test_score_and_provenance_outrank_quality():
    """They are claims about what was *established*, not measures of quality. A
    weighted sum must never trade a validated-analytic 9 against a
    self-convergence 10 -- averaging that away is exactly what the provenance
    vocabulary exists to prevent."""
    weak_ten = _entry(10, "self_convergence", estimated_rel_error=TOL)
    strong_nine = _entry(9, "analytic", estimated_rel_error=1e-12)
    assert RK.rank_key(weak_ten) < RK.rank_key(strong_nine)
    # ...and within one score, provenance still leads.
    assert RK.rank_key(_entry(10, "analytic", estimated_rel_error=TOL)) < \
           RK.rank_key(_entry(10, "manufactured", estimated_rel_error=1e-12))


def test_quality_decides_a_tie_that_used_to_be_decided_on_noise():
    tied = [_entry(10, "analytic", estimated_rel_error=e) for e in (1.010e-4, 1.023e-4)]
    better = _entry(10, "analytic", estimated_rel_error=1e-8)
    pool = [e["kernel"]["summary"] for e in (*tied, better)]
    ranked = sorted([*tied, better], key=lambda e: RK.rank_key(e, pool))
    assert ranked[0] is better


def test_a_genuine_tie_is_reported_as_a_tie_and_not_given_to_the_faster_plan():
    """The inversion of what this used to assert, and the point of the 2026-11-01
    change. Two plans equally accurate within their own error bars, one a hundred
    times faster: the ranker must say they are indistinguishable rather than ship
    the quick one. Cost does not measure whether a plan is right, so it does not
    get to choose between plans -- and a tiebreak is the most decisive form of
    choosing there is.

    What replaced it: `solve_time_s` is still measured and still reported in the
    pool's `cost` column, so a reader who cares about their own budget has the
    number. They just are not handed it as a verdict."""
    fast = _entry(10, "analytic", estimated_rel_error=1.010e-4, solve_time_s=0.1)
    slow = _entry(10, "analytic", estimated_rel_error=1.010e-4, solve_time_s=10.0)
    pool = [fast["kernel"]["summary"], slow["kernel"]["summary"]]
    assert RK.rank_key(fast, pool) == RK.rank_key(slow, pool)
    assert RK.decided_by(fast, slow, pool) == "tie"
    assert "solve_time_s" not in RK.RANK_KEYS

    # ...and the 100x difference is still visible as a diagnostic.
    assert RK.cost(pool[0], pool) == pytest.approx(1.0)
    assert RK.cost(pool[1], pool) == pytest.approx(0.0)


def test_an_unscored_entry_sorts_last():
    assert RK.rank_key({}) > RK.rank_key(_entry(1, "none"))


def test_every_component_stays_inside_the_unit_interval():
    """Whatever a driver hands it -- including values no real run produces."""
    wild = {"estimated_rel_error": 1e-300, "observed_order": 1e6, "design_order": 1,
            "scheme_family": "fd", "invariant_worst_headroom": 1e6,
            "d1_outcome": "clean", "d1_slope": -50.0, "solve_time_s": 1e-9,
            "dynkin_z": float("inf")}
    pool = [wild, {"solve_time_s": 1e9}]
    for name, value in RK.components(wild, TOL, pool).items():
        assert value is None or 0.0 <= value <= 1.0, (name, value)
    index, _ = RK.sqi(wild, TOL, pool)
    assert index is None or 0.0 <= index <= 1.0


# --- the `rank` command -------------------------------------------------------

def _plan(tmp_path, name, block):
    plan = tmp_path / "plans" / name
    plan.mkdir(parents=True)
    lines = "\n".join(f"{k}: {v}" for k, v in block.items())
    (plan / "SOLUTION.md").write_text(f"<metrics>\n{lines}\n</metrics>\n")
    return plan


def test_rank_command_orders_a_workspace_and_names_its_missing_inputs(tmp_path, capsys):
    """It reads blocks; it never re-runs a solver. A block written before a field
    existed has to be visible as such, or the table prints a confident order over
    columns of dashes."""
    from verifylib import cli
    _plan(tmp_path, "1-slow", {"score": 10, "provenance": "analytic",
                               "estimated_rel_error": "1.010e-04", "solve_time_s": 10.0})
    _plan(tmp_path, "2-fast", {"score": 10, "provenance": "analytic",
                               "estimated_rel_error": "1.023e-04", "solve_time_s": 0.1})
    assert cli.main(["rank", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    # The 2026-11-01 change, in the smallest case that shows it. `1-slow` is the
    # more accurate plan (1.010e-04 against 1.023e-04) and takes 100x as long. With
    # cost in the index at weight 0.10 its 0.000 against `2-fast`'s 1.000 was worth
    # more than the accuracy gap, so the index read 0.332 against 0.333 the other
    # way and the command printed `best: 2-fast` -- the speed did not break a tie,
    # it *created* one and then won it. With cost out of the index the accuracy
    # decides, as it always should have.
    assert "best: 1-slow" in out
    assert "decided_by: sqi" in out
    assert "order, structure" in out          # neither block carries those inputs
    # The 100x is still printed, as a diagnostic rather than a verdict.
    assert "cost" in out and "10.000" in out


def test_rank_command_reports_json_and_refuses_an_empty_workspace(tmp_path, capsys):
    from verifylib import cli
    assert cli.main(["rank", str(tmp_path)]) == 1
    _plan(tmp_path, "1-only", {"score": 9, "provenance": "manufactured_partial",
                               "estimated_rel_error": "1e-6"})
    assert cli.main(["rank", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ranking"][0]["plan"] == "1-only"
    assert payload["ranking"][0]["components"]["cost"] is None    # a pool of one


def test_an_sde_converging_faster_than_its_floor_is_not_marked_down():
    """[REV 34] / [REV 43] / D12, and its conclusion reversed 2026-11-05.

    Those revisions made the band *conditional*: `crn.guards` computed `strong_band`
    and `ranking.order` read it off `summary["order_band"]`, so there was one rule and
    three call sites. The rule was right and the condition never fired, for two
    independent reasons found by measurement (11-sde-accuracy-fixes.md §3). On
    `sde_hhw_call_corr` the spec *declares* `expected_strong_order: 0.5` and the plans
    declare `scheme_family: euler-maruyama`, so D12 correctly reads the floor as
    declared and keeps the band two-sided -- and `order_band` was not in `BLOCK_KEYS`,
    so a one-sided verdict could not have reached the ranker either way.

    The pool that settled it: three Euler-Maruyama schemes reading 1.0078, 0.9924 and
    1.0054 against a declared floor of 0.5, scored 0.0000 / 0.0152 / 0.0000 -- the plan
    furthest *below* 1.0 winning, against true harness errors of 0.0474, 0.7445 and
    0.5017. So the component was anti-correlated with quality, which it is on any
    problem whose floor sits under the scheme's real rate.

    One side, unconditionally, and `order_band` is now reported rather than read.
    """
    em = {"kind": "sde", "observed_order": 0.986, "order_floor": 0.5, "design_order": 0.5}
    assert RK.order(em) == pytest.approx(1.0)
    # And it does not matter which band the guard applied, because nothing reads it.
    for band in ("two-sided", "one-sided (scheme family undeclared in the plan)", None):
        assert RK.order({**em, "order_band": band}) == pytest.approx(1.0)
    # A genuine shortfall is still charged -- an order near zero is a solver that
    # ignores the increments it was handed, and that is the defect the check is for.
    assert RK.order({**em, "observed_order": 0.1}) == pytest.approx(0.2, abs=0.01)
    # The B06 pool, in the order the component now puts it: no inversion left.
    pool = [1.0078, 0.9924, 1.0054]
    assert [RK.order({**em, "observed_order": p}) for p in pool] == [1.0, 1.0, 1.0]


def test_an_abstained_sde_order_is_not_ranked_on():
    """D8's abstention, one layer up. `crn.guards` returns `orders_ok: "unresolved"`
    when the estimate's own error bar admits more than the band; ranking a plan on a
    number the kernel just declined to gate on would reintroduce the defect where no
    criterion looks."""
    abstained = {"kind": "sde", "observed_order": 2.73, "order_floor": 1.0,
                 "design_order": 1.0, "order_check": "unresolved"}
    assert RK.order(abstained) is None
    assert RK.order({**abstained, "order_check": "true"}) is not None


# --- the pool-relative order reading (plan-sciml-benchmark.md 10l, 10m, 10o) ---


def _sde_plan(order_, se, floor=1.0, headroom=0.3):
    return {"kind": "sde", "observed_order": order_, "observed_order_se": se,
            "order_floor": floor, "design_order": floor, "order_check": "true",
            "invariant_worst_headroom": headroom}


def test_a_pool_where_every_plan_clears_its_floor_is_read_against_the_pool():
    """`sde_sciml_nltest`, the 622x pool, as the component sees it (10l).

    `order` measures a shortfall against `order_floor`, so where every plan clears
    its own floor it returns 1.0 for all of them and the pool's best plan ties its
    worst -- even though the raw rates rank the pool exactly as the harness does in
    all three positions. With the pool, the rates are read against the best one
    anyone demonstrated on the problem instead.
    """
    pool = [_sde_plan(0.9650, 0.0313, 0.5), _sde_plan(0.9981, 0.00034, 1.0),
            _sde_plan(1.5851, 0.0438, 0.5)]

    assert [RK.order(s) for s in pool] == [1.0, 0.9981, 1.0], (
        "without a pool, nothing changes -- and this is the defect")

    with_pool = [RK.order(s, pool) for s in pool]
    assert with_pool[2] == 1.0, "the best rate demonstrated here anchors the scale"
    assert with_pool[0] < 1.0 and with_pool[1] < 1.0, with_pool


def test_a_certification_never_reads_a_sibling_plans_order_study():
    """The rule the signature enforces: `sqi_cert` passes no pool.

    An index a certification depends on must not move because another plan was added
    to the pool. That is why the pool argument is opt-in rather than threaded
    everywhere, and it is pinned here because the failure would be silent -- a
    certified score that changes when a sibling is re-run.
    """
    pool = [_sde_plan(0.9650, 0.0313, 0.5), _sde_plan(1.5851, 0.0438, 0.5)]
    alone = RK.sqi_cert(pool[0], 1e-2)
    assert RK.order(pool[0], pool) < RK.order(pool[0]), (
        "the pool reading is strictly lower here, so a leak would be visible")
    assert RK.sqi_cert(pool[0], 1e-2) == alone


def test_the_pool_reading_stands_down_on_a_real_shortfall():
    """Guard 1. A plan genuinely short of its floor is a finding about that plan, and
    is not overruled by what the rest of the pool managed. The band is the gate's own
    `crn.STRONG_BAND`, not exact equality: every shortfall recorded across the 18
    pools is inside it, and testing `min(...) == 1.0` instead excluded a pool on a
    0.00195 miss (10l).
    """
    pool = [_sde_plan(0.9650, 0.0313, 0.5), _sde_plan(1.5851, 0.0438, 0.5),
            _sde_plan(0.40, 0.01, 1.0)]
    assert [RK.order(s, pool) for s in pool] == [RK.order(s) for s in pool]


def test_the_pool_reading_needs_the_top_two_resolved_by_the_separation_floor():
    """Guard 2 and `MIN_ORDER_SEPARATION`, which is the one number here chosen rather
    than measured, and the reason is in its own docstring.

    `sde_sciml_linear_ito`'s top two read 0.98647 +/- 0.0096 and 0.98312 +/- 0.0150 --
    0.0033 apart against a combined standard error of 0.0178 -- and the **lower** of
    them is that pool's best plan by the harness's own measurement. Firing there
    would undo 10k. `sde_sciml_stiffquad_mild`'s 3.6 sigma is the other side of the
    line: resolved, but not by enough to overrule `structure`, and the shipped ranker
    already gets that pool right without this rule.
    """
    unresolved = [_sde_plan(0.48040, 0.01523, 0.5), _sde_plan(0.98647, 0.00960, 1.0),
                  _sde_plan(0.98312, 0.01504, 0.5)]
    assert [RK.order(s, unresolved) for s in unresolved] == [
        RK.order(s) for s in unresolved], "0.2 sigma apart"

    # M06's shape: 3.6 sigma, which this floor declines and a 2-sigma one would take.
    thin = [_sde_plan(0.7527756, 9.7e-03, 0.5), _sde_plan(1.0025352, 2.3e-04, 1.0),
            _sde_plan(1.0068032, 1.2e-03, 1.0)]
    assert [RK.order(s, thin) for s in thin] == [RK.order(s) for s in thin], (
        "3.6 sigma is inside the separation floor")

    # And M02's: ~3200 sigma, which it takes.
    wide = [_sde_plan(1.000709, 3.4977e-08), _sde_plan(2.0003835, 7.2051e-08),
            _sde_plan(1.9999994, 9.7584e-08)]
    assert [RK.order(s, wide) for s in wide] == [0.0, 1.0, 0.0], (
        "a separation of thousands of sigma is not a tie, whatever its magnitude")


def test_the_shortfall_is_scaled_in_standard_errors_not_in_the_orders_magnitude():
    """The correction 10o made to 10m's reading, and the whole reason this scale.

    `sde_sciml_additive`'s top two are 2.0003835 and 1.9999994: about 3200 combined
    standard errors apart and 2.46x apart by the harness. Scaled by the orders' own
    magnitude the component maps them to 1.0 and 0.999808, and `structure` at weight
    0.20 outvotes `order` at weight 0.25 by far more than the 0.000192 of signal it
    was handed -- the index misses by 0.00062. Scaled in standard errors it does not.
    """
    wide = [_sde_plan(1.000709, 3.4977e-08), _sde_plan(2.0003835, 7.2051e-08),
            _sde_plan(1.9999994, 9.7584e-08)]
    magnitude = 1.0 - max(0.0, 2.0003835 - 1.9999994) / 2.0003835
    assert round(magnitude, 6) == 0.999808, "what the magnitude scale would give"
    assert RK.order(wide[2], wide) == 0.0, "and what the significance scale gives"

    index = RK.sqi(wide[2], 1e-2, wide,
                   keys=RK.comparable_keys(1e-2, wide))[0]
    best = RK.sqi(wide[1], 1e-2, wide, keys=RK.comparable_keys(1e-2, wide))[0]
    assert best > index, "so the pool's best plan now has the higher index"


def test_an_sde_plan_that_declared_no_family_still_reaches_the_pool_reading():
    """The bug that shipped the rule inert on half the pools it was for (10o).

    `order`'s SDE branch tests the **plan's** `kind`/`scheme_family`, and on
    `sde_sciml_additive` two of three plans declare neither -- including the pool's
    best. Hooked inside that branch, the pool reading was unreachable for exactly the
    plans it had to compare. A pool is one problem, so the SDE test is the pool's.
    """
    undeclared = {"observed_order": 1.9999994, "observed_order_se": 9.7584e-08,
                  "order_floor": 1.0, "design_order": 1.0, "order_check": "true",
                  "invariant_worst_headroom": 0.3}
    pool = [_sde_plan(1.000709, 3.4977e-08),
            {**undeclared, "observed_order": 2.0003835,
             "observed_order_se": 7.2051e-08},
            undeclared]
    assert RK.order(undeclared) == 1.0, "on its own it reaches the generic branch"
    assert RK.order(undeclared, pool) == 0.0, (
        "in an SDE pool it reaches the comparison")
    assert not RK._is_sde(undeclared) and RK._is_sde(pool[0]), (
        "and it is the sibling's declaration that carries it, never a slug")


# --- the kernel refuses a winner; the ranker now refuses too (H08, 2026-11-30) ------

def _plan_dir(root, name, *, score, certified, provenance, sqi_bait, disagrees_with=None):
    """A plan on disk the way `cli._rank` reads one: an agent-written `<metrics>`
    block in SOLUTION.md plus the kernel-written evaluation.json beside it."""
    d = root / "plans" / name
    d.mkdir(parents=True)
    metrics = {"kind": "sde", "score": float(score), "certified": certified,
               "provenance": provenance, "estimated_rel_error": sqi_bait,
               "error_is_estimate": True, "mc_se_rel": 0.05, "resolved": False,
               "observed_order": 1.0, "order_floor": 0.5, "design_order": 1.0,
               "invariants_ok": True, "constraints_ok": True, "functionals_ok": True}
    body = "\n".join(f"{k}: {str(v).lower() if isinstance(v, bool) else v}"
                     for k, v in metrics.items())
    (d / "SOLUTION.md").write_text(
        "# plan\n\n<metrics>\n" + body + "\n</metrics>\n", encoding="utf-8")
    evaluation = {"plan": name, "score": 8 if disagrees_with else score,
                  "certified": certified, "provenance": provenance,
                  "agreement": {"agreement": None, "disagreement": (
                      {"other": disagrees_with, "other_family": "other", "agree": False,
                       "rel_diff": 0.47, "tol": 0.1, "different_family": True}
                      if disagrees_with else None)},
                  "certification": {"bound_by": "cross_plan_disagreement"
                                    if disagrees_with else "rubric"}}
    (d / "evaluation.json").write_text(json.dumps(evaluation), encoding="utf-8")
    return d


def test_the_ranker_refuses_a_winner_the_kernel_refused(tmp_path, capsys):
    """H08: the kernel capped all three plans on `cross_plan_disagreement` --
    "Neither plan may be declared a winner until a third family or a refine cycle
    breaks the tie" -- and the ranker declared one anyway, picking the plan the
    harness measured as the *least* accurate of the three (0.061 against 0.020).

    The cause is a signal that never arrived: the disagreement is kernel-written into
    `evaluation.json`, while the ranker read the agent-written `<metrics>` block,
    which carries the pre-cap rubric score and no agreement field at all. All three
    plans reached the ranker as "score 9, nothing amiss"."""
    from verifylib import cli
    _plan_dir(tmp_path, "1-a", score=9, certified=False, provenance="manufactured_partial",
              sqi_bait=0.002, disagrees_with="2-b")
    _plan_dir(tmp_path, "2-b", score=9, certified=False, provenance="manufactured_partial",
              sqi_bait=0.009, disagrees_with="1-a")
    assert cli._rank(str(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "best: NONE" in out
    assert "cross_plan_disagreement (no winner)" in out
    assert "REFUSED" in out
    assert "do not ship the top row" in out


def test_a_certified_plan_breaks_the_tie_and_a_winner_is_named(tmp_path, capsys):
    """The cap's own escape clause: a third family or a refine cycle *can* break it.
    Where some plan in the pool certified, the refusal must lift -- otherwise the fix
    would make every disagreeing pool permanently unrankable."""
    from verifylib import cli
    _plan_dir(tmp_path, "1-a", score=9, certified=False, provenance="manufactured_partial",
              sqi_bait=0.009, disagrees_with="2-b")
    _plan_dir(tmp_path, "2-b", score=10, certified=True, provenance="analytic",
              sqi_bait=0.001, disagrees_with="1-a")
    assert cli._rank(str(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "best: NONE" not in out and "REFUSED" not in out
    assert "best: 2-b" in out


def test_an_agreeing_pool_is_unaffected(tmp_path, capsys):
    """The regression guard: no disagreement recorded, so nothing changes."""
    from verifylib import cli
    _plan_dir(tmp_path, "1-a", score=9, certified=False, provenance="manufactured_partial",
              sqi_bait=0.009)
    _plan_dir(tmp_path, "2-b", score=9, certified=False, provenance="manufactured_partial",
              sqi_bait=0.001)
    assert cli._rank(str(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "REFUSED" not in out and "best: NONE" not in out


def test_the_refusal_is_machine_readable(tmp_path, capsys):
    """The conductor reads this command's output. A refusal an agent has to notice in
    prose is weaker than one it can key on, so --json carries it as a field."""
    from verifylib import cli
    _plan_dir(tmp_path, "1-a", score=9, certified=False, provenance="manufactured_partial",
              sqi_bait=0.002, disagrees_with="2-b")
    _plan_dir(tmp_path, "2-b", score=9, certified=False, provenance="manufactured_partial",
              sqi_bait=0.009, disagrees_with="1-a")
    assert cli._rank(str(tmp_path), as_json=True) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["winner_refused"] is True
    assert doc["any_plan_certified"] is False
    assert {p["plan"] for p in doc["disagreeing_pairs"]} == {"1-a", "2-b"}


def test_the_metrics_block_alone_cannot_see_the_disagreement(tmp_path):
    """Pins the *cause*, not just the symptom: with evaluation.json removed the pool
    looks unanimous, which is exactly what the ranker saw on H08. If a later change
    makes the block carry the agreement, this test should be updated deliberately
    rather than silently passing on a different mechanism."""
    from verifylib import ranking
    from verifylib.review import parse_metrics
    d = _plan_dir(tmp_path, "1-a", score=9, certified=False,
                  provenance="manufactured_partial", sqi_bait=0.002, disagrees_with="2-b")
    block = parse_metrics((d / "SOLUTION.md").read_text(encoding="utf-8"))
    assert block["score"] == 9.0, "the agent's block carries the PRE-cap score"
    assert not any("agree" in k for k in block), "and no agreement field at all"
    assert "bound_by" not in block, "nor what the kernel bounded the score by"
    blind = [{"plan": "1-a", "kernel": {"certified": False}, "evaluation": {}}]
    assert ranking.unbroken_disagreement(blind) == ([], False)
    seeing = [{"plan": "1-a", "kernel": {"certified": False},
               "evaluation": json.loads((d / "evaluation.json").read_text())}]
    pairs, certified = ranking.unbroken_disagreement(seeing)
    assert len(pairs) == 1 and certified is False


def test_the_pool_reading_stands_down_where_any_plan_measured_its_accuracy():
    """Guard 0, and the defect it closes -- `sde_langevin_baoab` and its hardened twin.

    `accuracy` is senior to `order`, and the pool-relative reading is a subordinate
    component being amplified from an all-1.0 tie into a 1.0-vs-0.0 verdict. That is
    admissible only where accuracy is the pool's *missing* evidence, not where it was
    measured and simply disagrees. `cost_admissible` already argues the rule for
    `cost`; this is the same transplant 10l named for `structure`.

    The shape is the recorded langevin pool's: three plans at 1.0034 / 1.0173 /
    1.1171, the last a declared `euler-maruyama` overshooting its own design rate of
    1.0 by 90 standard errors, which SS19 calls noise. Before this guard the component
    read 0.0 / 0.0 / 1.0 and handed the pool to the plan whose measured accuracy was
    the *worst* of the three.
    """
    pool = [_sde_plan(1.0034208, 0.0108090), _sde_plan(1.0173041, 0.0108336),
            _sde_plan(1.1170936, 0.0012857)]
    assert [RK.order(s, pool) for s in pool] == [0.0, 0.0, 1.0], (
        "without accuracy in the pool this is guard 2's business and it fires")

    # The same pool, with the accuracy comparison actually made -- and made in the
    # direction that matters: the plan the order reading favours is the least accurate.
    for summary, err in zip(pool, (1.1688e-03, 5.0e-03, 3.1876e-02), strict=True):
        summary["estimated_rel_error"] = err
        summary["mc_se_rel"] = 1.0e-04
    assert [RK.order(s, pool) for s in pool] == [RK.order(s) for s in pool], (
        "a measured accuracy is not overruled by a pool-relative order reading")

    # And it is `any`, not `all`: the recorded pool measured accuracy on two plans of
    # three, which is still a comparison partly made.
    del pool[1]["estimated_rel_error"], pool[1]["mc_se_rel"]
    assert [RK.order(s, pool) for s in pool] == [RK.order(s) for s in pool]


def test_guard_zero_leaves_the_two_pools_the_rule_was_shipped_for_alone():
    """The other side of guard 0: it must not cost 10l its repair.

    `sde_sciml_nltest` (the 622x pool) and `sde_sciml_additive` both have accuracy
    **unavailable on every plan** -- which is precisely why the order study was the
    only accuracy evidence they had -- so the guard stands down and the pool-relative
    reading is unchanged. Measured across both corpora, `rank_study` regret is
    byte-identical before and after this change on all 18 recorded pools.
    """
    nltest = [_sde_plan(0.9650, 0.0313, 0.5), _sde_plan(0.9981, 0.00034, 1.0),
              _sde_plan(1.5851, 0.0438, 0.5)]
    assert [RK.order(s, nltest) for s in nltest] == [0.0, 0.0, 1.0]

    additive = [_sde_plan(1.000709, 3.4977e-08), _sde_plan(2.0003835, 7.2051e-08),
                _sde_plan(1.9999994, 9.7584e-08)]
    assert [RK.order(s, additive) for s in additive] == [0.0, 1.0, 0.0]


# --- a cap that is not a finding about the solver ------------------------------
#
# `rank_key`'s score-first rule is right wherever the cap is a finding and wrong
# where the cap records a check that *could not run*: there the score reports an
# absence of evidence, and letting an absence outrank a resolved measurement of
# accuracy is how `sde_localised_stiff_rational` shipped a plan carrying 185x the
# error of one the pool already held (wc3, 2026-12-06, 16/16 seeds, p < 0.001).
# These tests pin both halves: that the softening fires on an unrunnable cap, and
# that it refuses to fire on anything less than a resolved accuracy gap.

UNRUNNABLE = ("every checked moment is within tolerance and the Monte Carlo is "
              "resolved, but the generator check could not run -- uncertified, "
              "not suspect")
A_FINDING = ("the declared invariant drifted past its gate, so the plan is "
             "suspect on a check that ran")

# Resolved accuracy: the estimate is ten times its own standard error, so the
# number locates the error rather than bounding it.
RESOLVED = {**FULL, "estimated_rel_error": 1e-3, "mc_se_rel": 1e-4}
# The wc3 G03 configuration: the estimate sits 339x inside its own bar.
UNRESOLVED = {**FULL, "estimated_rel_error": 6.82e-06, "mc_se_rel": 2.31e-03}


def _cap_entry(score, summary, caps):
    return {"kernel": {"score": score, "provenance": "manufactured",
                       "summary": summary},
            "evaluation": {"certification": {"caps": caps}}}


def _capped(score, reason, summary):
    return _cap_entry(score, summary,
                      [{"source": "rubric", "score": score, "reason": reason},
                       {"source": "certification", "score": 10,
                        "reason": "a surrogate passed its trust guard"}])


def test_an_unrunnable_cap_does_not_outrank_a_resolved_accuracy_gap():
    capped = _capped(9, UNRUNNABLE, RESOLVED)
    assert RK.ranked_score(capped) == (10.0, 9.0)
    # ...and the rank is then decided on quality, not on the 10-vs-9.
    better = _capped(9, UNRUNNABLE, {**RESOLVED, "estimated_rel_error": 1e-8,
                                     "mc_se_rel": 1e-10})
    assert RK.decided_by(better, capped) == "sqi"


def test_a_cap_that_is_a_finding_still_outranks_the_index():
    """The half of score-first that must not move. A check that *ran* and failed is
    evidence about the solver, and `rank_key`'s docstring is right about it: a
    weighted mean must never trade that away."""
    found = _capped(9, A_FINDING, RESOLVED)
    assert RK.ranked_score(found) == (9.0, None)
    assert RK.rank_key(_capped(10, A_FINDING, FULL)) < RK.rank_key(found)


def test_an_unresolved_accuracy_gap_leaves_the_cap_in_charge():
    """The guard, and the reason change 3 needed change 4. On the wc3 G03 pool as
    recorded, both plans' errors sit 4x and 339x inside their own sampling bars, so
    there is no measured gap for the index to overrule a cap with -- and the rule
    correctly declines to flip it."""
    assert RK.ranked_score(_capped(9, UNRUNNABLE, UNRESOLVED)) == (9.0, None)
    assert not RK.accuracy_is_resolved(UNRESOLVED)
    assert RK.accuracy_is_resolved(RESOLVED)


def test_a_refined_estimate_is_what_the_resolution_test_reads():
    """`sde/driver._accuracy_refine` re-measures the same error at more paths. Where
    it did, that pair is the one the gap is judged on -- otherwise the refinement
    buys nothing it was spent on."""
    refined = {**UNRESOLVED, "accuracy_refined_rel_error": 1e-3,
               "accuracy_refined_se_rel": 1e-4,
               "accuracy_refined_num_paths": 102_400_000}
    assert RK.accuracy_is_resolved(refined)
    assert RK.ranked_score(_capped(9, UNRUNNABLE, refined)) == (10.0, 9.0)


def test_a_seed_resolved_plan_at_the_floor_counts_as_resolved():
    """`accuracy`'s own argument, applied here: over k seeds the sampling term is
    divided by sqrt(k) and the bias is not, so an error inside its bar stops being
    ignorance and becomes "this plan is at the floor its path count allows". A
    single run's `mc_se_rel` must not veto that."""
    seeded = {**UNRESOLVED, "accuracy_seeds": 16,
              "accuracy_seed_median_rel_error": 3.3e-04,
              "accuracy_seed_median_se_rel": 1.2e-04}
    assert RK.accuracy_is_resolved(seeded)


def test_a_pool_read_on_bounds_is_not_a_resolved_gap():
    """Two upper bounds do not establish which error is smaller, however far apart
    they are -- which is why `accuracy_on_bounds` exists. A cap keeps its authority
    over a pool the kernel could only bound."""
    pool = [UNRESOLVED, RESOLVED]            # one bounded, one located
    assert RK.accuracy_on_bounds(pool, TOL)
    assert RK.accuracy_is_resolved(RESOLVED)                 # on its own, resolved
    assert not RK.accuracy_is_resolved(RESOLVED, TOL, pool)  # in this pool, bounded
    assert RK.ranked_score(_capped(9, UNRUNNABLE, RESOLVED), TOL, pool) == (9.0, None)


def test_the_next_cap_up_binds_not_ten():
    """A second, genuine cap below the unrunnable one still holds the plan down."""
    both = _cap_entry(8, RESOLVED, [
        {"source": "rubric", "score": 8, "reason": UNRUNNABLE},
        {"source": "memory", "score": 9, "reason": "peak memory was 2.1x the ceiling"},
        {"source": "certification", "score": 10, "reason": "trust guard passed"}])
    assert RK.ranked_score(both) == (9.0, 8.0)


def test_softening_never_touches_the_recorded_score_or_certified():
    capped = _capped(9, UNRUNNABLE, RESOLVED)
    RK.rank_key(capped)
    assert capped["kernel"]["score"] == 9
    assert "certified" not in capped["kernel"] or not capped["kernel"]["certified"]


def test_an_entry_with_no_caps_recorded_ranks_on_its_score():
    """Every caller that predates `evaluation.json` -- and `benchmark/rank_study.py`,
    which builds entries from a results file -- reaches `rank_key` with no caps. The
    key must be byte-identical for them."""
    bare = {"kernel": {"score": 9, "provenance": "manufactured", "summary": RESOLVED}}
    assert RK.ranked_score(bare) == (9.0, None)
    assert RK.rank_key(bare)[1] == -9.0
