"""The pathwise accuracy axis: `crn.strong_error`, and `ranking.accuracy`'s use of it.

Why this file exists, in one case. `sde_clark_cameron` is the Clark-Cameron
counterexample: no scheme built from the Brownian increments alone beats strong order
1/2 on ``U = int S dW1``, and the pipeline's own control plan says in its SOLUTION.md
that it "must not win a tie". It won twice, as an OVERCLAIM, and the second time the
cause was that the kernel had no measurement of the quantity the problem is graded on.
The two order-1 plans report **identical** moment errors -- 0.0121 to four digits,
because they produce the same moments -- and differ 1.9x in pathwise error. Ranking
them on the moment ranked them on a quantity the problem does not ask about.

The numbers below are the real ones, off the 2026-11-22 run.
"""



import json
import os

import numpy as np
import pytest

from verifylib import ranking
from verifylib.kernel import score
from verifylib.kernel.sde import crn
from verifylib.tests.test_kernel_score import CLEAN_A

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: N01's component 1 (``U``) ladder detail, per plan, and the error the *harness*
#: independently measured for that plan. The proxy is biased 2-4x high against these;
#: what the axis needs is the ordering, which is why they are pinned together.
_N01 = {
    "1-levy-area-milstein-drift-corrected": {
        "s0": 0.007632516531045533, "s1": 0.00399396581618486,
        "se_s0": 0.00013129502443128414, "se_s1": 6.795166882775044e-05,
        "se_order": 0.0351461468665263, "terminal_scale": 1.2513032855932555,
        "roundoff_floor": 1.2513032855932556e-12, "count": 2000,
        "_order": 0.9343368241243529, "_truth": 0.004467620540686654},
    "2-levy-area-milstein": {
        "s0": 0.011086268526091353, "s1": 0.005609832936952028,
        "se_s0": 0.00019069041342687233, "se_s1": 9.516687579478712e-05,
        "se_order": 0.030659329829001335, "terminal_scale": 1.247603209264436,
        "roundoff_floor": 1.247603209264436e-12, "count": 2000,
        "_order": 0.9827441448472477, "_truth": 0.008475212537234518},
    "3-euler-maruyama-control": {
        "s0": 0.07879500728926431, "s1": 0.05585190534004709,
        "se_s0": 0.001385222256358648, "se_s1": 0.0009509227785624559,
        "se_order": 0.034823239385763434, "terminal_scale": 1.2459134118193187,
        "roundoff_floor": 1.2459134118193186e-12, "count": 2000,
        "_order": 0.4964977208191784, "_truth": 0.052269202000353975},
}

N01_TOL = 0.02

#: Component 0 of the same run: ``S = 1 + mu t + W2`` is integrated exactly by every
#: scheme that consumes ``dW``, so both ladder differences sit at the roundoff floor.
_N01_EXACT = {"s0": 7.37e-16, "s1": 7.37e-16, "se_s0": 1e-18, "se_s1": 1e-18,
              "terminal_scale": 1.2513032855932555,
              "roundoff_floor": 1.2513032855932556e-12, "count": 2000}


def _detail(name):
    return {k: v for k, v in _N01[name].items() if not k.startswith("_")}


def _summary(name, tol=N01_TOL):
    """One plan's kernel summary with the pathwise axis populated, as the driver writes
    it. The moment fields are the run's real ones and are deliberately *identical*
    across the two order-1 plans -- that identity is the defect this axis exists for."""
    out = crn.strong_error(_detail(name), _N01[name]["_order"])
    # The control is an Euler-Maruyama plan and declares strong order 0.5: it is
    # measured against *its own* design rate, which is why it reads near-perfect on
    # the order axis while being an order worse on the problem.
    control = name.startswith("3-")
    return {"kind": "sde", "estimated_rel_error": 0.0121, "mc_se_rel": 0.0208,
            "ci_mult": 2.0,
            "scheme_family": "euler-maruyama" if control else "milstein",
            "observed_order": _N01[name]["_order"],
            "design_order": 0.5 if control else 1.0,
            "order_floor": 0.5 if control else 1.0,
            "invariant_worst_headroom": 0.4959,
            "strong_rel_err": out["rel_err"], "strong_rel_err_se": out["se_rel"],
            "strong_rel_err_tol": tol}


# --------------------------------------------------------------------------- crn


def test_the_strong_error_inverts_the_ladder_difference_with_the_fitted_order():
    """``e(dt) = s0 / (1 - 2**-p)``, relative to ``mean|X|``: Richardson's argument in
    pathwise space. Pinned on plan 1's real ladder."""
    out = crn.strong_error(_detail("1-levy-area-milstein-drift-corrected"),
                           _N01["1-levy-area-milstein-drift-corrected"]["_order"])
    expect = (0.007632516531045533 / 1.2513032855932555) / (1 - 2 ** -0.9343368241243529)
    assert out["rel_err"] == pytest.approx(expect, rel=1e-12)
    assert out["rel_err"] == pytest.approx(0.012795, abs=5e-6)
    assert out["inflation"] == pytest.approx(1 / (1 - 2 ** -0.9343368241243529))
    # Its own bar is tight -- CRN is what buys that -- which is what lets
    # `_strong_fraction` normalise against the bar instead of a fixed ceiling.
    assert out["se_rel"] / out["rel_err"] == pytest.approx(0.0172, abs=5e-4)


def test_the_estimate_orders_the_pool_the_way_the_harness_does():
    """The property the axis is for. The *level* is biased 2.1x-4.2x high, which is why
    this number may not gate; the *ordering* is what ranking needs and it is right."""
    got = {n: crn.strong_error(_detail(n), _N01[n]["_order"])["rel_err"] for n in _N01}
    assert sorted(got, key=got.get) == sorted(_N01, key=lambda n: _N01[n]["_truth"])
    for n, est in got.items():
        assert 2.0 < est / _N01[n]["_truth"] < 4.3, (n, est, _N01[n]["_truth"])
    # And the separation between the two order-1 plans is far outside the bar: 1.41x
    # against a relative standard error of 1.7%.
    a = got["1-levy-area-milstein-drift-corrected"]
    b = got["2-levy-area-milstein"]
    assert b / a == pytest.approx(1.406, abs=5e-3)


def test_a_component_integrated_exactly_abstains_instead_of_reporting_zero_error():
    """S is exact under every scheme here. An error of 0.0 would be a claim of perfect
    accuracy off arithmetic noise; the honest output is no estimate, and the driver
    takes the worst component so abstaining cannot hide an error elsewhere."""
    out = crn.strong_error(_N01_EXACT, -1.0772)
    assert out["rel_err"] is None
    assert "roundoff" in out["reason"]


def test_a_heavy_tailed_ladder_difference_abstains():
    """`strong_order`'s own note records `sde_ginzburg_landau_s6` returning 0.220 and
    2.730 for the same scheme -- a factor of 12.4 -- because at sigma = 6 the pathwise
    differences are violently heavy-tailed and ``s0`` is a sample mean. An error built
    on that mean inherits all of it."""
    heavy = {**_detail("2-levy-area-milstein"), "se_s0": 0.011086268526091353 * 0.4}
    out = crn.strong_error(heavy, 0.98)
    assert out["rel_err"] is None
    assert "heavy tails" in out["reason"]


def test_a_barely_converging_scheme_abstains_rather_than_reporting_a_huge_error():
    """Below `STRONG_ERROR_MIN_ORDER` the Richardson factor is large and badly
    conditioned -- it diverges at p = 0 -- so it measures the fit's wobble, not the
    error."""
    out = crn.strong_error(_detail("2-levy-area-milstein"),
                           crn.STRONG_ERROR_MIN_ORDER - 0.01)
    assert out["rel_err"] is None
    assert "conditioned" in out["reason"]
    # Just above it, the estimate exists -- the guard is a floor, not a wall.
    assert crn.strong_error(_detail("2-levy-area-milstein"),
                            crn.STRONG_ERROR_MIN_ORDER + 0.01)["rel_err"] is not None


def test_no_fitted_order_means_no_estimate():
    assert crn.strong_error(_detail("2-levy-area-milstein"), None)["rel_err"] is None
    assert crn.strong_error(_detail("2-levy-area-milstein"), float("nan"))["rel_err"] is None


# ----------------------------------------------------------------------- ranking


def test_accuracy_reads_the_strong_error_in_preference_to_the_moment():
    """The moment error is identical on these two plans. If `accuracy` still read it,
    the axis would tie and the ranking would fall through to fitted order -- which is
    exactly how the control won."""
    a = _summary("1-levy-area-milstein-drift-corrected")
    b = _summary("2-levy-area-milstein")
    assert a["estimated_rel_error"] == b["estimated_rel_error"]
    assert ranking.accuracy(a, N01_TOL) > ranking.accuracy(b, N01_TOL)
    # Without the pathwise fields the same pool is noise-limited and unresolvable:
    # mc_se_rel 0.0208 at ci_mult 2.0 is a bar of 0.0416 around an error of 0.0121.
    moments_only = {k: v for k, v in a.items() if not k.startswith("strong_rel_err")}
    assert ranking.noise_limited(moments_only)
    assert ranking.accuracy(moments_only, N01_TOL) is None


def test_the_n01_pool_ranks_the_plan_the_harness_grades_best_first():
    """The regression. Plan 1 is the plan whose graded error matches the one-shot Opus
    baseline to the last bit (0.004467620540686654); plan 2 is 1.9x worse and is what
    shipped; plan 3 is the control that must not win."""
    pool = [_summary(n) for n in _N01]
    assert "accuracy" in ranking.comparable_keys(N01_TOL, pool)
    # `rank_key` takes a **pool entry**, not a summary: it reads `score` and
    # `provenance` off the kernel block and the summary from inside it. Handed a bare
    # summary it finds no block, returns its "unscorable" sentinel for every plan, and
    # `sorted` then preserves the input order -- which looks exactly like a correct
    # ranking and proves nothing. An earlier version of this test did that.
    entries = [{"kernel": {"score": 9, "provenance": "analytic", "summary": s},
                "iter": 1} for s in pool]
    assert len({ranking.rank_key(e, pool) for e in entries}) == len(entries), \
        "every plan returned the same key: the entries are not being read"
    ranked = sorted(zip(_N01, entries, strict=True),
                    key=lambda p: ranking.rank_key(p[1], pool))
    assert [n for n, _ in ranked] == ["1-levy-area-milstein-drift-corrected",
                                      "2-levy-area-milstein",
                                      "3-euler-maruyama-control"]
    assert _N01[ranked[0][0]]["_truth"] == min(v["_truth"] for v in _N01.values())
    # And the axis is what separated them, rather than something upstream of it.
    assert ranking.decided_by(ranked[0][1], ranked[1][1], pool) == "sqi"
    assert ranking.decided_by(ranked[0][1], ranked[2][1], pool) == "sqi"


def test_the_control_is_pinned_to_the_floor_of_the_accuracy_axis():
    """Its estimate is 0.217 against a 0.02 gate: over ten times the tolerance, so the
    headroom is negative and clips. The control keeps a near-perfect *order* reading
    (0.496 against its own declared 0.5 floor), and that is precisely why the pool
    needed an axis measuring error rather than rate."""
    pool = [_summary(n) for n in _N01]
    ctl = _summary("3-euler-maruyama-control")
    assert ranking.accuracy(ctl, N01_TOL) == 0.0
    assert ranking.order(ctl, pool) > ranking.order(
        _summary("1-levy-area-milstein-drift-corrected"), pool)


def test_the_axis_is_inert_where_the_spec_declares_no_strong_gate():
    """Blast radius. `strong_rel_err_tol` is published only where the spec declares
    `strong_rel_err_max`, so every pool that does not gate on strong error ranks
    exactly as it did before."""
    s = _summary("2-levy-area-milstein")
    del s["strong_rel_err_tol"]
    assert ranking._strong_fraction(s) is None
    assert ranking.accuracy(s, N01_TOL) is None   # falls back, and is noise-limited


def test_a_strong_error_inside_its_own_bar_does_not_score_at_all():
    """F16, for this axis. An estimate the ladder could not resolve must come back
    None, not 1.0: handing a plan the top of the component for being imprecise is the
    inversion the moment path's `noise_limited` exists to refuse. CRN is what keeps
    this rare -- the real bar is 3.4% of the real estimate."""
    s = _summary("1-levy-area-milstein-drift-corrected")
    assert 0.0 < ranking._strong_fraction(s) < 1.0
    resolved = s["strong_rel_err"] / (s["strong_rel_err_se"] * s["ci_mult"])
    assert resolved > 25.0
    s["strong_rel_err_se"] = s["strong_rel_err"]          # bar = 2x the estimate
    assert ranking._strong_fraction(s) is None


def test_a_bar_wider_than_the_gate_places_no_plan_against_it():
    """Where the ladder's own bar exceeds the tolerance, nothing in the pool can be
    located against that tolerance at this budget. The axis says so by abstaining
    rather than by scoring every plan at its ceiling."""
    s = _summary("1-levy-area-milstein-drift-corrected")
    s["strong_rel_err"] = N01_TOL * 3.0
    s["strong_rel_err_se"] = N01_TOL          # bar = 2x the gate
    assert ranking._strong_fraction(s) is None


# ------------------------------------------------------------------- certification

#: `test_kernel_score`'s clean Path-A evidence, read as an SDE and carrying the three
#: moment-side gates that take it to 10. Imported rather than restated so that a
#: change to what "clean" means cannot pass here and fail there -- and it has to
#: reach 10 unaided, or these two cases would prove nothing about the cap.
CLEAN_SDE = dict(CLEAN_A, kind="sde", moments_ok=True, resolved=True,
                 dynkin_ok=True)


def test_a_ranking_grade_estimate_does_not_lift_the_certification_cap():
    """(A) is a ranking change and must not become a certification change by accident.
    The estimate runs 2-4x high; N01's shipped plan reads 0.0180 against a 0.02 gate, a
    10% margin on a 2x-biased statistic. Certifying on that would be the overclaim this
    cap exists to stop, one step later."""
    got = score.certify({**CLEAN_SDE, "strong_rel_err_tol": N01_TOL,
                         "strong_rel_err": 0.017989, "strong_rel_err_gated": False})
    assert got["score"] == 9 and got["certified"] is False
    assert got["bound_by"] == "strong_gate_not_measured"
    assert "calibrated for ranking only" in got["reason"]


def test_the_cap_still_names_an_unmeasured_gate_differently():
    got = score.certify({**CLEAN_SDE, "strong_rel_err_tol": N01_TOL,
                         "strong_rel_err": None, "strong_rel_err_gated": False})
    assert got["score"] == 9 and got["bound_by"] == "strong_gate_not_measured"
    assert "nothing measured a strong error" in got["reason"]


def test_the_baseline_certifies_at_ten_without_the_pathwise_keys():
    """The control for the two cases above: whatever they measure has to be the cap and
    not some other defect in the fixture."""
    got = score.certify(dict(CLEAN_SDE))
    assert (got["score"], got["certified"]) == (10, True)


def test_a_problem_with_no_strong_gate_is_untouched_by_either_branch():
    got = score.certify({**CLEAN_SDE, "strong_rel_err_tol": None,
                         "strong_rel_err": 0.0128, "strong_rel_err_gated": False})
    assert (got["score"], got["certified"]) == (10, True)


# ------------------------------------------------------- crn.graded_error_bound
#
# The gate. `strong_error` above is a point estimate in the wrong norm and stays a
# ranking statistic; this is an upper bound in the norm the harness grades, and the
# difference between the two is the whole of `docs/plan-harden-notable.md` §5 item 5.
#
# The calibration measurement is committed, because it was taken over the live
# `workspace/` tree and that tree is gitignored: 30 plans over the ten pathwise-graded
# problems, `benchmark/strong_error_study.py`, 2026-11-28.

CALIBRATION = os.path.join(REPO, "docs/strong-error-calibration-2026-11-28.json")


def _calibration():
    if not os.path.exists(CALIBRATION):
        pytest.skip("the strong-error calibration file is not present")
    with open(CALIBRATION) as fh:
        rows = json.load(fh)["rows"]
    return [r for r in rows if not r["record"].get("skipped")]


def _parallel_ladder(order=1.0, paths=4000, seed=0, size=1.0):
    """A ladder whose levels' errors are **parallel**: ``e_k = 2^-kp e_0``.

    This is exactly the case ``e(dt) = C dt^p`` with a deterministic ``C`` describes,
    so the reverse triangle inequality is an equality here and the bound must be
    attained rather than merely respected. Measured on real plans, it is the
    additive-noise schemes that sit here.
    """
    rng = np.random.default_rng(seed)
    truth = 10.0 + rng.standard_normal(paths)
    e0 = rng.standard_normal(paths) * size
    levels = [truth + e0 * 2.0 ** (-order * k) for k in range(3)]
    return levels, truth


def _rel(num, truth):
    """The harness's norm, `verify._rel_l2_over_paths`, written out."""
    num, truth = np.asarray(num, dtype=float), np.asarray(truth, dtype=float)
    return float(np.sqrt(np.mean((num - truth) ** 2))
                 / np.sqrt(np.mean(truth ** 2)))


def test_the_bound_is_attained_when_the_two_levels_errors_are_parallel():
    """Equality, not inequality: ``||e0 - e1|| = ||e0||(1 - r)`` exactly when the two
    errors point the same way, so dividing by ``1 - r`` returns ``||e0||`` itself.

    Measured at a small error, so the two deliberate allowances are negligible and the
    equality is what is left: `SE_ORDER_FLOOR` widens the order by 0.002 (0.14% at
    ``p = 1``) and the denominator correction by ``r^2`` times the error itself, which
    at a 0.1% error is 2.5e-4. `test_the_two_allowances_are_the_only_slack` pins those
    two at a size where they bite.
    """
    levels, truth = _parallel_ladder(order=1.0, size=0.001)
    out = crn.graded_error_bound(levels)
    assert out["order_fitted"] == pytest.approx(1.0, abs=1e-9)
    assert out["rel_err"] == pytest.approx(_rel(levels[0], truth), rel=3e-3)
    # Attained from above, never below: that direction is the whole point.
    assert out["rel_err"] >= _rel(levels[0], truth)


def test_the_two_allowances_are_the_only_slack():
    """At a large error the bound stands measurably above the truth, and by exactly
    the two documented amounts rather than by something unaccounted for.

    `SE_ORDER_FLOOR` is there because the delta method correctly returns ``se = 0`` on
    a ladder this clean while ``e(dt) = C dt^p`` is still only a leading term; the
    denominator correction is there because the kernel divides by the finest level and
    the harness by the truth. Reconstructing the product is what shows there is no
    third source."""
    levels, truth = _parallel_ladder(order=1.0, size=1.0)
    out = crn.graded_error_bound(levels)
    true = _rel(levels[0], truth)
    r_point = 2.0 ** -out["order_fitted"]
    order_allowance = (1.0 - r_point) / (1.0 - 2.0 ** -out["order_used"])
    denom_allowance = 1.0 / out["denominator_relative"]
    assert out["se_order_used"] == crn.SE_ORDER_FLOOR
    assert out["rel_err"] / true == pytest.approx(
        order_allowance * denom_allowance, rel=5e-3)
    assert 1.0 < out["rel_err"] / true < 1.05


def test_the_bound_is_conservative_when_they_are_not():
    """Independent level errors: the difference is *larger* than the gap between the
    two error magnitudes, so the same factor over-states the error instead of hitting
    it. That asymmetry is what makes the number a bound and not an estimate."""
    rng = np.random.default_rng(7)
    paths = 20000
    truth = 10.0 + rng.standard_normal(paths)
    levels = [truth + rng.standard_normal(paths) * 2.0 ** -k for k in range(3)]
    out = crn.graded_error_bound(levels)
    assert out["rel_err"] > _rel(levels[0], truth)


def test_the_graded_norm_pools_the_components_rather_than_taking_the_worst():
    """`verify._rel_l2_over_paths` takes `np.mean` over the whole ``(paths, d)``
    array, so a component integrated exactly **dilutes** the graded error. A
    worst-of-components reduction is therefore not a conservative version of it.

    Measured on N01, where S is exact and U carries everything: the per-component
    estimate on U reads 1.8x the pooled error the harness grades. A gate built on the
    worst component would be reading a different quantity from the one it gates."""
    rng = np.random.default_rng(3)
    paths = 4000
    # Same scale as the live component, so the pooled denominator is unchanged and
    # the only thing the exact component does is halve the mean square in the
    # numerator. That isolates the factor; on N01 the two components differ in scale
    # as well and the measured dilution is 1.65 rather than sqrt(2).
    exact = 10.0 + rng.standard_normal(paths)
    live, truth_live = _parallel_ladder(order=1.0, paths=paths, seed=11)
    levels = [np.column_stack([exact, col]) for col in live]
    truth = np.column_stack([exact, truth_live])
    out = crn.graded_error_bound(levels)
    pooled = _rel(levels[0], truth)
    percomp = _rel(live[0], truth_live)
    # A worst-of-components reduction reports the larger number, always.
    assert percomp / pooled == pytest.approx(2.0 ** 0.5, rel=0.02)
    # And the bound tracks the pooled one, which is the quantity the gate compares.
    assert 1.0 < out["rel_err"] / pooled < 1.05, out["rel_err"] / pooled


def test_the_bound_abstains_where_the_order_fit_reaches_zero():
    """``1/(1 - 2^-p)`` diverges as ``p -> 0``, so a ladder whose levels barely
    separate has a bound that is arithmetically valid and says nothing. Measured: one
    plan of the 30 -- Euler-Maruyama on geometric Brownian motion, order 0.141 +/-
    0.179 -- would otherwise report a bound 9e8 times its own error."""
    rng = np.random.default_rng(5)
    paths = 2000
    truth = 10.0 + rng.standard_normal(paths)
    # Levels that hardly refine: r ~ 1, so p ~ 0.
    levels = [truth + rng.standard_normal(paths) * (1.0 - 0.001 * k)
              for k in range(3)]
    out = crn.graded_error_bound(levels)
    assert out["rel_err"] is None
    assert "conditioned" in out["reason"]
    # The fit is still reported, so a reader sees why rather than only that.
    assert out["order_fitted"] is not None


def test_the_confidence_widening_is_part_of_the_bound_not_a_diagnostic():
    """At the fitted order's *point* value the bound is violated on four of the 30
    real plans -- by up to 0.9%, all four in the cases where it is tight and
    Monte-Carlo error of the bound itself is all that is left. Taking ``p`` two
    standard errors low restores it on all 30.

    So this asserts the two sides apart: the recorded point estimate dips below 1.0
    and the recorded bound does not."""
    rows = _calibration()
    points = [r["record"]["bound"]["point_estimate"] / r["record"]["harness_rel_err"]
              for r in rows if r["record"]["bound"].get("point_estimate")]
    bounds = [r["record"]["bound_ratio"] for r in rows if r["record"].get("bound_ratio")]
    assert min(points) < 1.0, min(points)
    assert min(bounds) >= 1.0, min(bounds)
    assert sum(1 for p in points if p < 1.0) >= 1


def test_a_ladder_at_the_roundoff_floor_has_no_error_to_bound():
    """An exactly integrated problem: the difference is arithmetic noise and an
    error of 0.0 would be a claim of perfect accuracy off rounding."""
    rng = np.random.default_rng(1)
    truth = 1.0 + rng.standard_normal(500)
    levels = [truth + rng.standard_normal(500) * 1e-16 for _ in range(3)]
    out = crn.graded_error_bound(levels)
    assert out["rel_err"] is None
    assert "roundoff" in out["reason"]


def test_a_short_or_ragged_ladder_is_refused_rather_than_guessed():
    levels, _ = _parallel_ladder()
    assert crn.graded_error_bound(levels[:2])["rel_err"] is None
    assert "three" in crn.graded_error_bound(levels[:2])["reason"]
    ragged = [levels[0], levels[1], np.column_stack([levels[2], levels[2]])]
    out = crn.graded_error_bound(ragged)
    assert out["rel_err"] is None and "shape" in out["reason"]


# ------------------------------------------------------------- the measurement


def test_the_bound_is_never_below_the_error_it_bounds():
    """The property the gate rests on, over every plan it was measured against: 30
    plans, ten problems, **nine** of them with an exact pathwise truth so the
    comparison carries no reference error of its own."""
    rows = _calibration()
    assert len(rows) == 30, len(rows)
    ratios = {r["label"]: r["record"].get("bound_ratio") for r in rows}
    violations = {k: v for k, v in ratios.items() if v is not None and v < 1.0}
    assert not violations, violations
    have = [v for v in ratios.values() if v is not None]
    assert len(have) == 29, "one plan abstains; the rest produce a bound"
    assert max(have) == pytest.approx(3.601, abs=5e-3)
    assert min(have) == pytest.approx(1.0004, abs=5e-4)


def test_the_shipped_point_estimate_is_not_merely_biased_it_is_unsound_as_a_gate():
    """This corrects the claim the item was registered with. `crn.strong_error` was
    recorded as running "2.1x to 4.2x high", measured on N01's three plans -- which
    reads as a bias a gate could be calibrated against. Over 30 plans it runs 0.54x to
    4.45x, so it is **not** conservative: on `sde_sciml_linear_ito/1-milstein` it
    reports 0.54x of the true graded error. A gate decided by it would certify a plan
    whose real error is 1.8x what it claims."""
    rows = _calibration()
    got = {r["label"]: r["record"].get("kernel_worst_ratio") for r in rows}
    have = [v for v in got.values() if v is not None]
    assert min(have) < 0.6, min(have)
    assert max(have) > 4.0, max(have)
    worst = min(got, key=lambda k: got[k] if got[k] is not None else 9e9)
    assert worst == "M01/1-milstein", worst


def test_the_level_to_level_correlation_is_the_whole_mechanism():
    """Not the norm and not the tails: the Richardson factor is the ``rho = 1``
    extreme, and ``rho`` is 1.000 exactly where the factor is exact.

    The additive-noise schemes have ``rho01`` of 1.000 to three decimals and a bound
    ratio of 1.000; every multiplicative-noise scheme sits at 0.65 to 0.86 and is
    where the looseness comes from. Inverting the exact relation with the measured
    ``rho`` lands within 1% on the lot, which is what identifies the mechanism rather
    than merely correlating with it."""
    rows = _calibration()
    tight = [r for r in rows if (r["record"]["pooled"]["rho01"] or 0) > 0.999]
    loose = [r for r in rows if (r["record"]["pooled"]["rho01"] or 1) < 0.9]
    assert len(tight) >= 6 and len(loose) >= 15, (len(tight), len(loose))
    for r in tight:
        assert r["record"]["bound_ratio"] == pytest.approx(1.0, abs=0.02), r["label"]
    assert max(r["record"]["bound_ratio"] for r in loose
               if r["record"]["bound_ratio"]) > 1.4


def test_the_finest_level_is_an_adequate_stand_in_for_the_truth_in_the_denominator():
    """The kernel has no truth, so the bound divides by the finest level's RMS. Across
    the 30 that substitution moves the scale by between -0.1% and +0.2%, which is
    inside the worst-case headroom the bound was measured with."""
    for r in _calibration():
        ratio = r["record"]["pooled"]["scale_ratio"]
        assert 0.99 < ratio < 1.01, (r["label"], ratio)


def test_the_gate_certifies_only_plans_that_truly_pass():
    """The decision, replayed over the measurement: 27 certified, 1 abstention, 2
    refused, and **zero** plans certified that do not pass their own gate.

    One of the two refusals truly passes (`sde_sciml_stiffquad_mixed/3-euler-maruyama`,
    true error 0.043 against a 0.11 gate, bound 0.143) -- that is the price of a bound,
    and it costs a certification rather than buying a wrong one. The other is N01's
    Clark-Cameron control, whose own SOLUTION.md says it "must not win a tie": true
    error 0.036 against a 0.02 gate, correctly refused."""
    import benchmark.strong_error_study as study  # noqa: PLC0415

    tol = {p["id"]: p["pathwise_tol"] for p in study.pathwise_problems()}
    verdicts = {"certified_pass": 0, "certified_fail": 0, "abstain": 0,
                "refused_pass": 0, "refused_fail": 0}
    for r in _calibration():
        rec = r["record"]
        bound = rec["bound"].get("rel_err")
        truly = rec["harness_rel_err"] < tol[r["id"]]
        if bound is None:
            verdicts["abstain"] += 1
        elif bound <= tol[r["id"]]:
            verdicts["certified_pass" if truly else "certified_fail"] += 1
        else:
            verdicts["refused_pass" if truly else "refused_fail"] += 1
    assert verdicts == {"certified_pass": 27, "certified_fail": 0, "abstain": 1,
                        "refused_pass": 1, "refused_fail": 1}, verdicts


# ----------------------------------------------------------- the gate semantics


def test_a_bound_above_the_gate_leaves_it_undecided_rather_than_failed():
    """One-sided, and this is the whole semantics. A bound above the line is
    consistent with a true error well below it -- measured, 0.143 against a 0.11 gate
    on a plan whose real error is 0.043 -- so it must not read as a failure."""
    from verifylib.kernel.sde.driver import _strong_gate_cleared

    assert _strong_gate_cleared({"strong_rel_err_bound": 0.01}, 0.02) is True
    assert _strong_gate_cleared({"strong_rel_err_bound": 0.143}, 0.11) is False
    assert _strong_gate_cleared({"strong_rel_err_bound": None}, 0.02) is False
    assert _strong_gate_cleared({}, 0.02) is False
    # No declared gate is not a cleared gate.
    assert _strong_gate_cleared({"strong_rel_err_bound": 1e-9}, None) is False


def test_the_cap_names_which_of_the_three_undecided_cases_it_is():
    """The reason a reader gets has to distinguish "the bound is above the line" from
    "nothing could bound it" from "nothing measured a strong error" -- before this
    they were one sentence, and the first case did not exist."""
    base = dict(CLEAN_A, strong_rel_err_tol=0.02, strong_rel_err_gated=False)
    above = score.certify({**base, "strong_rel_err_bound": 0.09,
                           "strong_rel_err": 0.15})
    unbounded = score.certify({**base, "strong_rel_err_bound": None,
                               "strong_rel_err": 0.15})
    nothing = score.certify({**base, "strong_rel_err_bound": None,
                             "strong_rel_err": None})
    def reason(out):
        return next(c["reason"] for c in out["caps"]
                    if c["source"] == "strong_gate_not_measured")
    assert "undecided rather than failed" in reason(above)
    assert "could not bound it" in reason(unbounded)
    assert "nothing measured a strong error" in reason(nothing)
    for out in (above, unbounded, nothing):
        assert out["score"] <= 9


def test_clearing_the_gate_lifts_the_cap_and_nothing_else():
    """The flag can only raise a score. That is what made it safe to turn on without
    re-registering every verdict downstream of it: with the gate cleared the
    `strong_gate_not_measured` cap is simply absent, and no other cap appears."""
    base = dict(CLEAN_A, strong_rel_err_tol=0.02, strong_rel_err=0.0124)
    capped = score.certify({**base, "strong_rel_err_bound": 0.09,
                            "strong_rel_err_gated": False})
    cleared = score.certify({**base, "strong_rel_err_bound": 0.0073,
                             "strong_rel_err_gated": True})
    assert cleared["score"] > capped["score"]
    sources = {c["source"] for c in cleared["caps"]}
    assert "strong_gate_not_measured" not in sources
    assert sources <= {c["source"] for c in capped["caps"]}
