"""`benchmark/rank_study.py` -- the offline re-ranker.

The study itself reads gitignored result files, so what is testable here is its
*reasoning*: that it feeds the ranker the plans' own metrics rather than the
record's truncated copy, that it refuses a metrics block belonging to a different
run, that each variant restricts the key set the way its docstring claims, and that
the floor turns a small index gap into a tie rather than a nudge. Those are the four
things a wrong conclusion in plan-sciml-benchmark.md SS10f would have come from.
"""

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import rank_study  # noqa: E402


def _plan(name, summary, iters=0):
    return {"name": name, "summary": summary,
            "entry": {"kernel": {"summary": summary,
                                 "score": summary.get("score"),
                                 "provenance": summary.get("provenance")},
                      "iter": iters},
            "error": None, "shipped": False}


def test_parse_metrics_coerces_the_way_the_kernel_does():
    text = ("noise\n<metrics>\nscore: 10\ncertified: true\n"
            "order_check: unresolved\nobserved_order: 0.9514\n"
            "provenance: analytic\n</metrics>\ntail\n")
    block = rank_study.parse_metrics(text)
    assert block == {"score": 10.0, "certified": True,
                     "order_check": "unresolved", "observed_order": 0.9514,
                     "provenance": "analytic"}
    # A bool must not come back as a float: `ranking._num` rejects bools on
    # purpose, and `order()` tests `order_check` for stringhood.
    assert block["certified"] is True
    assert rank_study.parse_metrics("no block here") is None


def test_a_metrics_block_is_refused_when_its_solver_is_not_the_one_scored():
    """The guard that stops an overwritten `workspace/` supplying another run's
    numbers. `workspace/` is gitignored and every pipeline run rewrites it, so a
    plan directory with the right name is not evidence of the right run -- this is
    the sixth place in the repo that has had to say so."""
    assert rank_study._same_run({"solver_sha256": "abc"}, {"solver_sha256": "abc"})
    assert not rank_study._same_run({"solver_sha256": "abc"},
                                    {"solver_sha256": "def"})
    # No hash recorded on either side is not evidence of a mismatch.
    assert rank_study._same_run({}, {"solver_sha256": "abc"})
    assert rank_study._same_run({"solver_sha256": "abc"}, {})


def _pool_sharing_nothing():
    """Two plans whose measured components do not overlap at all, which is what
    makes `comparable_keys` fall back to all four keys."""
    a = {"score": 10, "provenance": "analytic", "kind": "sde",
         "order_check": "true", "observed_order": 1.0, "design_order": 1.0,
         "order_floor": 1.0}
    b = {"score": 10, "provenance": "analytic", "kind": "sde",
         "invariant_worst_headroom": 0.5}
    return [a, b]


def test_abstain_drops_the_fallback_that_current_keeps():
    from verifylib import ranking
    summaries = _pool_sharing_nothing()
    tol = ranking._tol_of(summaries[0], summaries[0])
    # The live ranker: nothing is shared, so it ranks on everything anyway.
    assert rank_study._keys("current", tol, summaries) == ranking.CERT_COMPONENTS
    # The candidate: nothing shared means no comparison.
    assert rank_study._keys("abstain", tol, summaries) == ()


def test_discriminating_drops_a_component_the_whole_pool_scores_alike():
    from verifylib import ranking
    same = {"score": 10, "provenance": "analytic", "kind": "sde",
            "order_check": "true", "observed_order": 1.0, "design_order": 1.0,
            "order_floor": 0.5}
    a = dict(same, invariant_worst_headroom=0.9)
    b = dict(same, invariant_worst_headroom=0.1)
    tol = ranking._tol_of(a, a)
    keys = rank_study._keys("abstain", tol, [a, b])
    assert "order" in keys and "structure" in keys
    # `order` is 1.000 for both -- it separates nothing and still takes 0.25 of the
    # weight, which is the dilution this variant exists to test.
    assert rank_study._keys("discriminating", tol, [a, b]) == ("structure",)


def test_the_floor_makes_a_tie_rather_than_a_nudge():
    """A floor that only shifted the numbers would still split any pair; the study's
    claim is that two indices inside the floor compare *equal*, so the keys below
    decide. That is why the sweep's harm is attributable to the fallback."""
    a = {"score": 10, "provenance": "analytic", "kind": "sde",
         "invariant_worst_headroom": 0.7460}
    b = {"score": 10, "provenance": "analytic", "kind": "sde",
         "invariant_worst_headroom": 0.7443}
    pool = [_plan("1-a", a, iters=1), _plan("2-b", b, iters=0)]
    summaries = [a, b]
    sharp = [rank_study.key_of(p, "abstain", summaries, 0.0) for p in pool]
    assert sharp[0][3] != sharp[1][3], "the raw indices must differ"
    assert sorted(pool, key=lambda p: rank_study.key_of(
        p, "abstain", summaries, 0.0))[0]["name"] == "1-a"
    coarse = [rank_study.key_of(p, "floor", summaries, 0.05) for p in pool]
    assert coarse[0][3] == coarse[1][3], "inside the floor they must tie"
    # Tied on the index, `iter` decides -- the fallback the sweep measures.
    assert sorted(pool, key=lambda p: rank_study.key_of(
        p, "floor", summaries, 0.05))[0]["name"] == "2-b"


def test_noscore_moves_the_index_above_score_and_nothing_else():
    """The diagnostic variant. It is not a proposal, and the test says so: `score`
    stays in the key, below the index, rather than being dropped."""
    worse_but_scored_higher = {"score": 10, "provenance": "analytic", "kind": "sde",
                               "invariant_worst_headroom": 0.1}
    better_but_scored_lower = {"score": 8, "provenance": "analytic", "kind": "sde",
                               "invariant_worst_headroom": 0.9}
    pool = [_plan("1-high-score", worse_but_scored_higher),
            _plan("2-high-index", better_but_scored_lower)]
    summaries = [p["summary"] for p in pool]
    first = sorted(pool, key=lambda p: rank_study.key_of(p, "current", summaries, 0))
    assert first[0]["name"] == "1-high-score"
    flipped = sorted(pool, key=lambda p: rank_study.key_of(p, "noscore", summaries, 0))
    assert flipped[0]["name"] == "2-high-index"
    # `score` is still consulted, just later: two equal indices still order by it.
    tie_a = dict(worse_but_scored_higher, invariant_worst_headroom=0.5)
    tie_b = dict(better_but_scored_lower, invariant_worst_headroom=0.5)
    tied = [_plan("1-ten", tie_a), _plan("2-eight", tie_b)]
    sums = [p["summary"] for p in tied]
    assert sorted(tied, key=lambda p: rank_study.key_of(
        p, "noscore", sums, 0))[0]["name"] == "1-ten"


def test_regret_is_measured_against_the_harness_and_not_the_ranker():
    """The study's definition: the ranker's pick divided by the *best measured*
    plan. A pool where the ranker picks the best reads exactly 1.0, and a pool it
    gets wrong reads the true ratio -- not a rank distance, which would hide how
    much the miss cost."""
    good = {"score": 10, "provenance": "analytic", "kind": "sde",
            "invariant_worst_headroom": 0.9}
    bad = {"score": 10, "provenance": "analytic", "kind": "sde",
           "invariant_worst_headroom": 0.1}
    plans = [_plan("1-picked", good), _plan("2-better", bad)]
    plans[0]["error"], plans[1]["error"] = 0.5, 0.01
    pool = {"id": "X", "slug": "x", "file": "f", "plans": plans,
            "best": plans[1], "margin": 0.001, "source": "metrics"}
    row, = rank_study.study([pool], "current", 0.0)
    assert row["top"] == "1-picked" and row["best"] == "2-better"
    assert row["regret"] == 50.0
    assert row["outside_margin"] is True
    assert row["picks_best"] is False


def test_the_source_decides_which_file_the_ranker_is_fed(tmp_path, monkeypatch):
    """Three sources, three different answers, and §10f/§10g both depend on the
    distinction: `metrics` is what the conductor reads, `record` is the results
    file's truncated copy (which costs 4.5x in regret, §10e/§10f), and `evaluation`
    is the kernel's own output file — the one `cli.py evaluate` rewrites, so reading
    it is how a change to the *scorer* gets priced (§10g).
    """
    import json

    slug = "sde_demo"
    plan = tmp_path / "workspace" / slug / "plans" / "1-only"
    plan.mkdir(parents=True)
    (plan / "SOLUTION.md").write_text(
        "<metrics>\nscore: 8\nprovenance: analytic\n"
        "solver_sha256: abc\ninvariant_worst_headroom: 0.5\n</metrics>\n")
    (plan / "evaluation.json").write_text(json.dumps(
        {"score": 10, "provenance": "analytic", "certified": True,
         "summary": {"solver_sha256": "abc", "invariant_worst_headroom": 0.5}}))
    results = tmp_path / "r.json"
    results.write_text(json.dumps({"results": [{
        "id": "X", "slug": slug,
        "harness_by_plan": {"plans": {"1-only": {
            "kernel": {"score": 3, "provenance": "analytic",
                       "solver_sha256": "abc"},
            "harness_error": 0.5, "is_winner": True}}}}]}))
    monkeypatch.setattr(rank_study, "ROOT", tmp_path)

    seen = {}
    for source in rank_study.SOURCES:
        pool, = rank_study.pools(
            ["r.json"], truncated=(source == "record"), source=source)
        seen[source] = (pool["source"], pool["plans"][0]["summary"]["score"])
    assert seen == {"metrics": ("metrics", 8.0),
                    "record": ("summary", 3),
                    "evaluation": ("regraded", 10)}, seen


def test_a_regraded_plan_is_refused_when_its_solver_is_not_the_one_scored():
    """The `solver_sha256` guard applies to `evaluation.json` too, and has to: a
    re-grade run against a solver that has since changed would price a fix on the
    wrong code.
    """
    assert rank_study._same_run({"solver_sha256": "abc"}, {"solver_sha256": "abc"})
    assert not rank_study._same_run({"solver_sha256": "abc"},
                                    {"solver_sha256": "zzz"})


def test_the_record_carries_every_field_the_ranker_reads():
    """A census over `verifylib/ranking.py`, not a frozen list (sciml SS10h).

    The per-plan record is a *ranking input*: `rank_study`'s `truncated` variant
    re-ranks finished pools from it, and so would anything else that wanted to
    without paying for a pipeline run. So every field the ranker reads off a
    summary has to survive `run.solution_metrics`' whitelist, and the way to keep
    that true is to ask `ranking.py` what it reads rather than to restate the answer
    here.

    This is the test that found `dynkin_bar`. Dropping it neither abstained nor
    failed: `consistency()` reads it with a hardcoded fallback of 2.43, the pools
    carry 2.4284 / 2.5310 / 2.8049, and the pools inspected by hand happened to
    carry the one that matches the fallback. Only a census sees that.
    """
    import re

    from benchmark import run

    src = (ROOT / "verifylib" / "ranking.py").read_text(encoding="utf-8")
    # `[A-Za-z_0-9]`, not `[a-z_0-9]`: `estimated_rel_error_T` is a real field name
    # and a lowercase-only class skips it. Nothing capitalised is read off a summary
    # today, so this is a blind spot in a test whose entire job is the ones added
    # later.
    read = set(re.findall(r'summary\.get\("([A-Za-z_0-9]+)"', src))
    assert read, "the scan found no summary reads at all -- it has stopped working"
    missing = sorted(read - set(run.RECORDED_METRICS))
    assert not missing, (
        f"`ranking.py` reads {missing} off a plan summary and "
        "`run.RECORDED_METRICS` does not carry them, so anything that re-ranks "
        "from the record scores those components as absent -- or, where the reader "
        "has a fallback, as something quietly wrong. Add them to the whitelist.")


def test_dropping_the_error_bar_fabricates_an_accuracy_instead_of_abstaining():
    """Why the whitelist is a correctness concern and not a reporting one (SS10h).

    `ranking.accuracy()` abstains under F16 where the reported error sits inside the
    plan's own error bar, and it learns the bar from `uncertainty()` =
    `mc_se_rel * ci_mult`. Those two fields going missing does not make the check
    return "unknown" -- `noise_limited()` returns **False**, accuracy falls through
    to `headroom_fraction`, and the record ends up holding a confident number for a
    quantity the kernel declined to locate.

    Measured consequence, M05: the cut block scored three unresolved plans at 0.141
    / 0.008 / 0.046, had only that component to rank on, and put the 0.141 first --
    `1-euler-maruyama`, the worst plan in the pool by 651x.
    """
    from verifylib import ranking

    full = {"estimated_rel_error": 1e-4, "mc_se_rel": 1e-3, "ci_mult": 2.0}
    assert ranking.noise_limited(full), "1e-4 is inside a 2e-3 bar"
    assert ranking.accuracy(full, 1e-2) is None, "an unresolved error is not located"

    cut = {k: v for k, v in full.items() if k in ("estimated_rel_error",)}
    assert not ranking.noise_limited(cut), "no bar reads as resolved, not as unknown"
    assert ranking.accuracy(cut, 1e-2) is not None, (
        "this is the defect being guarded: without the bar, accuracy invents a value")

    from benchmark import run
    for field in ("mc_se_rel", "ci_mult"):
        assert field in run.RECORDED_METRICS, field


def test_every_field_a_conductor_instruction_branches_on_is_recorded():
    """A field the *conductor* acts on has to survive into `results.json`, or the
    run's own evidence for what it did lives only in a gitignored workspace.

    Measured 2026-11-19 on `notable_9e_rep1`: the refine instruction fired on two
    `sde_sis_epidemic` plans carrying 3.82x and 3.55x of tolerance in removable
    variance bias, both plans' `<metrics>` blocks carried the three `moment_bias`
    fields, and every record in `results.json` showed `None` for all three -- so the
    only durable trace of why the instruction fired was the conductor's own prose in
    `STATE.md`. `RECORDED_METRICS` is a ranking input *and* the audit trail.
    """
    from benchmark import run
    from verifylib.kernel.metrics import BLOCK_KEYS
    for field in ("moment_bias_binding", "moment_bias_frac_tol",
                  "moment_bias_actionable", "functional_limited_by"):
        assert field in BLOCK_KEYS, f"{field} never reaches the conductor"
        assert field in run.RECORDED_METRICS, f"{field} never reaches results.json"


def test_the_record_whitelist_loses_nothing_the_ranker_would_have_used():
    """End to end on a synthetic pool: cutting a summary to the whitelist leaves
    every ranking component bit-identical (SS10h).

    On the nine real sciml pools this is what took a re-rank from the record from
    3 of 9 and a regret geomean of 14.0 to the conductor's own 5 of 9 and 2.47 --
    bit-identical rows, both suites.
    """
    from benchmark import run
    from verifylib import ranking

    full = {"score": 10, "provenance": "analytic", "solver_sha256": "abc",
            "estimated_rel_error": 2e-3, "mc_se_rel": 1e-3, "ci_mult": 2.0,
            "observed_order": 0.98, "design_order": 1.0, "order_floor": 1.0,
            "order_check": "true", "scheme_family": "milstein",
            "invariant_worst_headroom": 0.42, "dynkin_z": 1.1, "dynkin_bar": 2.53,
            "solve_time_s": 3.0, "notes_for_a_human": "not a ranking input"}
    cut = {k: v for k, v in full.items() if k in run.RECORDED_METRICS}

    assert "notes_for_a_human" not in cut, "the whitelist is still a whitelist"
    assert (ranking.components(cut, 1e-2, [cut, cut])
            == ranking.components(full, 1e-2, [full, full]))


def test_the_thin_gate_abstains_only_below_the_breadth_it_is_given():
    """`thin:K` drops the index where fewer than K components separate the pool.

    Recorded as measured-harmful rather than shipped (SS10h): abstaining lands on
    declaration order, and that is the pool's worst plan on 8 of 9 sciml pools. The
    gate itself still has to do what it says, or the measurement that retired it
    would have been of something else.
    """
    from verifylib import ranking

    # `structure` separates these two; nothing else does.
    a = {"invariant_worst_headroom": 0.9, "dynkin_z": 1.0, "dynkin_bar": 2.43}
    b = {"invariant_worst_headroom": 0.1, "dynkin_z": 1.0, "dynkin_bar": 2.43}
    pool = [a, b]
    varying = [k for k in ranking.CERT_COMPONENTS
               if len({ranking.components(s, 1e-2, pool).get(k) for s in pool}) > 1]
    assert varying == ["structure"], varying

    assert rank_study._keys("abstain", 1e-2, pool, 0), "no gate: the keys stand"
    assert rank_study._keys("abstain", 1e-2, pool, 1), "breadth 1 is satisfied"
    assert rank_study._keys("abstain", 1e-2, pool, 2) == (), "breadth 2 is not"


def test_ordertie_prefers_the_higher_measured_order_and_says_why_it_was_not_shipped():
    """`ordertie:K` replaces declaration order as the fall-through.

    It is the one non-fitted candidate -- `observed_order` is a property of the
    method, not a position in a list -- and it is still not shipped, because an
    **exact** sampler has no convergence order to measure. `observed_order` is None
    for the closed-form plans that are the best plan in 7 of 9 holdout pools, so the
    tiebreak sorts them last: holdout falls to 2 of 9 at K=3, where the gate first
    fires there. This pins both halves of that.
    """
    hi = {"observed_order": 1.0, "score": 10, "provenance": "analytic"}
    lo = {"observed_order": 0.5, "score": 10, "provenance": "analytic"}
    exact = {"score": 10, "provenance": "analytic"}  # a closed form: no order at all

    def key(s):
        return rank_study.key_of(_plan("p", s), "ordertie", [hi, lo], 0.0)

    assert key(hi) < key(lo), "a higher measured order wins the tiebreak"
    assert key(lo) < key(exact), (
        "and this is the defect that kept it unshipped: an exact sampler has no "
        "order, so it loses to a discretisation scheme with a measured one")


def test_relorder_is_the_shipped_reading_until_the_floor_stops_discriminating():
    """`relorder:C` -- route (i) of SS10l, and its first guard.

    `ranking.order` scores a *shortfall against a floor*, so on a pool where every
    plan clears its own floor it returns 1.0 for all of them and carries no
    information. That is SS10l's measured hole: M05's three plans read strong orders
    0.9650 / 0.9981 / 1.5851, in perfect rank agreement with the harness, and the
    component mapped them to 1.000 / 0.998 / 1.000 -- tying the pool's best plan with
    its worst.

    The guard is the kernel's own band and not exact equality. `base` saturates at
    1.0 only at or above the floor *exactly*, so `min(base) == 1.0` excluded M05 on
    `2-milstein`'s 0.00195 miss, and M01, M03, M04 and M08 on misses of 1-5% --
    every one of which `crn.guards` had passed, because they are inside
    `STRONG_BAND`.
    """
    def plan(order, se, floor):
        return {"kind": "sde", "observed_order": order, "observed_order_se": se,
                "order_floor": floor, "design_order": floor, "order_check": "true"}

    # M05's three, to four figures.
    em = plan(0.9650, 0.0313, 0.5)
    mil = plan(0.9981, 0.00034, 1.0)
    taylor = plan(1.5851, 0.0438, 0.5)
    pool = [em, mil, taylor]

    from verifylib import ranking
    assert [round(ranking.order(s), 4) for s in pool] == [1.0, 0.9981, 1.0], (
        "the shipped reading ties the best plan with the worst")

    rel = [rank_study._rel_order(s, pool) for s in pool]
    assert rel[2] == 1.0, "the pool's best measured rate anchors the scale"
    assert rel[0] < rel[2] and rel[1] < rel[2], rel
    assert rel[0] < 1.0 and rel[1] < 1.0, (
        "and `2-milstein`'s 0.00195 miss no longer blocks the whole pool")

    # Guard 1: one plan short of its floor by more than the gate's band, and the
    # pool comparison stands down -- a real shortfall is not overruled by it.
    short = plan(0.40, 0.01, 1.0)
    blocked = [em, mil, taylor, short]
    assert [rank_study._rel_order(s, blocked) for s in blocked] == [
        ranking.order(s) for s in blocked], "guard 1: fidelity still decides"


def test_relorder_abstains_where_the_two_plans_it_would_reorder_are_not_resolved():
    """`relorder`'s second guard, and the one pool that proves it is load-bearing.

    SS19's rule is that *an order far above the theoretical one is noise, not a
    bonus*, so a pool-relative reading needs a resolution test or it is exactly the
    rule SS19 forbids. The endpoints are the wrong pair to test: on M01 the spread
    0.4804..0.98647 is resolved many times over, while the **top two** (0.98647 +/-
    0.0096 and 0.98312 +/- 0.0150) are 0.0033 apart against a 2-sigma bar of 0.0357.

    Firing there is not harmless -- the *lower* of those two is M01's best plan by
    the harness's own measurement, so it ranks `2-milstein` over `3-heun-srk` and
    undoes SS10k. Measured: with this guard disabled (`C = 0`) M01 goes back to
    `2-milstein` at regret 2.132 and the arm from 7/9 to 6/9. That is the whole
    reason the guard exists, so it is pinned here.
    """
    def plan(order, se, floor):
        return {"kind": "sde", "observed_order": order, "observed_order_se": se,
                "order_floor": floor, "design_order": floor, "order_check": "true"}

    from verifylib import ranking
    # M01's three, to five figures.
    m01 = [plan(0.48040, 0.01523, 0.5), plan(0.98647, 0.00960, 1.0),
           plan(0.98312, 0.01504, 0.5)]
    assert [rank_study._rel_order(s, m01) for s in m01] == [
        ranking.order(s) for s in m01], "the top two are inside their own error bars"

    # The same pool with the top two separated: now it fires.
    far = [plan(0.48040, 0.01523, 0.5), plan(1.9, 0.0096, 1.0),
           plan(0.98312, 0.01504, 0.5)]
    assert rank_study._rel_order(far[1], far) == 1.0
    assert rank_study._rel_order(far[2], far) < 1.0

    # And with the guard switched off, M01's unresolved pair is ranked after all --
    # the regression this is here to stop.
    off = [rank_study._rel_order(s, m01, 0.0) for s in m01]
    assert off[1] > off[2], "C=0 ranks a pair separated by a tenth of its error bar"


def test_structadm_applies_cost_admissible_to_structure_and_is_measured_harmful():
    """`structadm` -- route (ii) of SS10l. A transplant, not a new rule.

    `ranking.cost_admissible` already argues it for `cost`: a component subordinate
    to accuracy may contribute only where **every** plan in the pool had its accuracy
    measured, since "a component promoted by the absence of the one it is subordinate
    to is not breaking a tie, it is deciding". SS10l measured `structure` in exactly
    that position on M05.

    Recorded **harmful** and not shipped: it fixes M05 on its own (regret 1.000) and
    costs four other pools, because on sciml `accuracy` is unresolved on 7 of 9 pools
    and the rule therefore removes `structure` almost everywhere -- 4/9 and 2.378x
    against the one-shot, where the shipped ranker is 6/9 and 0.855x. The gate still
    has to do what it says, or that measurement was of something else.
    """
    from verifylib import ranking

    resolved = {"kind": "sde", "estimated_rel_error": 1e-4, "resolved": True,
                "invariant_worst_headroom": 0.3, "mean_rel_err": 1e-4}
    unresolved = {"kind": "sde", "invariant_worst_headroom": 0.3}

    pool_ok = [dict(resolved), dict(resolved)]
    assert ranking.cost_admissible(1e-2, pool_ok), "accuracy resolved on both"
    assert "structure" in rank_study._keys("structadm", 1e-2, pool_ok, 0)

    pool_bad = [dict(unresolved), dict(unresolved)]
    assert not ranking.cost_admissible(1e-2, pool_bad)
    keys = rank_study._keys("structadm", 1e-2, pool_bad, 0)
    assert "structure" not in keys, keys
    assert "structure" in ranking.comparable_keys(1e-2, pool_bad), (
        "which is the difference from what ships")


def test_both_is_inert_because_its_two_halves_demand_opposite_things_of_m02():
    """`both:C:K` -- SS10o. `relorder:C` and `ordertie:K` composed, and measured inert.

    The pair looked additive: on the nine sciml pools `relorder:2` repairs M05 and
    misses M02, `ordertie:2` repairs M02 and leaves M05 at 622x, neither is a superset
    of the other, and nothing in them conflicts syntactically. Composed they score
    **bit-identically to `relorder:2` alone** (7/9, geomean 1.109, 0.419x) -- the
    `ordertie` half contributes nothing.

    The reason is the finding, and it is not a tuning failure. `ordertie` repairs M02
    by *abstaining*: the shipped `order` reads 1.0 for all three plans there, so only
    `structure` separates the pool, `thin:K`'s breadth test fails at K = 2, the index
    stands down and the fall-through to the higher `observed_order` picks the right
    plan. `relorder` makes `order` vary. That satisfies the very breadth test whose
    failure was doing the work, the index is re-admitted, and it mis-ranks the pool.
    One half needs that component silent and the other makes it speak; no `C` or `K`
    reconciles them, because they disagree about whether M02 is decidable at all.

    Measured in the **pre-SS10o era**, which is the only era in which the statement
    means anything: the rule this comparison argued for has since shipped, so
    `ranking.order` reads the pool by default and `thin:K`'s breadth test no longer
    fails here. `floor_order_only` restores the component the measurement was made
    against. Without it this test reads as a refutation of its own conclusion.
    """
    def plan(order, se, headroom):
        return {"kind": "sde", "observed_order": order, "observed_order_se": se,
                "order_floor": 1.0, "design_order": 1.0, "order_check": "true",
                "invariant_worst_headroom": headroom}

    from verifylib import ranking
    # M02's three, to seven figures; headrooms ordered as the pool's were.
    m02 = [plan(1.000709, 3.4977e-08, 0.90),
           plan(2.0003835, 7.2051e-08, 0.30),
           plan(1.9999994, 9.7584e-08, 0.35)]

    with rank_study.floor_order_only():
        assert [ranking.order(s, m02) for s in m02] == [1.0, 1.0, 1.0], (
            "the pre-SS10o component carries no information on this pool")
        assert rank_study._keys("ordertie", 1e-2, m02, 2) == (), (
            "so `thin:2`'s breadth test fails and `ordertie` abstains -- which is how "
            "it reaches the fall-through that gets M02 right")

        # `relorder` fires here and points the right way: the top two are ~3200
        # standard errors apart, so guard 2 passes.
        rel = [rank_study._rel_order(s, m02) for s in m02]
        assert rel[1] == 1.0 and rel[2] < 1.0 and rel[0] < rel[2], rel

        # And that is exactly what disarms the other half.
        keys = rank_study._keys("both", 1e-2, m02, 2, rank_study.REL_ORDER_CI)
        assert keys != (), keys
        assert "order" in keys and "structure" in keys, keys

    # Outside that era the pool is decided correctly and on `order`, which is the
    # whole point of what shipped -- pinned here so the two readings cannot be
    # confused for each other.
    assert ranking.order(m02[1], m02) == 1.0 and ranking.order(m02[2], m02) == 0.0


def test_zorder_scales_the_shortfall_by_its_significance_not_its_magnitude():
    """`zorder:C:Z` -- SS10o, and the one reading that repairs M02 and M05 together.

    `relorder` divides the shortfall from the pool's top order by `max(hi, 0.5)`, an
    **absolute** scale. On M02 that is what loses the pool: the top two are 2.0003835
    and 1.9999994, about 3200 combined standard errors apart and 2.46x apart by the
    harness, and the component maps them to 1.0 and 0.999808. `structure` at weight
    0.20 then outvotes `order` at weight 0.25 by far more than the 0.000192 of signal
    it was handed, and the index misses by 0.00062. `relorder` repairs M05 only
    because M05's orders happen to differ in the first decimal -- 0.9650 / 0.9981 /
    1.5851. So the component was never reading the order study; it was reading the
    order study's units.

    Dividing by `sqrt(se_top^2 + se_i^2)` makes it scale-free, and both of
    `relorder`'s guards are kept: this calls it first and respects every abstention,
    so SS19's "an order far above the theoretical one is noise, not a bonus" is still
    enforced before any of it fires. Measured on the nine sciml pools: 8/9, regret
    geomean 1.004, 0/9 outside the harness margin, 0.379x against the one-shot --
    better than every variant priced in SS10h, SS10m or SS10o. The one remaining miss
    is M09 at 1.033, which is *inside* its own harness margin.
    """
    def plan(order, se, floor, headroom):
        return {"kind": "sde", "observed_order": order, "observed_order_se": se,
                "order_floor": floor, "design_order": floor, "order_check": "true",
                "invariant_worst_headroom": headroom}

    m02 = [plan(1.000709, 3.4977e-08, 1.0, 0.90),
           plan(2.0003835, 7.2051e-08, 1.0, 0.30),
           plan(1.9999994, 9.7584e-08, 1.0, 0.35)]

    rel = [rank_study._rel_order(s, m02) for s in m02]
    z = [rank_study._z_order(s, m02) for s in m02]
    assert round(rel[2], 6) == 0.999808, (
        "the magnitude reading shrinks a resolved separation to 1.9e-4")
    assert z[1] == 1.0 and z[2] == 0.0, z
    assert z[2] < rel[2], "the significance reading does not"

    # M05, where `relorder` already worked: the pair-relative reading keeps it.
    m05 = [plan(0.9650, 0.0313, 0.5, 0.2), plan(0.9981, 0.00034, 1.0, 0.2),
           plan(1.5851, 0.0438, 0.5, 0.2)]
    zm05 = [rank_study._z_order(s, m05) for s in m05]
    assert zm05[2] == 1.0 and zm05[0] < 1.0 and zm05[1] < 1.0, zm05

    # Every `relorder` abstention is respected unchanged -- M01's unresolved top two.
    m01 = [plan(0.48040, 0.01523, 0.5, 0.2), plan(0.98647, 0.00960, 1.0, 0.2),
           plan(0.98312, 0.01504, 0.5, 0.2)]
    assert ([rank_study._z_order(s, m01) for s in m01]
            == [rank_study._rel_order(s, m01) for s in m01]), (
        "guard 2 abstains and the significance scale never gets to speak")


def test_zorder_is_winner_take_all_at_the_clip_that_works():
    """What `zorder` *is*, as opposed to how it is parameterised. SS10o.

    This test exists because the first version of SS10o got it wrong and the audit
    caught it. The draft claimed `observed_order_se` is 1e-07 to 1e-08 corpus-wide, so
    that "every separation is thousands of sigma" and `Z` is cosmetic. The real range
    over the nine sciml pools is **3e-08 to 4e-02**; the 1e-07s are M02's alone, four
    orders below the corpus median, on the single pool where they work in `zorder`'s
    favour. The five pools it fires on separate by **3.6 to 3166 sigma**.

    Two things survive that correction and are pinned here.

    `Z` does not change the component's *ranking* at all -- `_z_order` is monotone in
    the shortfall for every clip -- so the knob only sets how hard `order` trades
    against `structure`. Its flatness over `[1, 300]` is robustness, not inertness.

    But at the clip that works the component is still an **indicator**: 0/1 on 5 of 5
    firing pools at `Z = 3`. So the rule is "where both guards pass, the pool's top
    measured order takes the whole `order` weight and the rest take none" -- materially
    stronger than `relorder`, and pinned so it cannot be shipped as the gentler thing
    its description suggests. M06 is the weakest firing case at 3.6 sigma, which is the
    separation the plan says needs a floor the corpus cannot supply.
    """
    def plan(order, se, floor):
        return {"kind": "sde", "observed_order": order, "observed_order_se": se,
                "order_floor": floor, "design_order": floor, "order_check": "true"}

    # M06's three, to the recorded figures: the weakest pool `zorder` fires on, all
    # three plans within 0.25 of order 1.0, and a top-two gap of only ~3.6 sigma.
    m06 = [plan(0.7527756, 9.7e-03, 0.5), plan(1.0025352, 2.3e-04, 1.0),
           plan(1.0068032, 1.2e-03, 1.0)]
    vals = [rank_study._z_order(s, m06) for s in m06]
    assert vals == [0.0, 0.0, 1.0], ("decided outright on 3.6 sigma", vals)

    # `Z` never *reverses* the component -- it is weakly monotone in the shortfall at
    # every clip, so a smaller clip only collapses distinctions into ties (at 0.0) and
    # a larger one only separates them again. That is what the sweep's flatness
    # measures, and it is the reason `Z` cannot buy a different answer, only a softer
    # margin for `structure` to beat.
    for clip in (1.0, 3.0, 30.0, 300.0, 1e5):
        v = [rank_study._z_order(s, m06, rank_study.REL_ORDER_CI, clip) for s in m06]
        assert v[2] == 1.0, (clip, v)
        assert v[2] >= v[1] >= v[0], (clip, v)

    # And it is graded rather than saturated only at a clip far outside the range any
    # resolution test would use -- which is why `Z` buys no gentler rule that works.
    soft = [rank_study._z_order(s, m06, rank_study.REL_ORDER_CI, 1e5) for s in m06]
    assert soft[0] > 0.0 and soft[1] > 0.0, soft


# ---------------------------------------------------------------------------
# The notable corpus, and the stage-0 baselines pre-registered against it.
#
# Unlike the sciml corpus, this one's results file *and* all 27 plan directories
# are committed (`docs/notable-frozen-v5/`), so these are not reasoning tests --
# they are the measurement itself, pinned. `docs/plan-harden-notable.md` SS12d
# registers these numbers as the control an arm is compared against, and a
# pre-registered baseline that silently moves is worse than no baseline.
# ---------------------------------------------------------------------------


def test_a_baseline_with_several_reps_reduces_by_median_not_last_wins():
    """N03 is the one notable entry whose three one-shot reps disagree -- two at
    1.236e-3 and one at 8.163e-3 -- so last-wins would quote whichever rep the file
    happened to end with as Opus's answer. The README's table quotes the median."""
    base = rank_study.c0_errors(rank_study.NOTABLE_C0)
    assert base["N03"] == pytest.approx(0.012359, rel=1e-3)


def test_the_moment_route_gets_a_baseline_column_at_all():
    """Four of the nine notable entries are graded on moments, and the moment route
    records no tolerance beside its error -- so the gate has to come from the module
    that applied it. Before this, `c0_errors` returned nothing for N03, N04, N06 and
    N07 and the comparison simply had no baseline on 4 of 9 rows."""
    base = rank_study.c0_errors(rank_study.NOTABLE_C0)
    assert set(base) == {f"N0{i}" for i in range(1, 10)}
    # The README's own figures, which were computed independently of this file.
    for pid, want in (("N04", 0.016913), ("N06", 0.055049), ("N07", 0.108583)):
        assert base[pid] == pytest.approx(want, rel=1e-3), pid


def test_the_frozen_notable_pools_read_from_the_snapshot_not_the_live_workspace():
    """`workspace/` is gitignored and the next `--fresh` run rewrites it. The 27
    plan directories were snapshotted into `docs/` while the record still matched
    them hash-for-hash, and the corpus must read *that*, or the control drifts."""
    assert rank_study.workspace_for(rank_study.NOTABLE[0]) == \
        "docs/notable-frozen-v5/workspace"
    pools = rank_study.pools(rank_study.NOTABLE)
    assert len(pools) == 9, [p["id"] for p in pools]
    # Every plan's ranker input came from its own `SOLUTION.md`, which is what the
    # conductor reads -- not from the record's truncated copy, and not from another
    # run's directory that happened to have the right name.
    assert {p["source"] for p in pools} == {"metrics"}
    assert sum(len(p["plans"]) for p in pools) == 27


def test_the_stage_zero_rank_replay_reproduces_its_registered_baseline():
    """SS12d, endpoints 1 and 6. The ranker ships the best plan it has on 6 of 9;
    an oracle ranker over the same pools reads 1.651x better than Opus against the
    1.439x that shipped. That gap is the headroom a ranking fix can reach without
    writing a single better plan, and it is why the experiment's primary endpoint is
    the ceiling rather than the win/tie/loss line."""
    pools = rank_study.pools(rank_study.NOTABLE)
    base = rank_study.c0_errors(rank_study.NOTABLE_C0)
    rows = rank_study.study(pools, "current", 0.0, base)
    s = rank_study.summarise(rows)
    assert s["n"] == 9
    assert s["picks_best"] == 6
    # ...of which one is N06, where the "best" is decided at 8e-14 between two plans
    # that are the same map to roundoff (SS13d). A pick the harness cannot separate
    # from the best is not a wrong pick, and on this corpus nothing is separable:
    # every pool's spread is inside the sampling noise, which is why SS14b finds all
    # thirteen ranker variants identical here.
    assert s["picks_best_within_margin"] == 9
    # No pick is outside the harness's own noise margin: `wrong_plan_won` is false on
    # all nine, which is exactly why regret and not the margin flag is the endpoint.
    assert s["outside_margin"] == 0
    assert s["vs_c0"] == pytest.approx(0.69464, abs=1e-5)
    assert s["ceiling_vs_c0"] == pytest.approx(0.60557, abs=1e-5)
    assert s["beats_c0"] == 2 and s["ceiling_beats_c0"] == 3
    # The three pools the ranker leaves something on the table in, and by how much.
    regret = {r["id"]: r["regret"] for r in rows}
    assert regret["N09"] == pytest.approx(2.754, abs=5e-3)
    assert regret["N05"] == pytest.approx(1.212, abs=5e-3)
    assert regret["N07"] == pytest.approx(1.030, abs=5e-3)
