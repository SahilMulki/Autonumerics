"""The accuracy refinement: the graded error, re-measured where it measured nothing.

`sde/driver._accuracy_seed_study` and `sde/driver._accuracy_refine` fire on the same
condition -- the graded error sits inside its own sampling bar -- and resolve
different questions. ``k`` seeds shrink the bar on the *median* and answer "is this
plan at its floor". A larger sample shrinks the bar on *this estimate* and answers
"is this plan more accurate than that one", which is the question the ranker asks
and the one nothing in the kernel answered: on the wc3 `sde_localised_stiff_rational`
pool (2026-12-06) the two best plans reported 5.54e-04 and 6.82e-06 against a common
``mc_se_rel`` of 0.00231 -- 4x and 339x their own estimates -- and the pool shipped
the plan carrying 185x the error.

Nothing here may move a score. The refinement writes reporting fields that
`ranking.accuracy_is_resolved` reads; the gates, the rubric and ``certified`` all
keep reading the graded run, because raising the sample under a solver after it has
been graded would be grading a different call than the problem specifies.
"""

import pytest

from verifylib.kernel.sde.driver import (
    ACCURACY_REFINE_MAX_FACTOR,
    _accuracy_refine,
    _refine_memory_factor,
)

# The wc3 G03 plan 1 numbers: a real bias, 4x inside its own bar.
E_GRADED, BAR = 5.539e-4, 0.00462


def _shrinking(err, *, n0=400_000, bar=BAR):
    """A regrade whose bar falls as 1/sqrt(n) and whose error does not -- which is
    the premise the whole measurement rests on, and the one a seed study cannot
    exploit because it leaves each draw's sample size where it was."""
    def regrade(n):
        return err, bar * (n0 / n) ** 0.5
    return regrade


def test_the_factor_targets_the_bar_falling_under_the_estimate():
    got = _accuracy_refine(_shrinking(E_GRADED), num_paths=400_000, e_fine=E_GRADED,
                           bar=BAR, max_factor=ACCURACY_REFINE_MAX_FACTOR)
    assert got["ran"] and not got["capped"]
    # (bar / e)^2 = 69.6, rounded up to the next power of two.
    assert got["wanted_factor"] == pytest.approx(69.57, rel=1e-3)
    assert got["factor"] == 128
    assert got["mc_se_rel"] < got["rel_error"] and got["resolved"]


def test_an_already_resolved_error_is_not_refined():
    """The whole point is to spend paths only where the graded number means nothing.
    A plan that measured its own error gets no extra solve, and the decision is
    recorded -- "this was already resolved" is evidence and silence is not."""
    got = _accuracy_refine(_shrinking(0.01), num_paths=400_000, e_fine=0.01,
                           bar=BAR, max_factor=ACCURACY_REFINE_MAX_FACTOR)
    assert not got["ran"] and "already resolved" in got["reason"]


def test_an_unreachable_factor_is_capped_and_says_so():
    """The wc3 plan 2 case. Resolving a 339x-inside-its-bar estimate against itself
    needs about 10^11 paths and that factor does not exist at any budget. What the
    capped run still buys is the *gap*: a bar 16x below the graded one, which can
    sit under the other plan's estimate even when it is nowhere near this plan's."""
    got = _accuracy_refine(_shrinking(6.82e-6), num_paths=400_000, e_fine=6.82e-6,
                           bar=BAR, max_factor=ACCURACY_REFINE_MAX_FACTOR)
    assert got["ran"] and got["capped"] and not got["resolved"]
    assert got["factor"] == ACCURACY_REFINE_MAX_FACTOR
    assert got["mc_se_rel"] < E_GRADED       # below the *other* plan's estimate
    assert got["mc_se_rel"] > got["rel_error"]   # and still not below its own


def test_the_memory_bound_overrides_the_factor():
    got = _accuracy_refine(_shrinking(E_GRADED), num_paths=400_000, e_fine=E_GRADED,
                           bar=BAR, max_factor=ACCURACY_REFINE_MAX_FACTOR,
                           memory_factor=4.0)
    assert got["ran"] and got["factor"] == 4
    assert got["num_paths"] == 1_600_000


def test_the_memory_factor_is_half_the_measured_headroom():
    """Half, because the projection scales the whole peak -- interpreter and numpy
    overhead included -- and so under-estimates the factor a solver can take. A
    diagnostic that turns a comfortable graded call into an allocation failure has
    cost the run the measurement it was spending the paths on."""
    assert _refine_memory_factor({"peak_mem_mb": 100.0,
                                  "mem_mb_limit": 8000.0}) == 40.0
    assert _refine_memory_factor({}) is None
    assert _refine_memory_factor({"peak_mem_mb": 0.0, "mem_mb_limit": 8000.0}) is None
    # Never below 1: a graded call already at the ceiling simply gets no refinement.
    assert _refine_memory_factor({"peak_mem_mb": 9000.0,
                                  "mem_mb_limit": 8000.0}) == 1.0


def test_switching_it_off_runs_no_solver():
    calls = []

    def regrade(n):
        calls.append(n)
        return E_GRADED, BAR
    got = _accuracy_refine(regrade, num_paths=400_000, e_fine=E_GRADED, bar=BAR,
                           max_factor=0)
    assert not got["ran"] and not calls


def test_an_error_of_exactly_zero_is_not_refined():
    """`ranking.accuracy`'s rule, here too: a zero error is the signature of an
    output that did not respond to the sample at all, so it is unmeasured rather
    than perfect, and more paths cannot change that."""
    got = _accuracy_refine(_shrinking(0.0), num_paths=400_000, e_fine=0.0, bar=BAR,
                           max_factor=ACCURACY_REFINE_MAX_FACTOR)
    assert not got["ran"]


def test_a_solver_that_fails_at_the_larger_sample_is_recorded_not_raised():
    got = _accuracy_refine(lambda n: None, num_paths=400_000, e_fine=E_GRADED,
                           bar=BAR, max_factor=ACCURACY_REFINE_MAX_FACTOR)
    assert not got["ran"] and "did not return" in got["reason"]
    assert got["factor"] == 128
