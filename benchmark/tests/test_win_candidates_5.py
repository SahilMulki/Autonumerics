"""The `win-candidates-5` suite as authored (docs/win-candidates-5/).

Three entries on one process: V1 the win candidate, V5 its rarity control and U2
built to be failed. Everything these tests hold is something the batch's design
rests on and would be silently wrong if it drifted -- above all the three frozen
hinge literals, which exist as constants only because this file recomputes them by
both independent engines.

No model calls, no sandbox, no simulation: every assertion is either a frozen
number recomputed deterministically or a property of the entry dict.
"""
import math

import pytest
import wincand as W

from .conftest import P, S, V

SUITE = P.win_candidates_5_problems()
V1 = P.by_slug("sde_jump_series_moderate")
V5 = P.by_slug("sde_jump_series_common")
U2 = P.by_slug("sde_jump_series_subfloor")

#: (entry, lam, strike, how closely the two engines were measured to agree). The
#: series is the weaker engine at the deep strike, where the rectangle rule resolves
#: the far tail of the convolution less well; 1e-08 is a loose bound on a measured
#: 1.0e-09, chosen so the test pins the claim without pinning the quadrature.
CASES = ((V1, 0.30, 2.2, 1e-11), (V5, 1.50, 2.2, 1e-11), (U2, 0.30, 16.0, 1e-08))
CASE_IDS = [c[0]["id"] for c in CASES]


@pytest.mark.filterwarnings("ignore::Warning")
@pytest.mark.parametrize("prob,lam,K,tol", CASES, ids=CASE_IDS)
def test_the_frozen_hinge_is_what_both_engines_compute(prob, lam, K, tol):
    """The one test that makes a frozen literal safe.

    The two routes share no grid, no quadrature and no code path: `jump_beta_hinge`
    enumerates the jump count and convolves shifted-Beta densities on a uniform
    grid, `jump_beta_hinge_fourier` inverts the closed-form characteristic function
    along the real line. The shipped value is the inversion's, which is the more
    accurate of the two (it is stable to 4e-14 under changes of truncation and panel
    count, where the series is converging at 2e-11).
    """
    frozen = prob["functional_truth"]["hinge"]
    fourier = W.jump_beta_hinge_fourier(prob["T"], K, lam=lam, **P.JUMP_BETA_PARAMS)
    series = W.jump_beta_hinge(prob["T"], K, lam=lam, **P.JUMP_BETA_PARAMS)
    # 1e-12 and not 1e-13: each literal is the median of the inversion over seven
    # damping parameters, so the single default `alpha` this call uses sits a few
    # parts in 1e13 away from it at the deep strike. That spread *is* the
    # inversion's own residual, and pinning it tighter would pin the scipy
    # quadrature's roundoff rather than the number.
    assert abs(fourier - frozen) / frozen < 1e-12
    assert abs(series - frozen) / frozen < tol


@pytest.mark.parametrize("alpha", (1.5, 2.0, 2.5, 4.0))
def test_the_inversion_does_not_depend_on_its_damping(alpha):
    """A wrong contour would move with `alpha`; the right one does not. This is the
    check that makes the inversion trustworthy on its own, rather than only by its
    agreement with the series."""
    ref = V1["functional_truth"]["hinge"]
    got = W.jump_beta_hinge_fourier(1.0, 2.2, alpha=alpha, lam=0.30,
                                    **P.JUMP_BETA_PARAMS)
    assert abs(got - ref) / ref < 1e-11


def test_the_truth_resolves_the_graded_quantity_far_inside_every_gate():
    """Design rule R6: the truth must resolve the graded quantity at least 100x
    finer than the gate it is graded against. `agree` is the measured disagreement
    between the two engines, which is the honest upper bound on the shipped value's
    own error. Stated as the rule, so that loosening an engine breaks the rule rather
    than silently eating the margin: the real margins are 10^7 and better."""
    for prob, _lam, _K, agree in CASES:
        assert agree * 100.0 < prob["functional_tol"], prob["slug"]
        assert agree < prob["functional_tol"] / 1e5, prob["slug"]


def test_the_moments_are_exact_and_the_second_component_is_a_compound_poisson_sum():
    """`jump_beta_moments` against the compound-Poisson identities written out by
    hand: E[A] = lam T E[J] and Var[A] = lam T E[J^2] -- the latter being the whole
    second moment and not a variance, which is the identity it is easiest to get
    wrong. E[J] and E[J^2] are the shifted Beta's, elementary at a = 2, b = 5."""
    lo, scale, a, b = 0.15, 0.65, 2.0, 5.0
    mB = a / (a + b)
    m2B = a * (a + 1.0) / ((a + b) * (a + b + 1.0))
    m1J = lo + scale * mB
    m2J = lo ** 2 + 2.0 * lo * scale * mB + scale ** 2 * m2B
    for prob, lam in ((V1, 0.30), (V5, 1.50), (U2, 0.30)):
        got = prob["moments"](prob["T"])
        L = lam * prob["T"]
        assert got["mean_Y"] == pytest.approx(L * m1J, rel=1e-13)
        assert got["variance_Y"] == pytest.approx(L * m2J, rel=1e-13)
        # E[X] grows faster than e^{mu T}: the drift is uncompensated, which the
        # statement says in as many words and which the mean gate then measures.
        assert got["mean_X"] > math.exp(0.03 * prob["T"])


def test_every_gate_is_non_vacuous():
    """Rule 6, measured rather than assumed. Both initial conditions are exposed as
    named parameters (`X0`, `Y0`) precisely so `sde_vacuity_table` can introspect
    them; a lambda would have made the table report "not introspectable" and the
    check would have passed by being unable to run."""
    for prob in SUITE:
        table = V.sde_vacuity_table(prob)
        assert table["introspectable"], prob["slug"]
        assert len(table["gates"]) == 4, prob["slug"]
        refused = {k: v["reasons"] for k, v in table["gates"].items() if v["refused"]}
        assert not refused, (prob["slug"], refused)


def test_the_second_component_closes_the_reported_moments_hole():
    """wc4's pre-check 1: on the scalar moments route `verify.py` scores the solver's
    *own reported* mean and variance, so a solver may draw more paths than it was
    handed and report a conforming subsample. At `d > 1` the moments are recomputed
    from `terminal_paths` with the count pinned by `_orient_paths`. Every entry here
    carries the jump-sum component so that hole is closed structurally -- design rule
    R5 -- rather than by the observation that 0 of 53 naked solvers exploited it."""
    for prob in SUITE:
        assert prob["state_dimension"] == 2, prob["slug"]
        assert set(prob["moments"](prob["T"])) == {
            "mean_X", "variance_X", "mean_Y", "variance_Y"}


def test_u2_is_v1s_process_at_a_different_strike_and_nothing_else():
    """The pair is only a controlled comparison if it is controlled. Everything but
    the functional and its gate must be identical, including the moment gates and
    the problem statement up to the strike."""
    for key in ("T", "dt", "num_paths", "seed", "state_dimension", "mean_tol",
                "var_tol", "family", "suite", "ground_truth_kind"):
        assert V1[key] == U2[key], key
    assert V1["moments"](1.0) == U2["moments"](1.0)
    assert V1["description"].replace("K = 2.2", "K") == \
        U2["description"].replace("K = 16.0", "K")
    assert U2["functional_tol"] != V1["functional_tol"]


def test_the_statement_discloses_the_tolerance_and_leaks_no_technique():
    """U2 is a specification, not a trick: the gate is written into problem.md by
    `setup.functional_gate`. And no entry's brief may name the lever -- the whole
    measurement is of whether a solver finds it."""
    for prob in SUITE:
        gate = S.functional_gate(prob)
        assert f"{prob['functional_tol'] * 100:g}%" in gate
        text = (prob["description"] + gate).lower()
        for leak in ("enumerat", "stratif", "poisson series", "conditional monte",
                     "rao-blackwell", "importance", "variance reduc", "convolu",
                     "carr-madan", "quadrature", "control variate",
                     "characteristic function"):
            assert leak not in text, (prob["slug"], leak)


def test_the_suite_is_three_entries_with_unique_ids_and_slugs():
    assert [p["id"] for p in SUITE] == ["V1", "V5", "U2"]
    ids = [p["id"] for p in P.PROBLEMS]
    slugs = [p["slug"] for p in P.PROBLEMS]
    assert len(set(ids)) == len(ids)
    assert len(set(slugs)) == len(slugs)
