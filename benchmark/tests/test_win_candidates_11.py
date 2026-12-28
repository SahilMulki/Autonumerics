"""Pins for Q1, the regime-occupation entry (win-candidates-11, authored 2026-12-28).

What these pin is the entry's *truth* and the properties its design rests on, not any
model's behaviour. The estimator ladder is measured by
docs/win-candidates-11/ref_seed_study.py through the harness and by probes/lock.py as a
standalone design probe; both are far too slow for a unit test.

The occupation-time law is the thing worth pinning hardest: it is derived in
`wincand.py` rather than quoted, so an error in it would be invisible to any comparison
with the literature. Five independent handles on it are checked here -- total mass,
moments against the generator, the Bessel form against the bare series, the second
quadrature route, and the `K -> 0` identity that must return `E[X(T)] = X0 e^{mu T}`.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import problems as P  # noqa: E402
import wincand as W  # noqa: E402

T, K, TAU_LO, TAU_HI = 1.0, 1.25, 0.50, 0.70
HINGE = 1.6108588692250479e-02


@pytest.fixture(scope="module")
def entry():
    got = P.win_candidates_11_problems()
    assert len(got) == 1
    return got[0]


def test_entry_is_registered(entry):
    assert entry["id"] == "Q1"
    assert entry["slug"] == "sde_regime_corridor_call"
    assert entry["suite"] == "win-candidates-11"
    assert entry["state_dimension"] == 2
    assert entry["num_paths"] == 1000000
    assert entry["dt"] == 0.01
    assert entry["functional_tol"] == 0.06
    assert set(entry["functional_truth"]) == {"hinge"}


def test_suite_is_selectable():
    import setup as S
    assert "win-candidates-11" in S.SUITES


def test_gate_is_tighter_than_every_sibling_on_this_axis(entry):
    """6% is the batch's one deliberate harness change, and it is the point of the batch
    as much as the entry is: P1's 12% gate put the ranker's saturation line at 1.2e-03 and
    hid a 3,215x spread between its plans.  At 6% a plan that stops at conditional Monte
    Carlo and one that integrates the occupation time exactly score differently."""
    sibs = [p["functional_tol"] for p in P.PROBLEMS
            if str(p.get("suite", "")).startswith("win-candidates-")
            and p.get("functional_tol") and p["id"] in ("V1", "L1", "M1", "N1", "O1", "P1")]
    assert entry["functional_tol"] <= min(sibs)
    # the saturation line the ranker's accuracy component sits at
    assert entry["functional_tol"] / 100.0 == pytest.approx(6.0e-04)


# ---------------------------------------------------------------- the occupation law

def test_the_law_is_a_probability_measure():
    """Atom plus density must integrate to exactly one.  This is the single check that
    would catch a wrong normalising constant in the derived density."""
    x, w = W._regime_gl(400, 0.0, T)
    mass = float(w @ W.regime_occ_density(x, T))
    assert mass + W.regime_occ_atom(T) == pytest.approx(1.0, abs=1e-12)


def test_the_atom_is_a_fifth_of_the_probability():
    """`e^{-r_hi T}`.  The corridor excludes it, so a solver that renormalises a recalled
    density over (0, T) is wrong by a SILENT 1/(1 - atom) with no missing region to show
    it -- 25.3% against a 6% gate."""
    assert W.regime_occ_atom(T) == pytest.approx(0.20189651799466, abs=1e-12)
    assert 1.0 / (1.0 - W.regime_occ_atom(T)) == pytest.approx(1.2529704, abs=1e-6)


def test_moments_from_the_density_match_the_generator():
    """The density and the 2x2 matrix exponential are independent constructions; they
    agree on five moments.  The generator route is also the BYPASS this entry has to
    survive, so it is pinned in its own right."""
    x, w = W._regime_gl(400, 0.0, T)
    f = W.regime_occ_density(x, T)
    gen = W.regime_occ_moments(T, 4)
    for k in range(5):
        quad = float((w * f) @ x ** k) + W.regime_occ_atom(T) * T ** k
        assert quad == pytest.approx(gen[k], rel=1e-10), k


def test_the_bessel_form_and_the_bare_series_agree():
    """The solver sandbox has no scipy, so the series is the route a solver can write.
    They are different expressions for the same object and must not drift apart."""
    xs = np.array([1e-4, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.9999])
    a = W.regime_occ_density(xs, T)
    b = W.regime_occ_density_series(xs, T)
    assert np.max(np.abs(a - b) / a) < 1e-14


def test_the_density_is_bounded_at_both_ends():
    """`f(0+) = r_hi e^{-r_lo T}` and `f(T-) = e^{-r_hi T}(r_hi + r_lo r_hi T)`.  Neither
    end is singular, which is why eight Gauss-Legendre nodes reach 4e-16 on the corridor
    and why the designed estimator is CHEAP -- what it costs is knowing the law."""
    p = W.REGIME_PARAMS
    assert float(W.regime_occ_density(1e-12, T)) == pytest.approx(
        p["r_hi"] * np.exp(-p["r_lo"] * T), rel=1e-6)
    assert float(W.regime_occ_density(T - 1e-12, T)) == pytest.approx(
        np.exp(-p["r_hi"] * T) * (p["r_hi"] + p["r_lo"] * p["r_hi"] * T), rel=1e-6)


# ---------------------------------------------------------------- the functional

def test_frozen_hinge_is_reproduced_by_route_a():
    assert W.regime_hinge(T, K, TAU_LO, TAU_HI) == pytest.approx(HINGE, rel=1e-14)


def test_hinge_is_stable_in_the_node_count():
    """Eight nodes are already at machine precision; the published literal must not
    depend on the rule's size."""
    vals = [W.regime_hinge(T, K, TAU_LO, TAU_HI, nq=n, nu=200, panels=1)
            for n in (8, 16, 48, 240)]
    assert max(abs(v - HINGE) / HINGE for v in vals) < 1e-14


def test_hinge_agrees_with_the_independent_midpoint_route():
    """Route B shares nothing with route A but the conditional Black formula: a midpoint
    rule rather than Gauss-Legendre, and the bare series rather than any Bessel call.
    This route is what found the real defect in the series' log-factorial table, which
    left it 46.8% off -- a route that shares the first one's machinery cannot do that."""
    v = W.regime_hinge_grid(T, K, TAU_LO, TAU_HI, n=256, levels=3, nu=1200)
    d = np.diff(v)
    assert d[0] / d[1] == pytest.approx(4.0, abs=0.05)      # second order, cleanly
    rich = v[-1] + (v[-1] - v[-2]) / 3.0
    assert rich == pytest.approx(HINGE, rel=3e-8)


def test_zero_strike_over_the_whole_range_returns_the_forward():
    """`E[1 * (X - 0)^+] = E[X(T)] = X0 e^{mu T}` exactly.  One identity that tests the
    density normalisation, the atom, the inner integration over the shock and the Black
    formula at once -- and it reaches the atom, which the graded corridor does not."""
    p = W.REGIME_PARAMS
    got = W.regime_hinge(T, 1e-9, 0.0, T, nq=400, nu=200, panels=14) + 1e-9
    assert got == pytest.approx(p["X0"] * np.exp(p["mu"] * T), rel=1e-13)


# ---------------------------------------------------------------- the design

def test_the_first_moment_carries_no_occupation_information(entry):
    """`E[X(T)] = X0 e^{mu T}` whatever the chain does: the shock is mean one and the
    `-Sigma/2` compensator is exact conditional on the volatility path.  So the mean gate
    is a control on the simulation and cannot be passed by getting the regime wrong --
    and cannot be used to reverse-engineer the law either."""
    p = W.REGIME_PARAMS
    m = entry["moments"](T)
    assert m["mean_X"] == pytest.approx(p["X0"] * np.exp(p["mu"] * T), rel=1e-14)
    hot = entry["moments"](T, r_hi=5.0, r_lo=0.2)
    assert hot["mean_X"] == pytest.approx(m["mean_X"], rel=1e-14)
    assert hot["mean_Y"] != pytest.approx(m["mean_Y"], rel=1e-6)


def test_integrated_variance_is_affine_in_the_occupation_time():
    """The whole entry rests on this: the volatility path enters the terminal law through
    one scalar and nothing else."""
    p = W.REGIME_PARAMS
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    s = W.regime_sigma_total(t, T)
    assert np.allclose(np.diff(s, 2), 0.0, atol=1e-15)
    assert s[0] == pytest.approx(p["sig_lo"] ** 2 * T, rel=1e-14)
    assert s[-1] == pytest.approx(p["sig_hi"] ** 2 * T, rel=1e-14)


def test_the_residual_shock_is_mean_one_and_not_free_to_neglect():
    """P1's residual could be dropped for nothing; this one cannot.  Taking Y == 1 biases
    the functional by 3.98e-03, which caps that route at 1.57x over naive and leaves it
    36x worse than the deepest designed rung -- so the deterministic route is held out by
    accuracy and not only by the two-count gate."""
    u, w = W._regime_gl(400, 0.0, 1.0)
    assert float(w @ np.exp(W.regime_res_logshock(u))) == pytest.approx(1.0, rel=1e-13)
    dropped = W.regime_hinge(T, K, TAU_LO, TAU_HI, a_res=1e-12)
    assert abs(dropped - HINGE) / HINGE == pytest.approx(3.982e-03, rel=0.02)


def test_the_corridor_excludes_the_atom_and_fires_on_a_fifth_of_paths():
    x, w = W._regime_gl(400, TAU_LO, TAU_HI)
    assert float(w @ W.regime_occ_density(x, T)) == pytest.approx(0.2038, abs=5e-4)
    assert TAU_HI < T                      # the atom at tau = T is outside, deliberately
