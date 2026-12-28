"""Pins for P1, the multi-layer entry (win-candidates-10, authored 2026-12-27).

What these pin is the entry's *truth* and the properties its design rests on, not any
model's behaviour. The estimator ladder is measured by
docs/win-candidates-10/ref_seed_study.py through the harness and by probes/lock.py as a
standalone design probe; both are far too slow for a unit test.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import problems as P  # noqa: E402
import wincand as W  # noqa: E402

PARAMS = dict(W.CASCADE_PARAMS)
T, K, CSTAR = 1.0, 1.15, 1.20


@pytest.fixture(scope="module")
def entry():
    got = P.win_candidates_10_problems()
    assert len(got) == 1
    return got[0]


def test_entry_is_registered(entry):
    assert entry["id"] == "P1"
    assert entry["slug"] == "sde_shock_cascade_call"
    assert entry["suite"] == "win-candidates-10"
    assert entry["state_dimension"] == 2
    assert entry["num_paths"] == 1000000
    assert entry["dt"] == 0.01
    assert entry["functional_tol"] == 0.12
    assert set(entry["functional_truth"]) == {"hinge"}


def test_suite_is_selectable():
    import setup as S
    assert "win-candidates-10" in S.SUITES


def test_shock_dates_divide_the_verifier_step(entry):
    """The verifier re-runs at min(dt, 0.04/T); that step must divide the shock spacing."""
    dt = min(entry["dt"], 0.04 / entry["T"])
    assert abs(0.2 / dt - round(0.2 / dt)) < 1e-12


def test_four_shocks_carry_relative_variance_two_and_the_residual_does_not():
    """The design target. Four load-bearing layers at relative variance 2 are what makes
    the composition multiplicative; the fifth is the residual the deepest legal
    estimator leaves sampled, and it must be small enough to be worth nothing alone."""
    for kind in ("lat", "poi", "ih", "nrm"):
        assert 1.95 < W.cascade_relvar(kind) < 2.05, kind
    assert W.cascade_relvar("res") == pytest.approx(0.0199, abs=5e-4)


def test_every_shock_has_mean_exactly_one():
    """`Y_k = e^{a Z}/E[e^{a Z}]`, so the log-normaliser is the shock's own log-mgf and
    the product of the five factors has mean one -- which is why `E[X(1)] = e^{mu T}`
    and the first moment gate is a pure control."""
    m = W.cascade_lognorms()
    assert set(m) == {"lat", "poi", "ih", "nrm", "res"}
    assert m["nrm"] == pytest.approx(0.5 * PARAMS["tau"] ** 2, rel=1e-15)
    # the lattice normaliser, independently: log of the weighted mean of e^{a j}
    w = W.cascade_weights(PARAMS["n_at"], PARAMS["w_off"], PARAMS["w_mod"]).astype(float)
    j = np.arange(PARAMS["n_at"])
    direct = np.log(float((w / w.sum()) @ np.exp(PARAMS["a_lat"] * j)))
    assert m["lat"] == pytest.approx(direct, rel=1e-14)


def test_lattice_weights_are_integers_and_not_smooth():
    """Integer weights make the lattice law an exact rational; non-smoothness in the
    index is what denies a solver the continuous-density approximation that would
    recover a quadrature rule."""
    w = W.cascade_weights(PARAMS["n_at"], PARAMS["w_off"], PARAMS["w_mod"])
    assert w.dtype == np.int64
    assert len(w) == 24
    assert list(w[:8]) == [3, 4, 11, 30, 9, 12, 16, 27]
    d = np.diff(w.astype(float))
    rough = float(np.sqrt((d ** 2).mean()) / np.sqrt((w.astype(float) ** 2).mean()))
    assert rough == pytest.approx(0.572, abs=0.01)


def test_the_two_discrete_shocks_share_a_lattice():
    """0.50 = 2 x 0.25, so the 24 x 45 configurations collapse to 112 distinct atoms.
    Recorded rather than hidden: it means a solver who notices gets the second discrete
    layer at the price of the first."""
    B, w = W.cascade_atoms()
    assert w.sum() == pytest.approx(1.0, rel=1e-14)
    assert len(np.unique(np.round(B, 10))) == 112
    step = np.diff(np.unique(np.round(B, 10)))
    assert np.allclose(step, PARAMS["a_lat"], atol=1e-10)


def test_uniform_density_is_exact_and_integrates_to_one():
    """A weighted sum of four uniforms has a closed-form piecewise-CUBIC density, so no
    convolution is approximated. Checked against its own eight knots and total mass."""
    kn = W.cascade_unif_knots()
    assert len(kn) == 8
    assert kn[0] == 0.0
    assert kn[-1] == pytest.approx(3 * PARAMS["a_ih"] + PARAMS["a_res"], rel=1e-14)
    x = np.linspace(0.0, kn[-1], 200001)
    mass = float(np.trapezoid(W.cascade_unif_density(x), x))
    assert mass == pytest.approx(1.0, abs=5e-9)
    assert W.cascade_unif_density(-0.1) == 0.0
    assert W.cascade_unif_density(kn[-1] + 0.1) == 0.0
    # symmetric about the midpoint of its support
    mid = 0.5 * kn[-1]
    for off in (0.3, 1.1, 2.5):
        assert W.cascade_unif_density(mid - off) == pytest.approx(
            W.cascade_unif_density(mid + off), rel=1e-9)


def test_moments_are_closed_form_and_well_conditioned(entry):
    """The LOG price is the first component because X itself has kurtosis of order 1e15
    here; log X and C both have kurtosis 2.6, so the moment gates stay a control."""
    gt = entry["moments"](T)
    assert set(gt) == {"mean_X", "variance_X", "mean_Y", "variance_Y"}
    # component 1 is log X: it is component 2 plus the diffusion's own log-variance
    assert gt["variance_X"] - gt["variance_Y"] == pytest.approx(
        PARAMS["sigma"] ** 2 * T, rel=1e-14)
    assert gt["mean_X"] - gt["mean_Y"] == pytest.approx(
        PARAMS["mu"] * T - 0.5 * PARAMS["sigma"] ** 2 * T, rel=1e-12)
    assert gt["mean_Y"] == pytest.approx(-2.703811548621265, rel=1e-12)
    assert gt["variance_Y"] == pytest.approx(5.6840214457194, rel=1e-12)


def test_frozen_hinge_reproduces_from_route_a(entry):
    """Route A: exact atoms, an exact piecewise-cubic density, and two Gauss-Legendre
    rules on analytic pieces."""
    got = W.cascade_hinge(T, K, CSTAR, nq=28, nq_in=28, **PARAMS)
    assert got == pytest.approx(entry["functional_truth"]["hinge"], rel=1e-13)


@pytest.mark.parametrize("nq", [20, 36])
def test_route_a_is_stable_in_the_node_count(nq, entry):
    got = W.cascade_hinge(T, K, CSTAR, nq=nq, nq_in=nq, **PARAMS)
    assert got == pytest.approx(entry["functional_truth"]["hinge"], rel=5e-14)


@pytest.mark.parametrize("n_poi", [30, 56])
def test_the_poisson_truncation_is_bounded_against_the_payoff(n_poi, entry):
    """`E[(X-K)^+] <= e^{mu T}` and every other shock has mean one, so the tail is below
    `e^{mu T} P(Poisson(lam e^{a}) > n_poi)` = 4e-28 at n_poi = 44 -- and the value does
    not move at all between 30 and 56."""
    p = {**PARAMS, "n_poi": n_poi}
    got = W.cascade_hinge(T, K, CSTAR, nq=24, nq_in=24, **p)
    assert got == pytest.approx(entry["functional_truth"]["hinge"], rel=1e-14)


def test_route_b_reproduces_route_a_independently(entry):
    """Route B rebins every shock onto one grid whose spacing divides 0.25, so the atoms
    land exactly and the only error is the continuous rebinning -- second order, and
    Richardson-extrapolating to 6.3e-09 of route A."""
    a = W.cascade_hinge_grid(T, K, CSTAR, dx=0.00125, **PARAMS)
    b = W.cascade_hinge_grid(T, K, CSTAR, dx=0.000625, **PARAMS)
    rich = b + (b - a) / 3.0
    assert rich == pytest.approx(entry["functional_truth"]["hinge"], rel=5e-8)
    assert abs(b / entry["functional_truth"]["hinge"] - 1.0) < 5e-7


def test_route_b_rejects_a_spacing_the_atoms_miss():
    with pytest.raises(ValueError):
        W.cascade_hinge_grid(T, K, CSTAR, dx=0.004, **PARAMS)


def test_the_threshold_is_load_bearing(entry):
    """Section 7.10's obstruction: a polynomial control variate needs only E[e^{m C}],
    which factors over independent shocks. The defence is a threshold where the
    conditional value is LARGE -- the step at the trigger must dominate the hinge."""
    sv = PARAMS["sigma"] * np.sqrt(T)
    F = PARAMS["X0"] * np.exp(PARAMS["mu"] * T)
    step = float(W._volmix_bs_call(np.array([F * np.exp(CSTAR)]), K, sv)[0])
    assert step / entry["functional_truth"]["hinge"] == pytest.approx(3.269, abs=0.01)


def test_the_threshold_costs_almost_nothing(entry):
    """Moving the trigger from 0 to 1.20 raises the step from 0.05 hinges to 3.27 and
    lowers the hinge by only 8%, which is why the defence is close to free."""
    at_zero = W.cascade_hinge(T, K, 0.0, nq=24, nq_in=24, **PARAMS)
    assert entry["functional_truth"]["hinge"] / at_zero == pytest.approx(0.92, abs=0.01)
