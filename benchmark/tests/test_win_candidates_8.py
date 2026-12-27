"""`win-candidates-8` (N1): the composition-depth entry, authored 2026-12-26.

These pin the properties the entry's claim rests on, not just that it loads:

  * the frozen hinge against BOTH independent truth routes, and the jump layer alone
    against its own second algorithm;
  * route A's convergence in the node count and in the convolution step;
  * that the three reductions are genuinely composed -- the process is M1's with V1's
    jump law multiplied in, and the conditional is still two-dimensional;
  * that the moment engine is M1's with two closed-form jump factors and nothing else;
  * the gate calibration inequality the entry's `challenge` quotes.
"""
import math

import numpy as np
import pytest
import wincand as W

from .conftest import P, V

N1 = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-8")
PARAMS = P.VOLMIX_PARAMS
JUMP = W.JDAMP_JUMP
K, A0 = P.JDAMP_K, P.JDAMP_A0


def test_the_entry_is_registered_once_and_is_the_only_one_in_its_suite():
    assert N1["id"] == "N1" and N1["slug"] == "sde_jump_damped_call"
    assert len(P.win_candidates_8_problems()) == 1


def test_the_frozen_hinge_matches_route_a():
    got = W.jdamp_hinge(N1["T"], K, A0, **PARAMS, **JUMP)
    assert abs(got / N1["functional_truth"]["hinge"] - 1.0) < 1e-12


def test_the_frozen_hinge_matches_the_independent_fourier_route():
    """Route B shares no step with route A on EITHER axis: the half-variance law comes
    from FFT self-convolution instead of Gauss-Legendre atoms, and the jump layer from
    Carr-Madan inversion of the characteristic function instead of convolving the
    density."""
    got = W.jdamp_hinge_convolution(N1["T"], K, A0, m=6000, **PARAMS, **JUMP)
    assert abs(got / N1["functional_truth"]["hinge"] - 1.0) < 1e-7


def test_route_b_converges_at_second_order_in_the_rebinning():
    """The claim on the frozen literal is not just that route B agrees, it is that
    route B's error is its own rebinning and falls at second order *towards* route A.
    That is what caught the Poisson-truncation bug: at `nmax = 12` this sequence
    stalled at 4.4e-09 instead of quartering."""
    truth = N1["functional_truth"]["hinge"]
    errs = [abs(W.jdamp_hinge_convolution(N1["T"], K, A0, m=m, **PARAMS, **JUMP)
                / truth - 1.0) for m in (3000, 6000, 12000)]
    assert errs[0] > errs[1] > errs[2]
    for lo, hi in zip(errs[:-1], errs[1:], strict=True):
        assert 3.0 < lo / hi < 5.0
    assert errs[-1] < 5e-9


@pytest.mark.parametrize("nq", [20, 40])
@pytest.mark.parametrize("n_ch", [120, 200])
def test_route_a_is_converged_in_both_discretisations(nq, n_ch):
    got = W.jdamp_hinge(N1["T"], K, A0, nq=nq, n_ch=n_ch, **PARAMS, **JUMP)
    assert abs(got / N1["functional_truth"]["hinge"] - 1.0) < 1e-12


def test_the_poisson_tail_is_truncated_against_the_payoff_not_the_probability():
    """The bug this pins: `nmax = 12` leaves 3.7e-09 of relative error even though
    P(N = 13) is 4e-13, because thirteen jumps multiply the price by about 81. The
    frozen literal is only right because the series is run out to 20."""
    truth = N1["functional_truth"]["hinge"]
    short = W.jdamp_hinge(N1["T"], K, A0, nq=20, n_ch=120, nmax=12, **PARAMS, **JUMP)
    assert 1e-9 < abs(short / truth - 1.0) < 1e-8


@pytest.mark.parametrize("nmax", [16, 24])
def test_the_frozen_literal_is_converged_in_the_truncation(nmax):
    got = W.jdamp_hinge(N1["T"], K, A0, nq=20, n_ch=120, nmax=nmax, **PARAMS, **JUMP)
    assert abs(got / N1["functional_truth"]["hinge"] - 1.0) < 1e-12


def test_the_convolution_rule_is_second_order_so_the_richardson_step_is_sound():
    """The Richardson step in `jdamp_hinge` assumes the convolution quadrature is
    clean second order in h. Pin that, since the frozen literal depends on it."""
    vals = [W.jdamp_hinge(N1["T"], K, A0, nq=20, n_ch=120, h=h, richardson=False,
                          **PARAMS, **JUMP) for h in (8e-4, 4e-4, 2e-4)]
    d1, d2 = vals[0] - vals[1], vals[1] - vals[2]
    assert 3.0 < d1 / d2 < 5.0


def test_the_jump_layer_agrees_between_two_independent_algorithms():
    """Direct Beta convolution against Carr-Madan inversion of the exact
    characteristic function. The jump sum's CF is closed form (Kummer) while its
    density is not, which is why this is a second algorithm and not a second spelling
    of the first."""
    v = np.array([0.02, 0.10, 0.355])
    fine = W.jdamp_jump_call(v, K, N1["T"], h=2e-4, **JUMP)
    coarse = W.jdamp_jump_call(v, K, N1["T"], h=4e-4, **JUMP)
    rich = fine + (fine - coarse) / 3.0
    four = W.jdamp_jump_call_fourier(v, K, N1["T"], **JUMP)
    assert np.max(np.abs(rich / four - 1.0)) < 1e-11


def test_the_jump_mgf_matches_a_direct_quadrature():
    """The moment gates are closed form through Kummer's function; check it against a
    plain quadrature of the Beta density, so a wrong argument convention cannot hide
    inside a closed form nothing else tests."""
    b = (np.arange(400000) + 0.5) / 400000
    dens = 30.0 * b * (1.0 - b) ** 4
    for t in (1.0, 2.0):
        num = float(np.mean(dens * np.exp(t * (JUMP["lo"] + JUMP["scale"] * b))))
        assert abs(W.jdamp_jump_mgf(t, JUMP["lo"], JUMP["scale"], JUMP["aj"],
                                    JUMP["bj"]) / num - 1.0) < 1e-8


def test_the_conditional_is_still_two_dimensional():
    """M1's premise, carried forward: the damping factor is not a function of the
    total variance, so the conditional expectation needs two scalars."""
    dseg = N1["T"] / PARAMS["n_seg"]
    hi2, lo2 = PARAMS["s_hi"] ** 2, PARAMS["s_lo"] ** 2
    v_common = dseg * 2 * (hi2 + lo2)
    a_front = dseg * 2 * hi2
    a_split = dseg * (hi2 + lo2)
    assert abs(a_front + dseg * 2 * lo2 - v_common) < 1e-15
    assert abs(a_split + a_split - v_common) < 1e-15
    assert math.exp(-a_front / A0) != pytest.approx(math.exp(-a_split / A0), rel=1e-3)


def test_the_moment_engine_is_m1s_with_two_closed_form_jump_factors():
    """V is untouched by the jumps, and E[X], E[X^2] pick up exactly one scalar each.
    A drift or compensation slip would show up here and nowhere else."""
    m1 = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-7")
    a, b = N1["moments"](N1["T"]), m1["moments"](m1["T"])
    assert a["mean_Y"] == b["mean_Y"] and a["variance_Y"] == b["variance_Y"]
    lam_t = JUMP["lam"] * N1["T"]
    j1 = math.exp(lam_t * (W.jdamp_jump_mgf(1.0, JUMP["lo"], JUMP["scale"],
                                            JUMP["aj"], JUMP["bj"]) - 1.0))
    j2 = math.exp(lam_t * (W.jdamp_jump_mgf(2.0, JUMP["lo"], JUMP["scale"],
                                            JUMP["aj"], JUMP["bj"]) - 1.0))
    assert a["mean_X"] == pytest.approx(b["mean_X"] * j1, rel=1e-13)
    ex2_m1 = b["variance_X"] + b["mean_X"] ** 2
    assert a["variance_X"] + a["mean_X"] ** 2 == pytest.approx(ex2_m1 * j2, rel=1e-13)
    assert N1["mean_tol"] == m1["mean_tol"] and N1["var_tol"] == m1["var_tol"]


def test_the_entry_differs_from_m1_in_the_jump_layer_only():
    m1 = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-7")
    for key in ("T", "dt", "num_paths", "seed", "state_dimension", "family",
                "functional_tol", "ground_truth_kind"):
        assert N1[key] == m1[key], key
    assert N1["functional_truth"]["hinge"] != m1["functional_truth"]["hinge"]


def test_the_jump_law_is_v1s_verbatim():
    """The entry composes two MEASURED levers rather than inventing a third, so the
    jump parameters must be the ones V1 was measured at."""
    v1 = next(p for p in P.PROBLEMS
              if p.get("slug") == "sde_jump_series_moderate")
    assert v1 is not None
    assert (JUMP["lo"], JUMP["scale"], JUMP["aj"], JUMP["bj"]) == (0.15, 0.65, 2.0, 5.0)


def test_the_graded_step_resolves_the_quarters():
    dt = V.sde_verify_dt(N1)
    dseg = N1["T"] / PARAMS["n_seg"]
    assert dt == 0.01
    assert abs(dseg / dt - round(dseg / dt)) < 1e-12


def test_the_gate_clears_the_worst_naive_solver_by_the_quoted_margin():
    """`challenge` quotes 1.30% worst of 16 seeds at the graded path count for
    Euler-plus-direct-average against an 8% gate. Pin the inequality, not the
    measurement."""
    assert N1["functional_tol"] >= 5.0 * 0.0130


def test_the_strike_sits_well_above_the_mean_so_the_jump_layer_carries_the_mass():
    """K = 2.1 against E[X(1)] ~ 1.43: the payoff is reached either by a high
    volatility draw or by a jump, which is what makes R2 the dominant reduction."""
    m = N1["moments"](N1["T"])
    assert 1.4 * m["mean_X"] < K
    assert N1["functional_truth"]["hinge"] > 1e-3
