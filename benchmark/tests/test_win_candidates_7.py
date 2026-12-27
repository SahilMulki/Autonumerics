"""`win-candidates-7` (M1): the two-latent-conditional entry, authored 2026-12-26.

These pin the properties the entry's claim rests on, not just that it loads:

  * the frozen hinge against BOTH independent truth routes;
  * route A's spectral convergence in the node count;
  * that the conditional really is *two*-dimensional -- the damping factor is not a
    function of the total variance, which is the whole premise;
  * that the moment engine is literally L1's, so the two entries differ only in the
    functional;
  * that the graded step divides the quarter length, and the gate calibration
    inequality the entry's `challenge` quotes.
"""
import math

import numpy as np
import pytest
import wincand as W

from .conftest import P, V

M1 = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-7")
PARAMS = P.VOLMIX_PARAMS
K, A0 = P.VDAMP_K, P.VDAMP_A0


def test_the_entry_is_registered_once_and_is_the_only_one_in_its_suite():
    assert M1["id"] == "M1" and M1["slug"] == "sde_variance_damped_call"
    assert len(P.win_candidates_7_problems()) == 1


def test_the_frozen_hinge_matches_route_a():
    got = W.vdamp_hinge(M1["T"], K, A0, **PARAMS)
    assert abs(got / M1["functional_truth"]["hinge"] - 1.0) < 1e-12


def test_the_frozen_hinge_matches_the_independent_convolution_route():
    """Route B shares no step with route A: FFT self-convolution of the segment law
    plus a midpoint rule, against route A's product Gauss-Legendre."""
    got = W.vdamp_hinge_convolution(M1["T"], K, A0, **PARAMS)
    assert abs(got / M1["functional_truth"]["hinge"] - 1.0) < 1e-7


def test_route_b_converges_at_second_order_in_the_rebinning():
    truth = M1["functional_truth"]["hinge"]
    errs = [abs(W.vdamp_hinge_convolution(M1["T"], K, A0, ng=1 << 20, m=m) / truth - 1.0)
            for m in (2000, 4000, 8000)]
    assert errs[0] > errs[1] > errs[2]
    for lo, hi in zip(errs[:-1], errs[1:], strict=True):          # each doubling should quarter the error
        assert 3.0 < lo / hi < 5.0


@pytest.mark.parametrize("nq", [40, 50, 70, 80])
def test_route_a_is_spectrally_converged_in_the_node_count(nq):
    got = W.vdamp_hinge(M1["T"], K, A0, nq=nq, **PARAMS)
    assert abs(got / M1["functional_truth"]["hinge"] - 1.0) < 1e-12


def test_the_conditional_is_genuinely_two_dimensional():
    """The premise: the damping factor is NOT a function of the total variance.

    Two latent draws with the same V but different A must give different payoffs --
    otherwise the conditional collapses to one scalar and the entry measures nothing
    that L1 did not already measure.
    """
    dseg = M1["T"] / PARAMS["n_seg"]
    s_lo, s_hi = PARAMS["s_lo"], PARAMS["s_hi"]
    # same multiset of volatilities, permuted across the halves -> same V, different A
    hi2, lo2 = s_hi ** 2, s_lo ** 2
    v_common = dseg * 2 * (hi2 + lo2)
    a_front = dseg * 2 * hi2          # both high quarters in the first half
    a_split = dseg * (hi2 + lo2)      # one of each
    assert abs(a_front + dseg * 2 * lo2 - v_common) < 1e-15
    assert abs(a_split + a_split - v_common) < 1e-15
    assert math.exp(-a_front / A0) != pytest.approx(math.exp(-a_split / A0), rel=1e-3)


def test_the_moment_engine_is_l1s_unchanged():
    """The two entries share a moment axis exactly, so only the functional differs."""
    l1 = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-6")
    a, b = M1["moments"](M1["T"]), l1["moments"](l1["T"])
    assert set(a) == set(b)
    for k in a:
        assert a[k] == b[k], k
    assert M1["mean_tol"] == l1["mean_tol"] and M1["var_tol"] == l1["var_tol"]


def test_the_entry_differs_from_l1_in_the_functional_only():
    l1 = next(p for p in P.PROBLEMS if p.get("suite") == "win-candidates-6")
    for key in ("T", "dt", "num_paths", "seed", "state_dimension", "family",
                "functional_tol", "ground_truth_kind"):
        assert M1[key] == l1[key], key
    assert M1["functional_truth"]["hinge"] != l1["functional_truth"]["hinge"]


def test_the_graded_step_resolves_the_quarters():
    dt = V.sde_verify_dt(M1)
    dseg = M1["T"] / PARAMS["n_seg"]
    assert dt == 0.01
    assert abs(dseg / dt - round(dseg / dt)) < 1e-12


def test_the_gate_clears_the_worst_naive_solver_by_the_quoted_margin():
    """`challenge` quotes 2.04% worst of 24 seeds for Euler-plus-direct-average
    against an 8% gate. Pin the inequality, not the measurement."""
    assert M1["functional_tol"] >= 3.5 * 0.0204


def test_the_damping_factor_spans_the_range_the_entry_claims():
    """`a0` is chosen so the second scalar moves the payoff rather than perturbing
    it: exp(-A/a0) must span roughly 0.03 to 0.90 over the latent's support."""
    at, wt = W._vdamp_half_atoms(M1["T"], PARAMS["n_seg"], PARAMS["s_lo"],
                                 PARAMS["s_hi"], PARAMS["a"], PARAMS["b"], 40)
    d = np.exp(-at / A0)
    assert d.min() < 0.05 and d.max() > 0.85
    assert 0.3 < float(np.sum(wt * d)) < 0.6
