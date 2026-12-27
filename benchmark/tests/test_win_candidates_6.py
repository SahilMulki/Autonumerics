"""The `win-candidates-6` suite as authored (docs/win-candidates-6/).

One entry, L1, built to answer the question batch 5 left open: batch 5's margin came
from a *discrete* latent that enumeration removes exactly, and whether a continuous
latent carries the same margin was unmeasured. Everything held here is something the
entry's design rests on and would be silently wrong if it drifted -- above all the
frozen hinge literal, which exists as a constant only because this file recomputes it
by both independent engines.

No model calls, no sandbox, no simulation: every assertion is either a frozen number
recomputed deterministically or a property of the entry dict.
"""
import math

import pytest
import wincand as W

from .conftest import P, S, V

SUITE = P.win_candidates_6_problems()
L1 = P.by_slug("sde_vol_mixture_quarters")


def test_the_suite_is_one_entry_in_its_own_suite():
    """Its own suite, so that batch 4's recorded 3-entry screen denominator cannot
    move -- the same reason every earlier batch got one."""
    assert [p["id"] for p in SUITE] == ["L1"]
    assert "win-candidates-6" in S.SUITES
    assert L1["suite"] == "win-candidates-6"


def test_the_frozen_hinge_is_what_both_engines_compute():
    """The one test that makes the frozen literal safe.

    The two routes share no step: `volmix_hinge` is a product-rule Gauss-Legendre
    tensor over the four latents with a Black-Scholes inner, `volmix_hinge_convolution`
    builds the law of the integrated variance by FFT convolution and integrates
    against it with a Riemann sum. The shipped value is the tensor's, which is the
    spectrally convergent one; the convolution route is first order in its grid and
    is therefore bounded loosely here, at 1e-09 against a measured 7.1e-12 at
    `ng = 2^23`, so the test pins the claim and not the quadrature.
    """
    frozen = L1["functional_truth"]["hinge"]
    a = W.volmix_hinge(1.0, 1.8, **P.VOLMIX_PARAMS)
    assert abs(a / frozen - 1.0) < 1e-12
    c = W.volmix_hinge_convolution(1.0, 1.8, ng=1 << 22, **P.VOLMIX_PARAMS)
    assert abs(c / frozen - 1.0) < 1e-09


@pytest.mark.parametrize("nq", (40, 50, 70, 80))
def test_the_reference_route_is_converged_in_its_node_count(nq):
    """A product rule's value is only a reference if it has stopped moving. Measured
    spread over node counts 40-80 is 3.6e-14 relative; 1e-12 is a loose bound on it."""
    frozen = L1["functional_truth"]["hinge"]
    assert abs(W.volmix_hinge(1.0, 1.8, nq=nq, **P.VOLMIX_PARAMS) / frozen - 1.0) < 1e-12


def test_the_moment_gates_are_the_bias_axis_control_and_are_not_closed_form_by_luck():
    """`E[X(T)] = X0 e^{mu T}` exactly -- the volatility is independent of the
    Brownian motion and enters only through `-V/2 + sqrt(V) Z`, so the mixture cannot
    move the first moment. That identity is the cheapest check that the engine is
    describing the process the statement describes."""
    m = L1["moments"](L1["T"])
    assert m["mean_X"] == pytest.approx(math.exp(0.03 * 1.0), rel=1e-15)
    # E[V] = n_seg * dseg * E[s^2] with theta's first two moments; independent of the
    # quadrature that the second moment of X needs.
    b, a_ = 5.0, 2.0
    m1 = b * math.exp(math.lgamma(1.0 + 1 / a_) + math.lgamma(b) - math.lgamma(1.0 + 1 / a_ + b))
    m2 = b * math.exp(math.lgamma(1.0 + 2 / a_) + math.lgamma(b) - math.lgamma(1.0 + 2 / a_ + b))
    Es2 = 0.10 ** 2 + 2 * 0.10 * 0.50 * m1 + 0.50 ** 2 * m2
    assert m["mean_Y"] == pytest.approx(4 * 0.25 * Es2, rel=1e-14)
    assert m["variance_X"] > 0.0 and m["variance_Y"] > 0.0


@pytest.mark.parametrize("nq", (200, 800))
def test_the_second_moment_quadrature_is_converged(nq):
    """`E[e^V]` is a one-dimensional integral and not a closed form, because
    `s(theta)^2` is affine in `theta` *and* in `theta^2`. It is a reference only
    because it has converged: measured to 1e-13 over node counts 200-800."""
    ref = L1["moments"](L1["T"])
    got = W.volmix_moments(1.0, nq=nq, Y0=0.0, **P.VOLMIX_PARAMS)
    assert got["variance_X"] == pytest.approx(ref["variance_X"], rel=1e-12)


def test_the_graded_step_resolves_the_quarters():
    """The volatility is piecewise constant on quarters, so a discretising solver can
    only be correct if the graded step divides 0.25 -- and the verifier re-runs at
    `min(dt, 0.04/T)`, which is the step that actually has to divide it."""
    dt = V.sde_verify_dt(L1)
    assert dt == pytest.approx(0.01, rel=1e-15)
    steps = 0.25 / dt
    assert steps == pytest.approx(round(steps), abs=1e-9)


def test_the_gate_leaves_a_correct_naive_solver_room():
    """The calibration claim, as an inequality rather than prose. The direct average's
    worst of 24 seeds is 2.63% and Euler-Maruyama at the graded 100 steps biases the
    hinge by 1.54% under common random numbers, so a solver that does both naive
    things lands near 4.2%; the gate has to sit clear of that or the entry fails
    correct solvers, which is the false FAIL D04's calibration pass caught."""
    assert L1["functional_tol"] >= 1.5 * (0.0263 + 0.0154)


def test_the_latent_quantile_in_the_statement_inverts_its_density():
    """The statement gives both `f` and `F`; if they disagreed the entry would be
    unanswerable. `F(th) = 1 - (1 - th^2)^5` and `f = dF/dth = 10 th (1 - th^2)^4`."""
    th, w = W._volmix_nodes(2.0, 5.0, 200)
    # the weights already carry the density, so they integrate it to one
    assert float(sum(w)) == pytest.approx(1.0, rel=1e-13)
    for t in (0.1, 0.4, 0.8):
        num = ((1.0 - (1.0 - (t + 1e-6) ** 2) ** 5) - (1.0 - (1.0 - (t - 1e-6) ** 2) ** 5)) / 2e-6
        assert num == pytest.approx(10.0 * t * (1.0 - t * t) ** 4, rel=1e-6)


def test_the_entry_declares_the_fields_its_route_needs():
    assert L1["state_dimension"] == 2
    assert L1["ground_truth_kind"] == "exact"
    assert set(L1["functional_truth"]) == {"hinge"}
    assert L1["num_paths"] == 400000 and L1["T"] == 1.0
    for field in ("mean_tol", "var_tol", "functional_tol"):
        assert L1[field] > 0.0
