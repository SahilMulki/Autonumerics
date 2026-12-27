"""Pins for O1, the atomic-lattice entry (win-candidates-9, authored 2026-12-27).

What these pin is the entry's *truth* and the properties the design rests on, not any
model's behaviour. The ladder itself is measured by docs/win-candidates-9/probes/study.py
and the discarded designs by probes/discarded.py; both are too slow for a unit test.
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import problems as P  # noqa: E402
import wincand as W  # noqa: E402

PARAMS = dict(W.LATVOL_PARAMS)
LAT_KEYS = ("n_seg", "n_at", "u0", "du", "w_off", "w_mod")


@pytest.fixture(scope="module")
def entry():
    got = P.win_candidates_9_problems()
    assert len(got) == 1
    return got[0]


def test_entry_is_registered(entry):
    assert entry["id"] == "O1"
    assert entry["slug"] == "sde_lattice_vol_call"
    assert entry["suite"] == "win-candidates-9"
    assert entry["state_dimension"] == 2
    assert entry["num_paths"] == 400000
    assert entry["dt"] == 0.01
    assert entry["functional_tol"] == 0.08
    assert set(entry["functional_truth"]) == {"hinge"}


def test_suite_is_selectable():
    import setup as S
    assert "win-candidates-9" in S.SUITES


def test_quarters_divide_the_verifier_step(entry):
    """The verifier re-runs at min(dt, 0.04/T); that step must divide the quarter."""
    dt = min(entry["dt"], 0.04 / entry["T"])
    dseg = entry["T"] / PARAMS["n_seg"]
    assert abs(dseg / dt - round(dseg / dt)) < 1e-12


def test_weights_are_integers_and_non_smooth():
    w = W.latvol_weights(PARAMS["n_at"], PARAMS["w_off"], PARAMS["w_mod"])
    assert w.dtype.kind == "i"
    assert w.min() >= PARAMS["w_off"]
    assert list(w[:8]) == [2, 3, 6, 11, 18, 4, 15, 5]
    # the design needs these NOT to look like a smooth density
    f = w.astype(float)
    assert np.diff(f).std() / f.std() > 1.2


def test_lattice_law_is_exact_and_collapses():
    L, p, denom = W.latvol_lattice_law(1.0, **{k: PARAMS[k] for k in LAT_KEYS})
    # 253 atoms where the configuration tensor has 64^4
    assert len(L) == PARAMS["n_seg"] * (PARAMS["n_at"] - 1) + 1 == 253
    assert PARAMS["n_at"] ** PARAMS["n_seg"] == 16777216
    assert denom == int(W.latvol_weights(PARAMS["n_at"], PARAMS["w_off"],
                                         PARAMS["w_mod"]).sum()) ** PARAMS["n_seg"]
    assert abs(p.sum() - 1.0) < 1e-14
    assert (p > 0).all()
    # the atoms are an arithmetic lattice, which is what makes the collapse possible
    d = np.diff(L)
    assert np.allclose(d, d[0], rtol=0, atol=1e-15)


def test_lattice_law_matches_a_direct_tensor_on_a_small_case():
    """Two quarters and eight atoms: the convolution must equal the explicit tensor."""
    kw = dict(n_seg=2, n_at=8, u0=PARAMS["u0"], du=PARAMS["du"],
              w_off=PARAMS["w_off"], w_mod=PARAMS["w_mod"])
    L, p, _ = W.latvol_lattice_law(1.0, **kw)
    w = W.latvol_weights(8, PARAMS["w_off"], PARAMS["w_mod"]).astype(float)
    w = w / w.sum()
    u = PARAMS["u0"] + PARAMS["du"] * np.arange(8)
    tot = {}
    for i in range(8):
        for j in range(8):
            key = round(0.5 * (u[i] + u[j]), 12)
            tot[key] = tot.get(key, 0.0) + w[i] * w[j]
    for ell, pm in zip(L, p, strict=True):
        assert tot[round(ell, 12)] == pytest.approx(pm, rel=1e-13)


def test_theta_density_is_a_probability_density():
    xs, wn = np.polynomial.legendre.leggauss(60)
    mass = mean = 0.0
    for i in range(PARAMS["n_seg"]):
        tt = i + 0.5 + 0.5 * xs
        ft = W.latvol_theta_density(tt, PARAMS["n_seg"])
        # the last piece decays to 0 at the top of the support, so values there are
        # rounding noise around zero rather than genuine negatives
        assert (ft >= -1e-15).all()
        mass += 0.5 * float(wn @ ft)
        mean += 0.5 * float(wn @ (ft * tt))
    assert mass == pytest.approx(1.0, abs=1e-13)
    exact = PARAMS["n_seg"] * 5.0 * math.gamma(1.5) * math.gamma(5.0) / math.gamma(6.5)
    assert mean == pytest.approx(exact, rel=1e-13)
    assert W.latvol_theta_density(np.array([-0.5, 4.5]), PARAMS["n_seg"]).tolist() \
        == [0.0, 0.0]


def test_theta_density_is_continuous_at_the_knots():
    """The pieces are exact, so they must agree AT the knot, to rounding.

    Evaluated piece by piece rather than by straddling the knot with a small offset:
    a straddle measures the density's own derivative, which is O(1) here, and not the
    agreement between the two polynomials.
    """
    loc = W._latvol_theta_pieces(PARAMS["n_seg"])
    for i in range(len(loc) - 1):
        a = float(np.polyval(loc[i][::-1], 1.0))       # piece i at its right end
        b = float(loc[i + 1][0])                        # piece i+1 at its left end
        # absolute, not relative: the pieces' coefficient sums reach 47, so float
        # Horner rounding is ~1e-14 absolute while the density itself falls to 6e-5
        assert abs(a - b) < 1e-13


def test_frozen_truth_reproduces_from_route_a(entry):
    v = W.latvol_hinge(1.0, 1.15, 0.22, nq=64, **PARAMS)
    assert v == pytest.approx(entry["functional_truth"]["hinge"], rel=1e-14)


def test_route_a_is_node_independent():
    vals = [W.latvol_hinge(1.0, 1.15, 0.22, nq=n, **PARAMS) for n in (32, 64, 96)]
    assert max(vals) - min(vals) < 1e-16 * 10 * max(vals)


def test_route_b_reproduces_route_a(entry):
    """An FFT grid density, a different algorithm, must land on the same number."""
    b = W.latvol_hinge_fft(1.0, 1.15, 0.22, ng=8000, **PARAMS)
    assert b == pytest.approx(entry["functional_truth"]["hinge"], rel=5e-8)


def test_moment_gates_are_closed_form_and_exact(entry):
    m = entry["moments"](entry["T"])
    # E[X] = X0 e^{mu T} exactly: the stochastic exponential is a martingale
    assert m["mean_X"] == pytest.approx(PARAMS["X0"] * math.exp(PARAMS["mu"]), rel=1e-15)
    # E[V] = n_seg * dseg * (E[u] + c E[th]), both finite sums
    w = W.latvol_weights(PARAMS["n_at"], PARAMS["w_off"], PARAMS["w_mod"]).astype(float)
    w = w / w.sum()
    u = PARAMS["u0"] + PARAMS["du"] * np.arange(PARAMS["n_at"])
    eth = 5.0 * math.gamma(1.5) * math.gamma(5.0) / math.gamma(6.5)
    assert m["mean_Y"] == pytest.approx(float(w @ u) + PARAMS["c_idio"] * eth, rel=1e-13)
    assert m["variance_X"] > 0.0 and m["variance_Y"] > 0.0


def test_threshold_sits_inside_the_support_of_v():
    """A trigger in the tail would make the entry a rare-event problem instead."""
    L, p, _ = W.latvol_lattice_law(1.0, **{k: PARAMS[k] for k in LAT_KEYS})
    cp = (1.0 / PARAMS["n_seg"]) * PARAMS["c_idio"]
    assert L.min() < 0.22 < L.max() + cp * PARAMS["n_seg"]
    # and it is binding: a meaningful share of the lattice mass sits on each side
    share = float(p[L >= 0.22].sum())
    assert 0.05 < share < 0.95


def test_description_states_the_law_the_solver_must_sample(entry):
    d = entry["description"]
    for frag in ("0.0100 + 0.0055 * j", "w_j = 2 + (j * j mod 23)",
                 "10 theta (1 - theta^2)^4", "1 - (1 - theta^2)^5",
                 "K = 1.15,  vstar = 0.22"):
        assert frag in d, frag
