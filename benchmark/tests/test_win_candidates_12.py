"""Pins for R1, the pre-registered negative (win-candidates-12, authored 2026-12-28).

What these pin is the entry's *truth* and the identity its second route rests on, not
any model's behaviour. The estimator ladder is measured by
docs/win-candidates-12/ref_seed_study.py through the harness and is far too slow for a
unit test.

The variance-inflation identity is the thing worth pinning hardest, because it is
derived in `wincand.py` rather than quoted and because the whole independence of the
two truth routes rests on it. Four independent handles are checked: the two engines
against each other across the sharpness dial, the identity against direct Gaussian
quadrature where both sides are closed form, the inversion's independence of its own
truncation, and the limits `sharp -> 0` and `sharp -> inf`.

The first version of the inversion route was wrong by 23% because
`jump_beta_logchf` rebuilds its drift from whatever `sigma` it is handed, so inflating
the variance moved the drift too. `test_two_engines_agree` is the test that would have
caught it, which is why it runs across five sharpnesses and not one.
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import problems as P  # noqa: E402
import wincand as W  # noqa: E402

T, K, SHARP, LAM = 1.0, 2.2, 2.0, 1.50
PROBIT = 0.33232491421766047
PROC = dict(lam=LAM, mu=0.03, sigma=0.20, X0=1.0,
            lo=0.15, scale=0.65, a=2.0, b=5.0)


@pytest.fixture(scope="module")
def entry():
    got = P.win_candidates_12_problems()
    assert len(got) == 1
    return got[0]


def test_entry_is_registered(entry):
    assert entry["id"] == "R1"
    assert entry["slug"] == "sde_jump_series_probit"
    assert entry["suite"] == "win-candidates-12"
    assert entry["state_dimension"] == 2
    assert entry["num_paths"] == 400000
    assert entry["dt"] == 0.04
    assert entry["functional_tol"] == 0.009
    assert set(entry["functional_truth"]) == {"probit"}
    assert entry["functional_truth"]["probit"] == PROBIT


def test_suite_is_selectable():
    import setup as S
    assert "win-candidates-12" in S.SUITES


def test_process_is_V5s_verbatim(entry):
    """The entry's whole design is that V5 is its control: same process, one payoff
    changed. If any process parameter drifts apart from V5's, the comparison the entry
    is built on stops being attributable to the payoff."""
    v5 = next(p for p in P.PROBLEMS if p["slug"] == "sde_jump_series_common")
    for field in ("T", "dt", "num_paths", "seed", "state_dimension", "family",
                  "mean_tol", "var_tol"):
        assert entry[field] == v5[field], field
    # The moments closure must be the same intensity, which is what `lam` controls.
    assert entry["moments"].keywords["lam"] == v5["moments"].keywords["lam"] == LAM


def test_frozen_literal_is_recomputed_by_both_engines():
    """A frozen truth literal is only safe if something recomputes it. The repo has
    already lost a certification once to a truth constant that nothing checked."""
    ser = W.jump_beta_probit(T=T, K=K, sharp=SHARP, nmax=24, **PROC)
    inv = W.jump_beta_probit_inversion(T=T, K=K, sharp=SHARP, **PROC)
    assert abs(inv - PROBIT) / PROBIT < 1e-15
    assert abs(ser - inv) / inv < 1e-12


@pytest.mark.parametrize("sharp", [0.5, 1.0, 2.0, 4.0, 8.0])
def test_two_engines_agree(sharp):
    """Across the sharpness dial, not just at the entry's own setting.

    The series route convolves Beta densities on a uniform grid; the inversion route
    integrates a characteristic function along the real line and is the only one of the
    two that touches a confluent hypergeometric. They share no grid, no quadrature and
    no special function, so agreement is evidence and not self-consistency.
    """
    ser = W.jump_beta_probit(T=T, K=K, sharp=sharp, nmax=24, **PROC)
    inv = W.jump_beta_probit_inversion(T=T, K=K, sharp=sharp, **PROC)
    assert abs(ser - inv) / abs(inv) < 1e-12


def test_variance_inflation_identity_where_both_sides_are_closed_form():
    """`E[Phi(sharp (log X - log K))] = P(log Xtilde > log K)` with the Brownian
    variance inflated by `1/sharp^2`, checked on the ZERO-JUMP term, where the left
    side is a Gaussian quadrature and the right side is one call to Phi."""
    from scipy.integrate import quad
    from scipy.stats import norm
    mu, sigma, X0 = PROC["mu"], PROC["sigma"], PROC["X0"]
    m0 = (mu - 0.5 * sigma ** 2) * T
    klog = math.log(K)
    for sharp in (0.5, 1.0, 2.0, 8.0):
        s2 = sigma ** 2 * T + 1.0 / sharp ** 2
        identity = float(norm.cdf((math.log(X0) + m0 - klog) / math.sqrt(s2)))
        brute = quad(lambda z, sh=sharp: norm.cdf(
            sh * (math.log(X0) + m0 + sigma * math.sqrt(T) * z - klog))
            * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi),
            -12.0, 12.0, limit=400, epsabs=1e-16, epsrel=1e-13)[0]
        assert abs(identity - brute) / abs(brute) < 1e-12, sharp


def test_inversion_is_independent_of_its_truncation():
    """A wrong contour or a missed branch would move with the truncation; this is the
    check that the inversion is actually converged rather than merely stable."""
    vals = [W.jump_beta_probit_inversion(
        T=T, K=K, sharp=SHARP, cuts=c, **PROC)
        for c in ((0.0, 5.0, 20.0, 80.0, 400.0),
                  (0.0, 5.0, 20.0, 80.0, 400.0, 2000.0),
                  (0.0, 2.0, 10.0, 50.0, 200.0, 1000.0, 5000.0))]
    assert max(vals) - min(vals) < 1e-14 * abs(vals[0])


def test_sharpness_limits_bracket_the_digital():
    """As `sharp -> inf` the probit becomes the digital `1{X(1) > K}`, and the digital
    is the `sharp = inf` end of the same inversion: both are `P(log X > log K)` with
    the inflation term gone. As `sharp -> 0` it tends to 1/2."""
    digital = W.jump_beta_probit_inversion(T=T, K=K, sharp=1e8, **PROC)
    assert abs(digital - 0.2564989) < 1e-6
    flat = W.jump_beta_probit_inversion(T=T, K=K, sharp=1e-6, **PROC)
    assert abs(flat - 0.5) < 1e-6
    # Monotone in the sharpness, between those two ends.
    vals = [W.jump_beta_probit_inversion(T=T, K=K, sharp=s, **PROC)
            for s in (0.5, 1.0, 2.0, 4.0, 8.0)]
    assert all(a > b for a, b in zip(vals[:-1], vals[1:], strict=True))
    assert vals[-1] > digital and vals[0] < flat


def test_probit_is_a_smoothed_digital_not_a_different_payoff(entry):
    """The graded value must sit between the digital and 1/2 -- if it did not, the
    payoff would not be the smoothing of the digital the statement claims it is."""
    digital = W.jump_beta_probit_inversion(T=T, K=K, sharp=1e8, **PROC)
    assert digital < entry["functional_truth"]["probit"] < 0.5


def test_gate_is_calibrated_against_the_worst_naive_solver(entry):
    """0.9% is 2.1x the worst of 24 seeds over both naive routes, the same multiple
    V5's 2.5% is above its own worst. Pinned as a RATIO so that the two entries cannot
    drift apart in gate shape, which is what makes them comparable."""
    v5 = next(p for p in P.PROBLEMS if p["slug"] == "sde_jump_series_common")
    assert entry["functional_tol"] < v5["functional_tol"]
    # The worst naive error measured in docs/win-candidates-12/probes/gate.json.
    worst_naive = 4.2542e-03
    assert 2.0 <= entry["functional_tol"] / worst_naive <= 2.2


def test_exact_raw_moments_of_the_jump_sum_match_the_density_route():
    """The bypass needs `E[S_N^k]` without the law of `S_N`. The two must agree, or the
    entry's claim that the moments are reachable without the law is wrong."""
    lo, scale, a, b = PROC["lo"], PROC["scale"], PROC["a"], PROC["b"]
    dens, grids = W._jump_sum_densities(2e-4, 16, lo, scale, a, b)
    eb = np.ones(7)
    for j in range(1, 7):
        eb[j] = eb[j - 1] * (a + j - 1.0) / (a + b + j - 1.0)
    m1 = np.array([sum(math.comb(k, j) * lo ** (k - j) * scale ** j * eb[j]
                       for j in range(k + 1)) for k in range(7)])
    cur = np.zeros(7)
    cur[0] = 1.0
    L = LAM * T
    w0 = math.exp(-L)
    tot = w0 * cur.copy()
    for n in range(1, 17):
        cur = np.array([sum(math.comb(k, j) * cur[j] * m1[k - j]
                            for j in range(k + 1)) for k in range(7)])
        tot = tot + math.exp(-L) * L ** n / math.factorial(n) * cur
    # Same quantity, from the convolved densities instead.
    bydens = np.zeros(7)
    bydens[0] = w0
    for n in range(1, 17):
        wn = math.exp(-L) * L ** n / math.factorial(n)
        for k in range(7):
            bydens[k] += wn * float(np.sum(dens[n] * grids[n] ** k) * 2e-4)
    bydens[0] = 1.0
    for k in range(1, 7):
        assert abs(tot[k] - bydens[k]) / bydens[k] < 1e-6, k
