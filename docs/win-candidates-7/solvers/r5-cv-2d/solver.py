"""Conditional MC plus a degree-6 polynomial control variate in (A, B).

Rung r5, and the ceiling this suite is calibrated against: 766.9x over r1. The
control means are exact rationals -- E[theta^m] = 3840/((m+2)(m+4)(m+6)(m+8)(m+10))
-- so the estimator carries no grid and therefore no grid bias."""
import math

import numpy as np

MU, X0, S_LO, S_HI, A_K, B_K, NSEG = 0.03, 1.0, 0.10, 0.60, 2.0, 5.0, 4
K_STRIKE, A0 = 1.45, 0.05

_erf = np.frompyfunc(math.erf, 1, 1)


def _ncdf(z):
    return 0.5 * (1.0 + _erf(np.asarray(z, float) / math.sqrt(2.0)).astype(float))


def _bs(F, v):
    """E[(F e^{sqrt(v) Z - v/2} - K)^+], elementwise, v >= 0."""
    v = np.asarray(v, float)
    out = np.maximum(F - K_STRIKE, 0.0) * np.ones_like(v)
    ok = v > 0.0
    if np.any(ok):
        sd = np.sqrt(v[ok])
        d1 = (math.log(F / K_STRIKE) + 0.5 * v[ok]) / sd
        out[ok] = F * _ncdf(d1) - K_STRIKE * _ncdf(d1 - sd)
    return out


def _theta(u):
    """Kumaraswamy(A_K, B_K) quantile -- elementary, no special function needed."""
    return (1.0 - (1.0 - u) ** (1.0 / B_K)) ** (1.0 / A_K)


def _pack(x, v, hinge):
    tp = np.column_stack([x, v])
    return {"terminal_paths": tp,
            "empirical_mean": tp.mean(axis=0),
            "empirical_variance": tp.var(axis=0),
            "functionals": {"hinge": float(hinge)}}

from fractions import Fraction

CV_DEGREE = 6


def _theta_moment(m):
    return Fraction(3840, (m + 2) * (m + 4) * (m + 6) * (m + 8) * (m + 10))


def _half_moments(dseg, P):
    lo, d, h = Fraction(S_LO), Fraction(S_HI) - Fraction(S_LO), Fraction(dseg)
    xm = []
    for p in range(P + 1):
        tot = Fraction(0)
        for j in range(2 * p + 1):
            tm = Fraction(1) if j == 0 else _theta_moment(j)
            tot += Fraction(math.comb(2 * p, j)) * lo ** (2 * p - j) * d ** j * tm
        xm.append(h ** p * tot)
    return [sum(Fraction(math.comb(p, k)) * xm[k] * xm[p - k] for k in range(p + 1))
            for p in range(P + 1)]


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    s2 = dseg * sig ** 2
    a, b = s2[:, :2].sum(1), s2[:, 2:].sum(1)
    F = X0 * math.exp(MU * T)
    y = np.exp(-a / A0) * _bs(F, a + b)
    hm = _half_moments(dseg, CV_DEGREE)
    cols, means = [], []
    for i in range(CV_DEGREE + 1):
        for j in range(CV_DEGREE + 1 - i):
            if i or j:
                cols.append((a ** i) * (b ** j))
                means.append(float(hm[i] * hm[j]))   # A independent of B
    Mx = np.column_stack(cols) - np.array(means)
    beta, *_ = np.linalg.lstsq(Mx, y - y.mean(), rcond=None)
    hinge = float(np.mean(y - Mx @ beta))
    v = s2.sum(1)
    z = rng.standard_normal(num_paths)
    x = F * np.exp(np.sqrt(v) * z - 0.5 * v)
    return _pack(x, v, hinge)
