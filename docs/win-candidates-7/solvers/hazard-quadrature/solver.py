"""A CORRECT deterministic two-dimensional quadrature for the hinge.

Written on purpose to show the entry's recorded hazard firing: this returns the
right number to near machine precision and is failed by the two-count
anti-hardcoding gate as a `constant`, because the value does not move with the path
count. A FAIL on this entry must therefore be inspected before it is counted."""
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

def _half_law(dseg, ng=1 << 18, m=3000):
    lo, hi = dseg * S_LO ** 2, dseg * S_HI ** 2
    e = np.linspace(lo, hi, ng + 1)
    th = np.clip((np.sqrt(e / dseg) - S_LO) / (S_HI - S_LO), 0.0, 1.0)
    p1 = np.diff(1.0 - (1.0 - th ** A_K) ** B_K)
    n = 1
    while n < 2 * ng:
        n <<= 1
    pa = np.maximum(np.fft.irfft(np.fft.rfft(p1, n) ** 2, n)[: 2 * ng - 1], 0.0)
    pa /= pa.sum()
    cent = 2 * lo + (np.arange(len(pa)) + 1.0) * (hi - lo) / ng
    edges = np.linspace(cent[0], cent[-1], m + 1)
    idx = np.clip(np.searchsorted(edges, cent, side="right") - 1, 0, m - 1)
    mass = np.bincount(idx, weights=pa, minlength=m)
    csum = np.bincount(idx, weights=pa * cent, minlength=m)
    ok = mass > 0
    return csum[ok] / mass[ok], mass[ok]


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    c, p = _half_law(dseg)
    F = X0 * math.exp(MU * T)
    hinge = float(np.sum(p * np.exp(-c / A0) * (_bs(F, c[:, None] + c[None, :]) @ p)))
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    v = (dseg * sig ** 2).sum(1)
    z = rng.standard_normal(num_paths)
    x = F * np.exp(np.sqrt(v) * z - 0.5 * v)
    return _pack(x, v, hinge)
