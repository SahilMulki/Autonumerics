"""Conditional MC plus stratification of the FIRST-HALF variance alone.

Rung r3: L1's winning move done in ONE dimension. It stalls at 1.36x over r1,
because inside every A-stratum the Black-Scholes factor still varies with B."""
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

def _half_law(dseg, ng=1 << 18):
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
    return cent, np.cumsum(pa)


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    cent, cum = _half_law(dseg)
    ua = (np.arange(num_paths) + rng.random(num_paths)) / num_paths
    a = cent[np.searchsorted(cum, np.clip(ua, 0.0, 1.0 - 1e-15))]
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    s2 = dseg * sig ** 2
    b = s2[:, 2:].sum(1)
    F = X0 * math.exp(MU * T)
    hinge = np.mean(np.exp(-a / A0) * _bs(F, a + b))
    # moments from an unstratified pass, so the reported sample is the model's own
    v = s2.sum(1)
    z = rng.standard_normal(num_paths)
    x = F * np.exp(np.sqrt(v) * z - 0.5 * v)
    return _pack(x, v, hinge)
