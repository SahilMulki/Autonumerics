"""Conditional Monte Carlo: the terminal Gaussian integrated out in closed form.

Rung r1 -- manual rule 0b, the one variance lever references/sde_manual.md names.
The terminal paths are still simulated so the reported moments stay honest."""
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

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    s2 = dseg * sig ** 2
    a, v = s2[:, :2].sum(1), s2.sum(1)
    z = rng.standard_normal(num_paths)
    x = X0 * math.exp(MU * T) * np.exp(np.sqrt(v) * z - 0.5 * v)
    hinge = np.mean(np.exp(-a / A0) * _bs(X0 * math.exp(MU * T), v))
    return _pack(x, v, hinge)
