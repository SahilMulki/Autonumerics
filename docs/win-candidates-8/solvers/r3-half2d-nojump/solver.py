"""R1 + R3 WITHOUT R2: the second half's two latents integrated out by
Gauss-Legendre while the jumps are still sampled.

This rung is the entry's measurement. It is M1's winning lever, applied in the one
place where it cannot help: 0.55x over r1 on 6 of 16 seeds, p = 0.455 -- a coin flip.
The jump sum's variance dominates, and splitting the volatility latents cannot touch
it. The same lever applied after R2 (see `r4-full-depth3`) earns 9.65x on 16 of 16."""
import math

import numpy as np

MU, X0, S_LO, S_HI, A_K, B_K, NSEG = 0.03, 1.0, 0.10, 0.60, 2.0, 5.0, 4
K_STRIKE, A0 = 2.1, 0.05
LAM, J_LO, J_SC, J_A, J_B = 0.80, 0.15, 0.65, 2.0, 5.0

_P = (3.52624965998911e-02, 0.700383064443688, 6.37396220353165,
      33.912866078383, 112.079291497871, 221.213596169931, 220.206867912376)
_Q = (8.83883476483184e-02, 1.75566716318264, 16.064177579207,
      86.7807322029461, 296.564248779674, 637.333633378831,
      793.826512519948, 440.413735824752)


def _ncdf(z):
    """Standard normal CDF, vectorised (Hart). scipy is unavailable in the sandbox."""
    z = np.asarray(z, dtype=float)
    x = np.abs(z)
    e = np.exp(-0.5 * np.minimum(x, 40.0) ** 2)
    num = np.full_like(x, _P[0])
    for c in _P[1:]:
        num = num * x + c
    den = np.full_like(x, _Q[0])
    for c in _Q[1:]:
        den = den * x + c
    tail = np.where(x < 37.0, e * num / den, 0.0)
    return np.where(z >= 0.0, 1.0 - tail, tail)


def _bs(F, v):
    """E[(F e^{sqrt(v) Z - v/2} - K)^+], broadcast over F and v, v >= 0."""
    F, v = np.broadcast_arrays(np.asarray(F, float), np.asarray(v, float))
    out = np.maximum(F - K_STRIKE, 0.0).astype(float)
    ok = v > 0.0
    if np.any(ok):
        sd = np.sqrt(v[ok])
        d1 = (np.log(F[ok] / K_STRIKE) + 0.5 * v[ok]) / sd
        out[ok] = F[ok] * _ncdf(d1) - K_STRIKE * _ncdf(d1 - sd)
    return out


def _theta(u):
    """Kumaraswamy(A_K, B_K) quantile -- elementary, no special function needed."""
    return (1.0 - (1.0 - u) ** (1.0 / B_K)) ** (1.0 / A_K)


def _draw_jump_sum(rng, n):
    """S_N = sum of N shifted-Beta log-jumps, N ~ Poisson(LAM T=1)."""
    N = rng.poisson(LAM, n)
    tot = int(N.sum())
    S = np.zeros(n)
    if tot:
        J = J_LO + J_SC * rng.beta(J_A, J_B, tot)
        np.add.at(S, np.repeat(np.arange(n), N), J)
    return N, S


def _pack(x, v, hinge):
    tp = np.column_stack([x, v])
    return {"terminal_paths": tp,
            "empirical_mean": tp.mean(axis=0),
            "empirical_variance": tp.var(axis=0),
            "functionals": {"hinge": float(hinge)}}


def _sim_terminal(rng, num_paths, T):
    """A plain exact-in-law sample, used ONLY for the reported moments."""
    dseg = T / NSEG
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    v = (dseg * sig ** 2).sum(1)
    _, S = _draw_jump_sum(rng, num_paths)
    z = rng.standard_normal(num_paths)
    x = X0 * math.exp(MU * T) * np.exp(np.sqrt(v) * z - 0.5 * v + S)
    return x, v


def _b_atoms(dseg, nqb=8):
    """Gauss-Legendre atoms of the SECOND half-variance, carrying the latent density
    as weight. Eight nodes already reproduce 24 to the last digit here, because the
    integrand is analytic in the latents."""
    x, w = np.polynomial.legendre.leggauss(nqb)
    th = 0.5 * (x + 1.0)
    dn = A_K * B_K * th ** (A_K - 1.0) * (1.0 - th ** A_K) ** (B_K - 1.0)
    w = 0.5 * w * dn
    s2 = dseg * (S_LO + (S_HI - S_LO) * th) ** 2
    at = (s2[:, None] + s2[None, :]).ravel()
    wt = (w[:, None] * w[None, :]).ravel()
    return at, wt


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    at, wt = _b_atoms(dseg)
    a = (dseg * (S_LO + (S_HI - S_LO)
                 * _theta(rng.random((num_paths, 2)))) ** 2).sum(1)
    _, S = _draw_jump_sum(rng, num_paths)
    F = X0 * math.exp(MU * T) * np.exp(S)
    tot = 0.0
    for i in range(0, num_paths, 20000):
        aa, ff = a[i:i + 20000], F[i:i + 20000]
        bs = _bs(ff[:, None], aa[:, None] + at[None, :])
        tot += float(np.sum(np.exp(-aa / A0) * (bs @ wt)))
    hinge = tot / num_paths
    x, v = _sim_terminal(rng, num_paths, T)
    return _pack(x, v, hinge)
