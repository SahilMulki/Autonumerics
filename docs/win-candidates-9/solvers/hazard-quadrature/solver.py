"""The recorded hazard, not a rung to beat: collapse the lattice
AND integrate the four idiosyncratic latents by Gauss-Legendre. The answer is then
deterministic in the path count, and the harness's two-count anti-hardcoding gate fails a
deterministic functional as a `constant` while it is correct. L1, M1 and N1 all carry this
hazard and it has never fired in eighteen one-shot draws or nine pipeline plans. Note that
the threshold makes the integrand KINKED in each latent, so this route is not even
accurate: that is the entry's own protection against it."""
import math

import numpy as np

NAT, NSEG, T0 = 64, 4, 1.0
U0, DELTA, CC = 0.0100, 0.0055, 0.10
MU, X0 = 0.03, 1.0
KSTRIKE, VSTAR = 1.15, 0.22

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
    out = np.maximum(F - KSTRIKE, 0.0).astype(float)
    ok = v > 0.0
    if np.any(ok):
        sd = np.sqrt(v[ok])
        d1 = (np.log(F[ok] / KSTRIKE) + 0.5 * v[ok]) / sd
        out[ok] = F[ok] * _ncdf(d1) - KSTRIKE * _ncdf(d1 - sd)
    return out


def _wts():
    """The regime weights, as the statement gives them: integers, exactly normalisable."""
    j = np.arange(NAT)
    return (2 + (j * j) % 23).astype(np.int64)


def _theta(u):
    """Inverse CDF of the idiosyncratic latent: F(x) = 1 - (1 - x^2)^5."""
    return np.sqrt(1.0 - (1.0 - u) ** 0.2)


def _pack(x, v, hinge):
    tp = np.column_stack([x, v])
    return {"terminal_paths": tp,
            "empirical_mean": tp.mean(axis=0),
            "empirical_variance": tp.var(axis=0),
            "functionals": {"hinge": float(hinge)}}


def _draw(rng, n, T):
    """One exact-in-law draw of (regime indices, idiosyncratic latents)."""
    w = _wts().astype(float)
    j = rng.choice(NAT, size=(n, NSEG), p=w / w.sum())
    th = _theta(rng.random((n, NSEG)))
    dseg = T / NSEG
    return j, th, dseg * ((U0 + DELTA * j) + CC * th).sum(1)


def _terminal(rng, n, T, V):
    z = rng.standard_normal(n)
    return X0 * math.exp(MU * T) * np.exp(np.sqrt(V) * z - 0.5 * V)


def _lattice(T):
    """EXACT atoms and probabilities of the regime part of V.

    V = dseg*(sum_k u_{j_k}) + dseg*CC*(sum_k th_k), and u_j = U0 + DELTA*j sits on an
    arithmetic lattice, so the four-quarter sum is determined by the INTEGER index sum
    M = sum_k j_k alone. Its law is the four-fold discrete convolution of the weight
    vector, which is exact in integer arithmetic: 253 atoms where the naive tensor over
    configurations has 64^4 = 16,777,216 and the measure is atomic, so no quadrature
    rule applies to it at all.
    """
    w = _wts()
    c = np.array([1], dtype=object)
    for _ in range(NSEG):
        c = np.convolve(c, w.astype(object))
    tot = int(c.sum())
    p = np.array([int(x) / tot for x in c], dtype=float)
    dseg = T / NSEG
    return dseg * (NSEG * U0 + DELTA * np.arange(len(c))), p

NQ = 24


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    L, pL = _lattice(T)
    x0, w0 = np.polynomial.legendre.leggauss(NQ)
    uu = 0.5 * (x0 + 1.0)
    tn, wn = _theta(uu), 0.5 * w0
    Tn, Wn = tn.copy(), wn.copy()
    for _ in range(NSEG - 1):
        Tn = (Tn[:, None] + tn[None, :]).ravel()
        Wn = (Wn[:, None] * wn[None, :]).ravel()
    dseg = T / NSEG
    acc = 0.0
    for s in range(0, len(Tn), 20000):
        tt, ww = Tn[s:s + 20000], Wn[s:s + 20000]
        Vg = L[None, :] + dseg * CC * tt[:, None]
        acc += float(ww @ (np.where(Vg >= VSTAR, _bs(X0 * math.exp(MU * T), Vg), 0.0)
                           @ pL))
    _, _, V = _draw(rng, num_paths, T)
    x = _terminal(rng, num_paths, T, V)
    return _pack(x, V, acc)
