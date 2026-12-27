"""Prototype truth engine for the depth-3 entry: variance-damped call on a
piecewise-constant-volatility GBM WITH a shifted-Beta compound-Poisson jump.

  X(T) = X0 exp(mu T - V/2 + sqrt(V) Z + S_N),   V = A + B
  A = dseg (s(th_1)^2 + s(th_2)^2),  B = dseg (s(th_3)^2 + s(th_4)^2)
  S_N = sum_{i<=N} J_i,  N ~ Poisson(lam T),  J = lo + scale * Beta(aj, bj)

  hinge = E[ exp(-A/a0) (X(T) - K)^+ ]
        = sum_{i,j} w_i w_j e^{-A_i/a0} G(A_i + A_j)
  G(v)  = sum_n p_n int f_n(S) BS(F e^S, K, sqrt(v)) dS      (F = X0 e^{mu T})

Three reductions, each independently necessary:
  R1  condition on Z           -> BS closed form              (the reflex)
  R2  enumerate N, convolve J  -> no closed form, NOT quadrature-shaped
  R3  split A from B           -> the damping does not collapse into V
"""
import os
import sys
import time
import numpy as np
sys.path.insert(0, '/Users/sahilmulki/Autonumerics/benchmark')
from wincand import _volmix_nodes, _volmix_bs_call, _volmix_atoms, _jump_sum_densities
from scipy.special import hyp1f1

P = dict(T=1.0, n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0, mu=0.03, X0=1.0,
         lam=0.80, lo=0.15, scale=0.65, aj=2.0, bj=5.0, a0=0.05)


def jump_mgf(t, lo, scale, aj, bj):
    """E[e^{t J}] for J = lo + scale*Beta(aj,bj)."""
    return float(np.exp(t * lo) * hyp1f1(aj, aj + bj, t * scale))


def half_atoms(nq, p=P):
    dseg = p['T'] / p['n_seg']
    th, w = _volmix_nodes(p['a'], p['b'], nq)
    s2 = (p['s_lo'] + (p['s_hi'] - p['s_lo']) * th) ** 2
    at, wt = _volmix_atoms(s2, w, p['n_seg'] // 2)
    return dseg * at, wt


def G_direct(v, h=2e-4, nmax=20, p=P):
    """G at a vector of total variances, by Poisson series + direct Beta convolution."""
    import math
    v = np.asarray(v, float)
    F = p['X0'] * np.exp(p['mu'] * p['T'])
    L = p['lam'] * p['T']
    dens, grids = _jump_sum_densities(h, nmax, p['lo'], p['scale'], p['aj'], p['bj'])
    out = math.exp(-L) * _volmix_bs_call(F, p['K'], np.sqrt(v))
    for n in range(1, nmax + 1):
        wn = math.exp(-L) * L ** n / math.factorial(n)
        if wn < 1e-20:
            break
        Fs = F * np.exp(grids[n])                      # (gn,)
        # BS over outer product (gn, len(v))
        bs = _volmix_bs_call(Fs[:, None], p['K'], np.sqrt(v)[None, :])
        out = out + wn * (dens[n] @ bs) * h
    return out


def G_cheb_nodes(n_ch, vlo, vhi, **kw):
    k = np.arange(n_ch)
    x = np.cos(np.pi * k / (n_ch - 1))                 # Chebyshev-Lobatto
    v = 0.5 * (vlo + vhi) + 0.5 * (vhi - vlo) * x
    return v, G_direct(v, **kw)


def bary(xn, fn, x):
    """Barycentric interpolation on Chebyshev-Lobatto nodes xn (descending)."""
    n = len(xn)
    wgt = np.ones(n)
    wgt[1::2] = -1.0
    wgt[0] *= 0.5
    wgt[-1] *= 0.5
    x = np.asarray(x, float)
    num = np.zeros_like(x)
    den = np.zeros_like(x)
    exact = np.full(x.shape, -1, int)
    for j in range(n):
        d = x - xn[j]
        hit = d == 0.0
        if np.any(hit):
            exact[hit] = j
            d = np.where(hit, 1.0, d)
        t = wgt[j] / d
        num += t * fn[j]
        den += t
    out = num / den
    bad = exact >= 0
    if np.any(bad):
        out[bad] = fn[exact[bad]]
    return out


def hinge(K, nq=40, n_ch=200, h=2e-4, nmax=20, p=P):
    q = dict(p)
    q['K'] = K
    at, wt = half_atoms(nq, q)
    vlo, vhi = 2.0 * at.min() * 0.999, 2.0 * at.max() * 1.001
    xn, fn = G_cheb_nodes(n_ch, vlo, vhi, h=h, nmax=nmax, p=q)
    damp = np.exp(-at / q['a0'])
    tot = 0.0
    for i in range(len(at)):
        tot += float(wt[i] * damp[i] * np.sum(wt * bary(xn, fn, at[i] + at)))
    return tot


if __name__ == '__main__':
    K = float(sys.argv[1]) if len(sys.argv) > 1 else 1.6
    t0 = time.time()
    for nq in (20, 30, 40):
        for n_ch in (120, 200):
            v = hinge(K, nq=nq, n_ch=n_ch)
            print(f"K={K}  nq={nq:3d}  n_ch={n_ch:3d}  hinge={v:.14e}  "
                  f"[{time.time()-t0:.1f}s]")


def hinge_rich(K, nq=40, n_ch=160, h=2e-4, nmax=20, p=P):
    """Richardson from 2h to h: the convolution rule is clean second order."""
    fine = hinge(K, nq=nq, n_ch=n_ch, h=h, nmax=nmax, p=p)
    coarse = hinge(K, nq=nq, n_ch=n_ch, h=2.0 * h, nmax=nmax, p=p)
    return fine + (fine - coarse) / 3.0, fine, coarse
