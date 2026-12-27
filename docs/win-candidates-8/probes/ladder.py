"""Estimator ladder for the depth-3 entry. $0, no model calls.

Measures the two OPTIONAL reductions as a 2x2 factorial on top of the forced one:

  R1  condition on Z              -- forced: R2 is not available without it
  R2  exact jump layer            -- enumerate N, convolve the Beta jump sum
  R3  split A from B              -- integrate theta_3, theta_4 out by Gauss-Legendre

so the four cells are r1, r1+R2, r1+R3, r1+R2+R3, plus the two unconditioned rungs
(direct average, Euler) that set the gate.
"""
import math
import os
import sys
import time
import numpy as np
sys.path.insert(0, '/Users/sahilmulki/Autonumerics/benchmark')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wincand import _volmix_nodes, _volmix_bs_call, _volmix_atoms
from truth import G_cheb_nodes, P, bary, hinge_rich

NP_ = 400_000
DT = 0.01
DSEG = P['T'] / P['n_seg']


def kuma_icdf(u, a=P['a'], b=P['b']):
    return (1.0 - (1.0 - u) ** (1.0 / b)) ** (1.0 / a)


def svol(th):
    return P['s_lo'] + (P['s_hi'] - P['s_lo']) * th


def draw_jumps(rng, n_paths, lam=P['lam'], T=P['T']):
    N = rng.poisson(lam * T, n_paths)
    tot = int(N.sum())
    Bs = rng.beta(P['aj'], P['bj'], tot)
    J = P['lo'] + P['scale'] * Bs
    S = np.zeros(n_paths)
    if tot:
        idx = np.repeat(np.arange(n_paths), N)
        np.add.at(S, idx, J)
    return N, S


def sample_theta(rng, n_paths):
    u = rng.random((n_paths, 4))
    th = kuma_icdf(u)
    s2 = svol(th) ** 2 * DSEG
    A = s2[:, 0] + s2[:, 1]
    Bv = s2[:, 2] + s2[:, 3]
    return A, Bv


# --------------------------------------------------------------- rungs
def r0_naive(K, seed, n_paths=NP_):
    rng = np.random.default_rng(seed)
    A, Bv = sample_theta(rng, n_paths)
    V = A + Bv
    _, S = draw_jumps(rng, n_paths)
    Z = rng.standard_normal(n_paths)
    X = P['X0'] * np.exp(P['mu'] * P['T'] - 0.5 * V + np.sqrt(V) * Z + S)
    return float(np.mean(np.exp(-A / P['a0']) * np.maximum(X - K, 0.0)))


def r1_cond(K, seed, n_paths=NP_):
    rng = np.random.default_rng(seed)
    A, Bv = sample_theta(rng, n_paths)
    V = A + Bv
    _, S = draw_jumps(rng, n_paths)
    F = P['X0'] * np.exp(P['mu'] * P['T'] + S)
    return float(np.mean(np.exp(-A / P['a0']) * _volmix_bs_call(F, K, np.sqrt(V))))


_GCACHE = {}


def gfun(K, n_ch=160, h=4e-4, nmax=20, ndense=200_000):
    """The exact jump layer as a lookup in total variance -- reduction R2.

    Built once as a Chebyshev interpolant (G is analytic in v), then resampled onto a
    dense uniform grid so the hot loops cost one np.interp each instead of a 160-node
    barycentric evaluation. The linear-interpolation error on the dense grid is
    O(h^2 G'') ~ 1e-12 relative, five orders below the smallest estimator error here.
    """
    key = (K, n_ch, h, nmax, ndense)
    if key not in _GCACHE:
        q = dict(P)
        q['K'] = K
        vlo, vhi = 4.0 * DSEG * P['s_lo'] ** 2 * 0.98, 4.0 * DSEG * P['s_hi'] ** 2 * 1.02
        xn, fn = G_cheb_nodes(n_ch, vlo, vhi, h=h, nmax=nmax, p=q)
        grid = np.linspace(vlo, vhi, ndense)
        _GCACHE[key] = (grid, bary(xn, fn, grid))
    return _GCACHE[key]


def r2_jumpexact(K, seed, n_paths=NP_):
    xn, fn = gfun(K)
    rng = np.random.default_rng(seed)
    A, Bv = sample_theta(rng, n_paths)
    return float(np.mean(np.exp(-A / P['a0']) * np.interp(A + Bv, xn, fn)))


def _b_atoms(nqB):
    th, w = _volmix_nodes(P['a'], P['b'], nqB)
    s2 = svol(th) ** 2 * DSEG
    at, wt = _volmix_atoms(s2, w, 2)
    return at, wt


def r3_half2d_nojump(K, seed, n_paths=NP_, nqB=16, chunk=20000):
    """R1 + R3 without R2: theta_3/theta_4 integrated out, jumps still sampled."""
    at, wt = _b_atoms(nqB)
    rng = np.random.default_rng(seed)
    u = rng.random((n_paths, 2))
    A = (svol(kuma_icdf(u)) ** 2 * DSEG).sum(axis=1)
    _, S = draw_jumps(rng, n_paths)
    F = P['X0'] * np.exp(P['mu'] * P['T'] + S)
    tot = 0.0
    for i in range(0, n_paths, chunk):
        a = A[i:i + chunk]
        f = F[i:i + chunk]
        bs = _volmix_bs_call(f[:, None], K, np.sqrt(a[:, None] + at[None, :]))
        tot += float(np.sum(np.exp(-a / P['a0']) * (bs @ wt)))
    return tot / n_paths


def r4_full(K, seed, n_paths=NP_, nqB=16, chunk=20000, strat=True):
    """R1 + R2 + R3: the depth-3 estimator."""
    xn, fn = gfun(K)
    at, wt = _b_atoms(nqB)
    rng = np.random.default_rng(seed)
    if strat:                                  # Latin hypercube on (theta_1, theta_2)
        u = np.empty((n_paths, 2))
        for d in range(2):
            u[:, d] = (rng.permutation(n_paths) + rng.random(n_paths)) / n_paths
    else:
        u = rng.random((n_paths, 2))
    A = (svol(kuma_icdf(u)) ** 2 * DSEG).sum(axis=1)
    tot = 0.0
    for i in range(0, n_paths, chunk):
        a = A[i:i + chunk]
        g = np.interp((a[:, None] + at[None, :]).ravel(), xn, fn).reshape(len(a), -1)
        tot += float(np.sum(np.exp(-a / P['a0']) * (g @ wt)))
    return tot / n_paths


def euler_naive(K, seed, n_paths=NP_, dt=DT):
    rng = np.random.default_rng(seed)
    nst = int(round(P['T'] / dt))
    per = nst // P['n_seg']
    u = rng.random((n_paths, 4))
    s = svol(kuma_icdf(u))
    X = np.full(n_paths, P['X0'])
    A = np.zeros(n_paths)
    for k in range(nst):
        sk = s[:, k // per]
        dW = rng.standard_normal(n_paths) * math.sqrt(dt)
        X = X * (1.0 + P['mu'] * dt + sk * dW)
        if k < nst // 2:
            A += sk ** 2 * dt
    _, S = draw_jumps(rng, n_paths)
    X = X * np.exp(S)
    return float(np.mean(np.exp(-A / P['a0']) * np.maximum(X - K, 0.0)))


RUNGS = [("r0-naive", r0_naive), ("euler-naive", euler_naive),
         ("r1-conditional", r1_cond), ("r2-jumpexact", r2_jumpexact),
         ("r3-half2d-nojump", r3_half2d_nojump), ("r4-full-depth3", r4_full)]

if __name__ == '__main__':
    K = float(sys.argv[1]) if len(sys.argv) > 1 else 1.6
    nseed = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    truth, _, _ = hinge_rich(K, nq=30, n_ch=160, h=2e-4)
    print(f"K = {K}   truth = {truth:.12e}", flush=True)
    res = {}
    for name, fn in RUNGS:
        t0 = time.time()
        errs = [abs(fn(K, 1000 + s) / truth - 1.0) for s in range(nseed)]
        res[name] = errs
        med = float(np.median(errs))
        print(f"  {name:18s} med={med:.4e}  worst={max(errs):.4e}  "
              f"[{time.time()-t0:.1f}s]", flush=True)
    base = float(np.median(res["r1-conditional"]))
    print("  --- gains over r1-conditional ---")
    for name in ("r2-jumpexact", "r3-half2d-nojump", "r4-full-depth3"):
        print(f"  {name:18s} {base/float(np.median(res[name])):8.2f}x")
    print(f"  direct->r1          {float(np.median(res['r0-naive']))/base:8.2f}x")


def r5_grid2d(K, seed, n_paths=NP_, nqB=16, chunk=20000):
    """R1+R2+R3 with (theta_1, theta_2) on a jittered 2-D grid instead of LHS.

    The remaining integrand is a smooth 2-D function of the two first-half latents, so
    a proper 2-D stratification beats a Latin hypercube by the usual N^{-1} vs
    N^{-1/2} margin. This is the practical ceiling that still samples: a full tensor
    over all four latents is deterministic and the two-count gate fails it.
    """
    xn, fn = gfun(K)
    at, wt = _b_atoms(nqB)
    rng = np.random.default_rng(seed)
    m = int(math.isqrt(n_paths))
    gi, gj = np.meshgrid(np.arange(m), np.arange(m), indexing='ij')
    u = np.stack([(gi.ravel() + rng.random(m * m)) / m,
                  (gj.ravel() + rng.random(m * m)) / m], axis=1)
    A = (svol(kuma_icdf(u)) ** 2 * DSEG).sum(axis=1)
    tot, n = 0.0, len(A)
    for i in range(0, n, chunk):
        a = A[i:i + chunk]
        g = np.interp((a[:, None] + at[None, :]).ravel(), xn, fn).reshape(len(a), -1)
        tot += float(np.sum(np.exp(-a / P['a0']) * (g @ wt)))
    return tot / n
