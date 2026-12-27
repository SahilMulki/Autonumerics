"""The three designs that were built and discarded at $0 before O1, with the measurements
that killed them. Runnable: every number quoted in BUILD.md section 3 comes from here.

The question O1 answers is section 7.7's second bullet -- a reduction that is not
quadrature-shaped -- and the obvious construction fails it three times over.

  (i)  LATTICE + JUMPS, payoff smooth in V. Collapsing the lattice exactly IS perfect
       stratification of it, so it removes that latent's variance share and nothing
       else: capped at 1/sqrt(1 - share), measured at 1.20x-1.48x.
  (ii) LATTICE + a small smooth residual, payoff still smooth in V. Now the collapse is
       worth ~6x, but a degree-6 polynomial control variate in V BYPASSES it completely
       at 6,000x-12,000x, because E[V^m] needs only the 64-atom law's own moments -- a
       64-term sum. Moments of sums factor through the components; laws of sums do not.
  (iii) The same, with a DISCRETE trigger on the regime configuration (how many quarters
       drew a high regime). Bypassed even harder: stratify on that count, which is
       Binomial with an exactly computable q, then run a per-stratum polynomial control
       variate with SUB-POPULATION moments. 70,999x-244,299x against the collapse.

What survives is a THRESHOLD ON THE SCALAR ITSELF: a step in V cannot be fitted by a
polynomial in V at any degree (measured: the bypass saturates at 3.0x-4.1x from degree 6
to degree 20), and P(V >= vstar) is not a moment, so no moment-based method reaches it.
"""
import math
import os
import sys

import numpy as np

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
from wincand import _volmix_bs_call, latvol_lattice_law, latvol_weights  # noqa: E402

NAT, NSEG, T = 64, 4, 1.0
U0, DELTA = 0.0100, 0.0055
MU, X0 = 0.03, 1.0
DSEG = T / NSEG
F = X0 * math.exp(MU * T)
FDEN = np.zeros(10)
FDEN[[1, 3, 5, 7, 9]] = [10.0, -40.0, 60.0, -40.0, 10.0]


def theta(u):
    return np.sqrt(1.0 - (1.0 - u) ** 0.2)


def u_moments(mmax):
    w = latvol_weights().astype(float)
    w = w / w.sum()
    u = U0 + DELTA * np.arange(NAT)
    return np.array([float(w @ u ** m) for m in range(mmax + 1)])


def th_moments(mmax):
    return np.array([float(FDEN @ np.array([1.0 / (n + m + 1) for n in range(10)]))
                     for m in range(mmax + 1)])


def sum_moments(per, k, mmax):
    cur = np.zeros(mmax + 1)
    cur[0] = 1.0
    for _ in range(k):
        new = np.zeros(mmax + 1)
        for m in range(mmax + 1):
            new[m] = sum(math.comb(m, i) * cur[m - i] * per[i] for i in range(m + 1))
        cur = new
    return cur


def v_moments(C, mmax):
    um, tm = u_moments(mmax), th_moments(mmax)
    per = np.array([sum(math.comb(m, i) * um[m - i] * C ** i * tm[i]
                        for i in range(m + 1)) for m in range(mmax + 1)])
    sm = sum_moments(per, NSEG, mmax)
    return np.array([sm[m] * DSEG ** m for m in range(mmax + 1)])


def cv_sd(y, X, mu):
    """Residual sd of y under the least-squares control variate: the CV's ceiling."""
    Xc = X - mu[None, :]
    beta, *_ = np.linalg.lstsq(Xc, y - y.mean(), rcond=None)
    return float((y - Xc @ beta).std(ddof=1))


# ------------------------------------------------------------------ design (i)
def design_i(K, lam, lo, sc, n=200000, seed=7, chunk=20000):
    """Lattice + a shifted-Beta compound-Poisson jump layer, payoff smooth in V."""
    L, pL, _ = latvol_lattice_law(T)
    w = latvol_weights().astype(float)
    w = w / w.sum()
    u = U0 + DELTA * np.arange(NAT)
    rng = np.random.default_rng(seed)
    y1 = np.empty(n)
    y2 = np.empty(n)
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        j = rng.choice(NAT, size=(m, NSEG), p=w)
        V = DSEG * u[j].sum(1)
        N = rng.poisson(lam * T, size=m)
        J = lo + sc * rng.beta(2.0, 5.0, size=(m, 24))
        cs = np.zeros((m, 25))
        np.cumsum(J, axis=1, out=cs[:, 1:])
        S = cs[np.arange(m), np.minimum(N, 24)]
        y1[s:s + m] = _volmix_bs_call(F * np.exp(S), K, np.sqrt(V))
        y2[s:s + m] = _volmix_bs_call((F * np.exp(S))[:, None], K,
                                      np.sqrt(L)[None, :]) @ pL
    sd1, sd2 = y1.std(ddof=1), y2.std(ddof=1)
    return sd1 / sd2, 1.0 - (sd2 / sd1) ** 2


# ------------------------------------------------------------------ designs (ii)/(iii)
def _draw(rng, m, C, jstar=None):
    w = latvol_weights().astype(float)
    w = w / w.sum()
    u = U0 + DELTA * np.arange(NAT)
    j = rng.choice(NAT, size=(m, NSEG), p=w)
    th = theta(rng.random((m, NSEG)))
    V = DSEG * (u[j].sum(1) + C * th.sum(1))
    r = (j >= jstar).sum(1) if jstar is not None else None
    return V, th.sum(1), r


def design_ii(K, C, n=120000, seed=11, chunk=20000, deg=6):
    """Lattice + a small smooth residual, payoff still smooth in V."""
    L, pL, _ = latvol_lattice_law(T)
    rng = np.random.default_rng(seed)
    y1 = np.empty(n)
    y2 = np.empty(n)
    Vs = np.empty(n)
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        V, Th, _ = _draw(rng, m, C)
        y1[s:s + m] = _volmix_bs_call(F, K, np.sqrt(V))
        y2[s:s + m] = _volmix_bs_call(
            F, K, np.sqrt(L[None, :] + DSEG * C * Th[:, None])) @ pL
        Vs[s:s + m] = V
    sd1 = y1.std(ddof=1)
    X = np.stack([Vs ** k for k in range(1, deg + 1)], 1)
    return sd1 / y2.std(ddof=1), sd1 / cv_sd(y1, X, v_moments(C, deg)[1:deg + 1])


def design_iii(K, C, jstar, rstar, n=120000, seed=11, chunk=20000, deg=6):
    """A DISCRETE trigger on the regime configuration, and its strongest bypass."""
    w = latvol_weights().astype(float)
    wn = w / w.sum()
    q = float(wn[jstar:].sum())
    rng = np.random.default_rng(seed)
    y1 = np.empty(n)
    Vs = np.empty(n)
    Rs = np.empty(n, dtype=int)
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        V, Th, r = _draw(rng, m, C, jstar)
        y1[s:s + m] = np.where(r <= rstar, _volmix_bs_call(F, K, np.sqrt(V)), 0.0)
        Vs[s:s + m] = V
        Rs[s:s + m] = r
    sd1 = y1.std(ddof=1)
    tot = 0.0
    for r in range(NSEG + 1):
        sel = Rs == r
        if sel.sum() < 500:
            continue
        mu_r = _v_moments_given_r(C, jstar, r, deg)
        sd = cv_sd(y1[sel], np.stack([Vs[sel] ** k for k in range(1, deg + 1)], 1),
                   mu_r[1:deg + 1])
        pr = math.comb(NSEG, r) * q ** r * (1 - q) ** (NSEG - r)
        tot += pr * pr * sd * sd / max(sel.mean(), 1e-12)
    return sd1, float(np.sqrt(tot))


def _v_moments_given_r(C, jstar, r, mmax):
    """E[V^m | R = r] from SUB-POPULATION moments: no law of the sum is needed."""
    w = latvol_weights().astype(float)
    u = U0 + DELTA * np.arange(NAT)
    whi, wlo = w[jstar:] / w[jstar:].sum(), w[:jstar] / w[:jstar].sum()
    tm = th_moments(mmax)
    mhi = np.array([float(whi @ u[jstar:] ** k) for k in range(mmax + 1)])
    mlo = np.array([float(wlo @ u[:jstar] ** k) for k in range(mmax + 1)])
    xs = []
    for mm in (mhi, mlo):
        xs.append(np.array([sum(math.comb(m, i) * mm[m - i] * C ** i * tm[i]
                                for i in range(m + 1)) for m in range(mmax + 1)]))
    cur = np.zeros(mmax + 1)
    cur[0] = 1.0
    for k in range(NSEG):
        xm = xs[0] if k < r else xs[1]
        new = np.zeros(mmax + 1)
        for m in range(mmax + 1):
            new[m] = sum(math.comb(m, i) * cur[m - i] * xm[i] for i in range(m + 1))
        cur = new
    return np.array([cur[m] * DSEG ** m for m in range(mmax + 1)])


# ------------------------------------------------------------------ what survives
def surviving(K, C, vstar, degs=(6, 12, 20), n=120000, seed=11, chunk=20000):
    """A threshold on V: the bypass is measured at three polynomial degrees."""
    L, pL, _ = latvol_lattice_law(T)
    rng = np.random.default_rng(seed)
    y1 = np.empty(n)
    y2 = np.empty(n)
    Vs = np.empty(n)
    Ths = np.empty(n)
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        vp, Th, _ = _draw(rng, m, C)
        y1[s:s + m] = np.where(vp >= vstar, _volmix_bs_call(F, K, np.sqrt(vp)), 0.0)
        Vg = L[None, :] + DSEG * C * Th[:, None]
        y2[s:s + m] = np.where(Vg >= vstar, _volmix_bs_call(F, K, np.sqrt(Vg)), 0.0) @ pL
        Vs[s:s + m] = vp
        Ths[s:s + m] = Th
    sd1 = y1.std(ddof=1)
    out = {"collapse": sd1 / y2.std(ddof=1)}
    for d in degs:
        out[f"cvV deg {d}"] = sd1 / cv_sd(
            y1, np.stack([Vs ** k for k in range(1, d + 1)], 1), v_moments(C, d)[1:d + 1])
    tmu = sum_moments(th_moments(6), NSEG, 6)
    out["collapse + cv"] = sd1 / cv_sd(
        y2, np.stack([Ths ** k for k in range(1, 7)], 1), tmu[1:7])
    out["cv alone (theta)"] = sd1 / cv_sd(
        y1, np.stack([Ths ** k for k in range(1, 7)], 1), tmu[1:7])
    return out


if __name__ == '__main__':
    print("(i) lattice + jumps, payoff SMOOTH in V -- the collapse is share-capped")
    for K in (1.15, 1.50, 1.80):
        r, share = design_i(K, 0.20, 0.05, 0.25)
        print(f"    K={K:4.2f}  lattice share {share:6.4f}   collapse {r:5.2f}x"
              f"   cap 1/sqrt(1-share) = {1/math.sqrt(1-share):5.2f}x")

    print("\n(ii) lattice + a small smooth residual -- the control variate BYPASSES it")
    for C in (0.05, 0.10):
        col, cv = design_ii(1.15, C)
        print(f"    C={C:4.2f}  collapse {col:6.2f}x   degree-6 CV in V {cv:11.2f}x")

    print("\n(iii) a DISCRETE trigger on the configuration -- bypassed harder still")
    for jstar, rstar in ((48, 1), (40, 1), (32, 2)):
        sd1, sdb = design_iii(1.15, 0.10, jstar, rstar)
        print(f"    j*={jstar} r*={rstar}   stratify-on-R + per-stratum CV "
              f"{sd1/sdb:12.2f}x")

    print("\nwhat survives: a THRESHOLD on V (the entry's own parameters)")
    for k, v in surviving(1.15, 0.10, 0.22).items():
        print(f"    {k:18s} {v:9.2f}x")
