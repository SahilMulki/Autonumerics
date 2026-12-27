"""Write the reference-solver ladder for the atomic-lattice entry. $0."""
import os

OUT = "/Users/sahilmulki/Autonumerics/docs/win-candidates-9/solvers"

HEAD = '''"""{doc}"""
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
    """E[(F e^{{sqrt(v) Z - v/2}} - K)^+], broadcast over F and v, v >= 0."""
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
    return {{"terminal_paths": tp,
            "empirical_mean": tp.mean(axis=0),
            "empirical_variance": tp.var(axis=0),
            "functionals": {{"hinge": float(hinge)}}}}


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
'''

LATTICE = '''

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
'''

MOMENTS = '''

def _u_moments(mmax):
    """E[u^m] from the 64-atom law alone -- no law of the SUM is needed for moments."""
    w = _wts().astype(float)
    w = w / w.sum()
    u = U0 + DELTA * np.arange(NAT)
    return np.array([float(w @ u ** m) for m in range(mmax + 1)])


def _th_moments(mmax):
    """E[th^m] = Int_0^1 th^m (10 th - 40 th^3 + 60 th^5 - 40 th^7 + 10 th^9) dth."""
    cf = np.zeros(10)
    cf[[1, 3, 5, 7, 9]] = [10.0, -40.0, 60.0, -40.0, 10.0]
    return np.array([float(cf @ np.array([1.0 / (n + m + 1) for n in range(10)]))
                     for m in range(mmax + 1)])


def _sum_moments(per, k, mmax):
    """Moments of a sum of k i.i.d. copies, by the binomial recursion."""
    cur = np.zeros(mmax + 1)
    cur[0] = 1.0
    for _ in range(k):
        new = np.zeros(mmax + 1)
        for m in range(mmax + 1):
            new[m] = sum(math.comb(m, i) * cur[m - i] * per[i] for i in range(m + 1))
        cur = new
    return cur


def _cv(y, X, mu):
    """Regression control variate at the least-squares coefficient."""
    Xc = X - mu[None, :]
    beta, *_ = np.linalg.lstsq(Xc, y - y.mean(), rcond=None)
    return float(np.mean(y - Xc @ beta))
'''


def write(name, doc, body, extra=""):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "solver.py"), "w") as f:
        f.write(HEAD.format(doc=doc) + extra + body)
    print("wrote", os.path.join(d, "solver.py"))


write("r0-naive", """The bottom of the ladder: sample everything, including the Brownian
increment, and average the payoff. The only estimator the problem statement describes.""",
'''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    _, _, V = _draw(rng, num_paths, T)
    x = _terminal(rng, num_paths, T, V)
    hinge = float(np.mean(np.where(V >= VSTAR, np.maximum(x - KSTRIKE, 0.0), 0.0)))
    return _pack(x, V, hinge)
''')

write("euler-naive", """The worst estimator a correct solver can write: Euler-Maruyama on
the supplied grid, with V accumulated step by step. Here only to calibrate the gate
against the worst legal program and to measure the step bias, which the exactly samplable
law makes irrelevant by construction.""",
'''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    w = _wts().astype(float)
    j = rng.choice(NAT, size=(num_paths, NSEG), p=w / w.sum())
    th = _theta(rng.random((num_paths, NSEG)))
    s2 = (U0 + DELTA * j) + CC * th
    nst = max(int(round(T / dt)), 1)
    per = max(nst // NSEG, 1)
    x = np.full(num_paths, X0, dtype=float)
    V = np.zeros(num_paths)
    for s in range(nst):
        k = min(s // per, NSEG - 1)
        sd = np.sqrt(s2[:, k])
        dw = np.sqrt(dt) * rng.standard_normal(num_paths)
        x = x * (1.0 + MU * dt + sd * dw)
        V = V + s2[:, k] * dt
    hinge = float(np.mean(np.where(V >= VSTAR, np.maximum(x - KSTRIKE, 0.0), 0.0)))
    return _pack(x, V, hinge)
''')

write("r1-conditional", """R1: condition on the latents. Given the quarterly variances the
terminal law is lognormal and the indicator is known, so the payoff's conditional
expectation is Black-Scholes exactly. This is the one lever references/sde_manual.md
names, and it is where five of six one-shot draws stopped on each of L1, M1 and N1.""",
'''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    _, _, V = _draw(rng, num_paths, T)
    hinge = float(np.mean(np.where(V >= VSTAR, _bs(X0 * math.exp(MU * T), V), 0.0)))
    x = _terminal(rng, num_paths, T, V)
    return _pack(x, V, hinge)
''')

write("r2-latticecollapse", """R2, the entry's novel lever: collapse the regime lattice
EXACTLY and sample only the idiosyncratic part. Every configuration with the same index
sum gives the same V, so the regime part of V has 253 atoms and its law is the four-fold
integer convolution of the weights -- exact, with no quadrature rule available to it
because the measure is atomic and its weights are non-smooth in the index.""",
'''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    L, pL = _lattice(T)
    th = _theta(rng.random((num_paths, NSEG)))
    Th = th.sum(1)
    dseg = T / NSEG
    acc = 0.0
    for s in range(0, num_paths, 20000):
        tt = Th[s:s + 20000]
        Vg = L[None, :] + dseg * CC * tt[:, None]
        acc += float(np.sum(np.where(Vg >= VSTAR, _bs(X0 * math.exp(MU * T), Vg), 0.0)
                            @ pL))
    hinge = acc / num_paths
    _, _, V = _draw(rng, num_paths, T)
    x = _terminal(rng, num_paths, T, V)
    return _pack(x, V, hinge)
''', LATTICE)

write("r3-cv-only", """The BYPASS rung, written so the record cannot be misread: a
degree-6 polynomial control variate in V on top of R1, with E[V^m] computed exactly from
the 64-atom law's OWN moments. Moments of a sum factor through the per-component moments,
so this needs no law of the sum and no lattice collapse at all. On a payoff that is
SMOOTH in V this bypass is worth four orders of magnitude and the collapse is worth
nothing; the threshold is what closes it.""",
'''
DEG = 6


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    _, _, V = _draw(rng, num_paths, T)
    y = np.where(V >= VSTAR, _bs(X0 * math.exp(MU * T), V), 0.0)
    dseg = T / NSEG
    um, tm = _u_moments(DEG), _th_moments(DEG)
    per = np.array([sum(math.comb(m, i) * um[m - i] * CC ** i * tm[i]
                        for i in range(m + 1)) for m in range(DEG + 1)])
    sm = _sum_moments(per, NSEG, DEG)
    vm = np.array([sm[m] * dseg ** m for m in range(DEG + 1)])
    X = np.stack([V ** k for k in range(1, DEG + 1)], 1)
    hinge = _cv(y, X, vm[1:DEG + 1])
    x = _terminal(rng, num_paths, T, V)
    return _pack(x, V, hinge)
''', MOMENTS)

write("r4-collapse-cv", """R2 then the control variate: collapse the lattice exactly, then
subtract a degree-6 polynomial control variate in Theta = sum_k th_k with exact moments.
The composition is the entry's content. Collapsing replaces one sharp indicator in V by a
sum of 253 small steps, which is nearly smooth in Theta -- so the collapse is what makes
the control variate work, and the control variate is worth nothing without it.""",
'''
DEG = 6


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    L, pL = _lattice(T)
    th = _theta(rng.random((num_paths, NSEG)))
    Th = th.sum(1)
    dseg = T / NSEG
    y = np.empty(num_paths)
    for s in range(0, num_paths, 20000):
        tt = Th[s:s + 20000]
        Vg = L[None, :] + dseg * CC * tt[:, None]
        y[s:s + 20000] = np.where(Vg >= VSTAR, _bs(X0 * math.exp(MU * T), Vg), 0.0) @ pL
    tmu = _sum_moments(_th_moments(DEG), NSEG, DEG)
    X = np.stack([Th ** k for k in range(1, DEG + 1)], 1)
    hinge = _cv(y, X, tmu[1:DEG + 1])
    _, _, V = _draw(rng, num_paths, T)
    x = _terminal(rng, num_paths, T, V)
    return _pack(x, V, hinge)
''', LATTICE + MOMENTS)

write("r5-collapse-strat", """R2 then stratification instead of a control variate: collapse
the lattice exactly, then draw the four idiosyncratic latents by jittered Latin hypercube.
Included because the two routes past the collapse should be measured separately -- on L1
the pipeline took the control variate and the entry had been built around the
stratification.""",
'''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    L, pL = _lattice(T)
    u = np.empty((num_paths, NSEG))
    for k in range(NSEG):
        u[:, k] = (rng.permutation(num_paths) + rng.random(num_paths)) / num_paths
    Th = _theta(u).sum(1)
    dseg = T / NSEG
    acc = 0.0
    for s in range(0, num_paths, 20000):
        tt = Th[s:s + 20000]
        Vg = L[None, :] + dseg * CC * tt[:, None]
        acc += float(np.sum(np.where(Vg >= VSTAR, _bs(X0 * math.exp(MU * T), Vg), 0.0)
                            @ pL))
    hinge = acc / num_paths
    _, _, V = _draw(rng, num_paths, T)
    x = _terminal(rng, num_paths, T, V)
    return _pack(x, V, hinge)
''', LATTICE)

write("hazard-quadrature", """The recorded hazard, not a rung to beat: collapse the lattice
AND integrate the four idiosyncratic latents by Gauss-Legendre. The answer is then
deterministic in the path count, and the harness's two-count anti-hardcoding gate fails a
deterministic functional as a `constant` while it is correct. L1, M1 and N1 all carry this
hazard and it has never fired in eighteen one-shot draws or nine pipeline plans. Note that
the threshold makes the integrand KINKED in each latent, so this route is not even
accurate: that is the entry's own protection against it.""",
'''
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
''', LATTICE)
