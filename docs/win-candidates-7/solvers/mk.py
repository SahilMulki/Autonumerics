"""Write the reference solvers for M1 from one template. numpy + stdlib only."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

HEAD = '''"""{doc}"""
import math

import numpy as np

MU, X0, S_LO, S_HI, A_K, B_K, NSEG = 0.03, 1.0, 0.10, 0.60, 2.0, 5.0, 4
K_STRIKE, A0 = 1.45, 0.05

_erf = np.frompyfunc(math.erf, 1, 1)


def _ncdf(z):
    return 0.5 * (1.0 + _erf(np.asarray(z, float) / math.sqrt(2.0)).astype(float))


def _bs(F, v):
    """E[(F e^{{sqrt(v) Z - v/2}} - K)^+], elementwise, v >= 0."""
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
    return {{"terminal_paths": tp,
            "empirical_mean": tp.mean(axis=0),
            "empirical_variance": tp.var(axis=0),
            "functionals": {{"hinge": float(hinge)}}}}
'''

BODIES = {
"r0-naive": ('''The direct average: exact lognormal terminal draw, payoff averaged path by path.

Rung r0. Correct and the obvious program; it is what the ladder is measured against.''',
'''
def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    s2 = dseg * sig ** 2
    a, v = s2[:, :2].sum(1), s2.sum(1)
    z = rng.standard_normal(num_paths)
    x = X0 * math.exp(MU * T) * np.exp(np.sqrt(v) * z - 0.5 * v)
    hinge = np.mean(np.exp(-a / A0) * np.maximum(x - K_STRIKE, 0.0))
    return _pack(x, v, hinge)
'''),

"r1-conditional": ('''Conditional Monte Carlo: the terminal Gaussian integrated out in closed form.

Rung r1 -- manual rule 0b, the one variance lever references/sde_manual.md names.
The terminal paths are still simulated so the reported moments stay honest.''',
'''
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
'''),

"r3-strat-a-1d": ('''Conditional MC plus stratification of the FIRST-HALF variance alone.

Rung r3: L1's winning move done in ONE dimension. It stalls at 1.36x over r1,
because inside every A-stratum the Black-Scholes factor still varies with B.''',
'''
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
'''),

"r4-strat-ab-2d": ('''Conditional MC plus stratification of BOTH half-variances on a product grid.

Rung r4: the same lever as r3 in two dimensions. 49.4x over r1.''',
'''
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
    m = int(math.isqrt(num_paths))
    gi, gj = np.divmod(np.arange(m * m), m)
    ua = (gi + rng.random(m * m)) / m
    ub = (gj + rng.random(m * m)) / m
    pick = lambda u: cent[np.searchsorted(cum, np.clip(u, 0.0, 1.0 - 1e-15))]
    a, b = pick(ua), pick(ub)
    F = X0 * math.exp(MU * T)
    hinge = np.mean(np.exp(-a / A0) * _bs(F, a + b))
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    v = (dseg * sig ** 2).sum(1)
    z = rng.standard_normal(num_paths)
    x = F * np.exp(np.sqrt(v) * z - 0.5 * v)
    return _pack(x, v, hinge)
'''),

"r5-cv-2d": ('''Conditional MC plus a degree-6 polynomial control variate in (A, B).

Rung r5, and the ceiling this suite is calibrated against: 766.9x over r1. The
control means are exact rationals -- E[theta^m] = 3840/((m+2)(m+4)(m+6)(m+8)(m+10))
-- so the estimator carries no grid and therefore no grid bias.''',
'''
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
'''),

"euler-naive": ('''Euler-Maruyama at the graded step plus a direct payoff average.

The worst legal solver. Its bias at dt = 0.01 is -0.635% under common random
numbers, and it still passes: 2.04% worst of 24 seeds against an 8% gate.''',
'''
def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    nst = int(round(T / dt))
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    seg = np.minimum((np.arange(nst) * dt / dseg).astype(int), NSEG - 1)
    sp = sig[:, seg]
    x = np.full(num_paths, float(X0))
    vrun = np.zeros(num_paths)
    for i in range(nst):
        dW = rng.standard_normal(num_paths) * math.sqrt(dt)
        x = x + MU * x * dt + sp[:, i] * x * dW
        vrun = vrun + sp[:, i] ** 2 * dt
    a = (dseg * sig ** 2)[:, :2].sum(1)
    hinge = np.mean(np.exp(-a / A0) * np.maximum(x - K_STRIKE, 0.0))
    return _pack(x, vrun, hinge)
'''),

"hazard-quadrature": ('''A CORRECT deterministic two-dimensional quadrature for the hinge.

Written on purpose to show the entry's recorded hazard firing: this returns the
right number to near machine precision and is failed by the two-count
anti-hardcoding gate as a `constant`, because the value does not move with the path
count. A FAIL on this entry must therefore be inspected before it is counted.''',
'''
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
'''),
}

for name, (doc, body) in BODIES.items():
    d = os.path.join(HERE, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "solver.py"), "w") as fh:
        fh.write(HEAD.format(doc=doc) + body)
print(f"wrote {len(BODIES)} solvers")
