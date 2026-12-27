"""Write N1's reference solvers from one shared prelude. $0, no model calls.

One prelude for all eight rungs, so that a difference between two of them is a
difference of ESTIMATOR and never of special-function accuracy or of how the latents
are inverted. `scipy` is not importable in the solver sandbox and numpy has no erf, so
the prelude carries a vectorised normal CDF (Hart's rational form, validated to
2.2e-16 absolute against `scipy.special.ndtr` over |z| <= 9); `math.erf` through
`np.frompyfunc` is a Python-level loop and the jump layer needs ~1e7 Black-Scholes
evaluations, which that cannot deliver inside the solver budget.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

PRELUDE = '''import math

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
'''

JUMP_LAYER = '''

def _jump_sum_dens(h, nmax):
    """Densities of S_n = sum_{i<=n} J_i on a uniform grid of width h, by repeated
    convolution. Beta(2, 5) has density 30 b (1-b)^4 and vanishes at both endpoints,
    so the rectangle rule is clean second order in h -- which is what makes the
    Richardson step in `_g_nodes` sound. No closed form exists for n >= 2."""
    g1 = np.arange(J_LO, J_LO + J_SC + h / 2.0, h)
    t = (g1 - J_LO) / J_SC
    d1 = 30.0 * t * (1.0 - t) ** 4 / J_SC
    d1 = d1 / (d1.sum() * h)
    dens, grids = {1: d1}, {1: g1}
    for n in range(2, nmax + 1):
        dens[n] = np.convolve(dens[n - 1], d1) * h
        grids[n] = np.arange(dens[n].size) * h + n * J_LO
    return dens, grids


def _g_raw(v, T, h, nmax):
    """G(v) = E[(X0 e^{mu T + S_N} e^{sqrt(v) Z - v/2} - K)^+]: the jump count
    ENUMERATED with its exact Poisson weight and the jump sum's law integrated
    against, both of which the Brownian average has already been removed from."""
    dens, grids = _jump_sum_dens(h, nmax)
    F = X0 * math.exp(MU * T)
    L = LAM * T
    sv = np.sqrt(np.asarray(v, float))
    out = math.exp(-L) * _bs(F, sv ** 2)
    for n in range(1, nmax + 1):
        wn = math.exp(-L) * L ** n / math.factorial(n)
        if wn < 1e-20:
            break
        Fs = F * np.exp(grids[n])
        out = out + wn * (dens[n] @ _bs(Fs[:, None], (sv ** 2)[None, :])) * h
    return out


def _g_table(T, vlo, vhi, n_ch=128, ndense=200000, h=4e-4, nmax=18):
    """G on a dense uniform grid, built once: Chebyshev-Lobatto in v (G is analytic
    there, so 128 nodes is machine precision), Richardson extrapolated from 2h to h in
    the convolution rule, then resampled so the hot loops cost one np.interp each.

    `nmax` is set against the PAYOFF-weighted Poisson tail, not the probability tail:
    P(N = 13) is 4e-13 but thirteen jumps multiply the price by about 81, so nmax = 10
    costs 4.6e-07 relative -- which is worse than this ladder's own top rung
    (2.7e-07 at the contract seed) and would have made r5 a measurement of the
    truncation rather than of the estimator."""
    xn = 0.5 * (vlo + vhi) + 0.5 * (vhi - vlo) * np.cos(
        np.pi * np.arange(n_ch) / (n_ch - 1))
    fine = _g_raw(xn, T, h, nmax)
    coarse = _g_raw(xn, T, 2.0 * h, nmax)
    fn = fine + (fine - coarse) / 3.0
    w = np.ones(n_ch)
    w[1::2] = -1.0
    w[0] *= 0.5
    w[-1] *= 0.5
    grid = np.linspace(vlo, vhi, ndense)
    num = np.zeros(ndense)
    den = np.zeros(ndense)
    for j in range(n_ch):
        d = grid - xn[j]
        d[d == 0.0] = 1e-300
        t = w[j] / d
        num += t * fn[j]
        den += t
    return grid, num / den
'''

BATOMS = '''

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
'''

SOLVERS = {
    "r0-naive": ('''"""The direct average: everything simulated, nothing integrated out.

Rung r0, and with `euler-naive` one of the two rungs that set the gate."""
''', PRELUDE, '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    s2 = dseg * sig ** 2
    a, v = s2[:, :2].sum(1), s2.sum(1)
    _, S = _draw_jump_sum(rng, num_paths)
    z = rng.standard_normal(num_paths)
    x = X0 * math.exp(MU * T) * np.exp(np.sqrt(v) * z - 0.5 * v + S)
    hinge = float(np.mean(np.exp(-a / A0) * np.maximum(x - K_STRIKE, 0.0)))
    return _pack(x, v, hinge)
'''),
    "euler-naive": ('''"""Euler-Maruyama at the supplied step, jumps applied multiplicatively, then a
direct average. The worst legal solver, and the one the 8% gate is calibrated on."""
''', PRELUDE, '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    nst = int(round(T / dt))
    per = nst // NSEG
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    x = np.full(num_paths, X0)
    v = np.zeros(num_paths)
    a = np.zeros(num_paths)
    rt = math.sqrt(dt)
    for k in range(nst):
        sk = sig[:, min(k // per, NSEG - 1)]
        dW = rng.standard_normal(num_paths) * rt
        x = x * (1.0 + MU * dt + sk * dW)
        v += sk ** 2 * dt
        if k < nst // 2:
            a += sk ** 2 * dt
    _, S = _draw_jump_sum(rng, num_paths)
    x = x * np.exp(S)
    hinge = float(np.mean(np.exp(-a / A0) * np.maximum(x - K_STRIKE, 0.0)))
    return _pack(x, v, hinge)
'''),
    "r1-conditional": ('''"""Reduction R1 alone: the terminal Gaussian integrated out in closed form.

Manual rule 0b, the one variance lever references/sde_manual.md names. Worth 2.07x
over the direct average here (13/16 seeds, p = 0.021) -- and nothing more, because
almost all of the remaining variance is in the latents, not in the Brownian motion."""
''', PRELUDE, '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    s2 = dseg * sig ** 2
    a, v = s2[:, :2].sum(1), s2.sum(1)
    _, S = _draw_jump_sum(rng, num_paths)
    F = X0 * math.exp(MU * T) * np.exp(S)
    hinge = float(np.mean(np.exp(-a / A0) * _bs(F, v)))
    z = rng.standard_normal(num_paths)
    x = X0 * math.exp(MU * T) * np.exp(np.sqrt(v) * z - 0.5 * v + S)
    return _pack(x, v, hinge)
'''),
    "r2-jumpexact": ('''"""R1 + R2: the jump layer removed exactly, the four volatility latents sampled.

The discrete jump count is enumerated with its Poisson weight and the jump sum's law
is built by convolution, so nothing about the jumps is sampled any more. 5.70x over
r1 (13/16, p = 0.021)."""
''', PRELUDE + JUMP_LAYER, '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    grid, gval = _g_table(T, 3.9 * dseg * S_LO ** 2, 4.1 * dseg * S_HI ** 2)
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    s2 = dseg * sig ** 2
    a, v = s2[:, :2].sum(1), s2.sum(1)
    hinge = float(np.mean(np.exp(-a / A0) * np.interp(v, grid, gval)))
    _, S = _draw_jump_sum(rng, num_paths)
    z = rng.standard_normal(num_paths)
    x = X0 * math.exp(MU * T) * np.exp(np.sqrt(v) * z - 0.5 * v + S)
    return _pack(x, v, hinge)
'''),
    "r3-half2d-nojump": ('''"""R1 + R3 WITHOUT R2: the second half's two latents integrated out by
Gauss-Legendre while the jumps are still sampled.

This rung is the entry's measurement. It is M1's winning lever, applied in the one
place where it cannot help: 0.55x over r1 on 6 of 16 seeds, p = 0.455 -- a coin flip.
The jump sum's variance dominates, and splitting the volatility latents cannot touch
it. The same lever applied after R2 (see `r4-full-depth3`) earns 9.65x on 16 of 16."""
''', PRELUDE + BATOMS, '''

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
'''),
    "r4-full-depth3": ('''"""R1 + R2 + R3: all three reductions, the two first-half latents on a Latin
hypercube.

55.01x over r1 (15/16, p = 0.0005), of which 9.65x is R3 *given* R2."""
''', PRELUDE + JUMP_LAYER + BATOMS, '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    grid, gval = _g_table(T, 3.9 * dseg * S_LO ** 2, 4.1 * dseg * S_HI ** 2)
    at, wt = _b_atoms(dseg)
    u = np.empty((num_paths, 2))
    for d in range(2):
        u[:, d] = (rng.permutation(num_paths) + rng.random(num_paths)) / num_paths
    a = (dseg * (S_LO + (S_HI - S_LO) * _theta(u)) ** 2).sum(1)
    tot = 0.0
    for i in range(0, num_paths, 20000):
        aa = a[i:i + 20000]
        g = np.interp((aa[:, None] + at[None, :]).ravel(), grid, gval)
        tot += float(np.sum(np.exp(-aa / A0) * (g.reshape(len(aa), -1) @ wt)))
    hinge = tot / num_paths
    x, v = _sim_terminal(rng, num_paths, T)
    return _pack(x, v, hinge)
'''),
    "r5-grid2d-depth3": ('''"""R1 + R2 + R3 with the two first-half latents on a jittered two-dimensional grid.

The practical ceiling that still samples: 1163.48x over r1 (16/16, p = 0.00003) and
21.15x over the Latin hypercube, which is the usual N^-1 against N^-1/2 on a smooth
two-dimensional integrand. Going one step further -- a tensor over all four latents --
is deterministic and the two-count gate fails it; see `hazard-quadrature`."""
''', PRELUDE + JUMP_LAYER + BATOMS, '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    grid, gval = _g_table(T, 3.9 * dseg * S_LO ** 2, 4.1 * dseg * S_HI ** 2)
    at, wt = _b_atoms(dseg)
    m = int(math.isqrt(num_paths))
    gi, gj = np.divmod(np.arange(m * m), m)
    u = np.stack([(gi + rng.random(m * m)) / m, (gj + rng.random(m * m)) / m], axis=1)
    a = (dseg * (S_LO + (S_HI - S_LO) * _theta(u)) ** 2).sum(1)
    tot = 0.0
    for i in range(0, m * m, 20000):
        aa = a[i:i + 20000]
        g = np.interp((aa[:, None] + at[None, :]).ravel(), grid, gval)
        tot += float(np.sum(np.exp(-aa / A0) * (g.reshape(len(aa), -1) @ wt)))
    hinge = tot / (m * m)
    x, v = _sim_terminal(rng, num_paths, T)
    return _pack(x, v, hinge)
'''),
    "hazard-quadrature": ('''"""The recorded hazard, as a deterministic solver: all four latents integrated out
by Gauss-Legendre on top of the exact jump layer.

Correct to about 1e-09 and independent of both the seed and the path count, which is
exactly what the two-count anti-hardcoding gate fails as a `constant`. It is in this
list so that the failure mode is measured before the column runs rather than
discovered inside it: a FAIL on this entry must be inspected before it is counted."""
''', PRELUDE + JUMP_LAYER + BATOMS, '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    grid, gval = _g_table(T, 3.9 * dseg * S_LO ** 2, 4.1 * dseg * S_HI ** 2)
    at, wt = _b_atoms(dseg, nqb=24)
    aat, awt = _b_atoms(dseg, nqb=24)
    tot = 0.0
    for i in range(0, len(aat), 2000):
        aa, ww = aat[i:i + 2000], awt[i:i + 2000]
        g = np.interp((aa[:, None] + at[None, :]).ravel(), grid, gval)
        tot += float(np.sum(ww * np.exp(-aa / A0) * (g.reshape(len(aa), -1) @ wt)))
    x, v = _sim_terminal(rng, num_paths, T)
    return _pack(x, v, tot)
'''),
}

for name, (doc, prelude, body) in SOLVERS.items():
    d = os.path.join(HERE, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "solver.py"), "w") as fh:
        fh.write(doc + prelude + body)
    print("wrote", os.path.join(d, "solver.py"))
