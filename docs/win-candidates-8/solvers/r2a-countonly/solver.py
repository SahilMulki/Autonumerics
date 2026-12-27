"""R1 + HALF of R2: the Poisson COUNT summed out, the Beta jump SIZES still sampled.

Added 2026-12-26, after the Opus screen, because `c0-manual/rep3` did exactly this
and no rung on the authored ladder matched it. It loops n = 0..NMAX, weights each
branch by its Poisson mass, and prices a Black-Scholes call per branch -- but each
branch is fed a SAMPLED partial sum of shifted-Beta draws, not the convolved law
`r2-jumpexact` builds. So the discrete weight is taken and the continuous
convolution is not, and the convolution is the half with no closed form (Merton's
series needs Gaussian log-jumps; an n-fold convolution of shifted Betas is not
elementary).

Its purpose is to make one reading unavailable. Without this rung, a unit that
sums the count out can only be placed between `r1-conditional` and
`r2-jumpexact`, and a small measured gain could be read either as "the reduction
is worth little" or as "the unit spent too small a budget on it". With it, the
question is settled by a reference that spends a generous budget on exactly the
same half.

The branches deliberately SHARE their jump draws (`cum[:, n]` is the first n of one
Beta row), which is the common-random-numbers form and is what rep3 wrote. Each
term is still correct in law: `cum[:, n]` is a sum of n i.i.d. shifted Betas.
"""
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


NMAX = 20  # the payoff-weighted tail, not the probability tail: see BUILD.md s4.


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    dseg = T / NSEG
    sig = S_LO + (S_HI - S_LO) * _theta(rng.random((num_paths, NSEG)))
    s2 = dseg * sig ** 2
    a, v = s2[:, :2].sum(1), s2.sum(1)

    # One row of NMAX shifted-Beta draws per path; branch n uses its first n.
    j = J_LO + J_SC * rng.beta(J_A, J_B, size=(num_paths, NMAX))
    cum = np.zeros((num_paths, NMAX + 1))
    np.cumsum(j, axis=1, out=cum[:, 1:])

    lt = LAM * T
    acc = np.zeros(num_paths)
    for n in range(NMAX + 1):
        pn = math.exp(-lt + n * math.log(lt) - math.lgamma(n + 1.0))
        if pn == 0.0:
            continue
        acc += pn * _bs(X0 * math.exp(MU * T) * np.exp(cum[:, n]), v)
    hinge = float(np.mean(np.exp(-a / A0) * acc))

    x, _ = _sim_terminal(rng, num_paths, T)
    return _pack(x, v, hinge)
