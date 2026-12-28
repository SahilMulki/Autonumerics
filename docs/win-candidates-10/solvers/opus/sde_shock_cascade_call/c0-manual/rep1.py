import math

import numpy as np

# ---------------------------------------------------------------------------
# Problem constants
# ---------------------------------------------------------------------------
MU = 0.03
SIGMA = 0.20
X0 = 1.0
K = 1.15
CSTAR = 1.20

A1, A2, A3, A4, A5 = 0.25, 0.50, 2.40, 1.05, 0.49
LAM = 2.6

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _regime_law():
    j = np.arange(24)
    w = 3 + (j * j * j) % 29
    p = w.astype(float) / float(w.sum())
    return j.astype(float), p


def _normalisers():
    j, p = _regime_law()
    L1 = math.log(float(np.sum(p * np.exp(A1 * j))))
    L2 = LAM * math.expm1(A2)
    L3 = 3.0 * math.log(math.expm1(A3) / A3)
    L4 = 0.5 * A4 * A4
    L5 = math.log(math.expm1(A5) / A5)
    return L1, L2, L3, L4, L5


def _erfc(z):
    """Vectorised erfc (Numerical Recipes Chebyshev form, frac. error < 1.2e-7)."""
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.5 * az)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
            + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398
            + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(-az * az + poly)
    return np.where(z >= 0.0, ans, 2.0 - ans)


def _norm_cdf(x):
    return 0.5 * _erfc(-x / _SQRT2)


def _bs_given_c(c, T):
    """E[(X(T) - K)^+ | C(T) = c], integrating the Brownian leg exactly
    (undiscounted Black-Scholes with forward X0*exp(MU*T + c))."""
    sT = SIGMA * math.sqrt(T)
    logF = math.log(X0) + MU * T + c
    d1 = (logF - math.log(K) + 0.5 * sT * sT) / sT
    d2 = d1 - sT
    return np.exp(logF) * _norm_cdf(d1) - K * _norm_cdf(d2)


def _hinge_conditional(s, L4, T, nodes, weights, chunk=50000):
    """h(s) = E[1{C >= cstar} (X - K)^+ | all shocks except Z4],
    where C = s + A4*Z4 - L4. W is integrated by Black-Scholes, Z4 by
    Gauss-Legendre quadrature over {Z4 >= z*(s)}."""
    n = s.shape[0]
    out = np.zeros(n)
    z_hi = 10.0      # phi(z) e^{A4 z} is negligible beyond this
    z_lo_cap = -8.0  # and below this
    for i0 in range(0, n, chunk):
        sc = s[i0:i0 + chunk]
        zstar = (CSTAR - sc + L4) / A4
        lo = np.maximum(zstar, z_lo_cap)
        active = lo < z_hi
        if not np.any(active):
            continue
        sa = sc[active]
        la = lo[active]
        half = 0.5 * (z_hi - la)
        z = la[:, None] + half[:, None] * (nodes[None, :] + 1.0)
        c = sa[:, None] - L4 + A4 * z
        B = _bs_given_c(c, T)
        phi = _INV_SQRT_2PI * np.exp(-0.5 * z * z)
        h = half * ((phi * B) @ weights)
        res = np.zeros(sc.shape[0])
        res[active] = h
        out[i0:i0 + chunk] = res
    return out


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    N = int(num_paths)
    rng = np.random.default_rng(seed)

    L1, L2, L3, L4, L5 = _normalisers()
    j, p = _regime_law()

    # Z1: systematic (stratified) sampling of the 24-atom regime law;
    # every sample point is marginally uniform, so this is unbiased.
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    u0 = rng.random()
    u = (np.arange(N) + u0) / N
    Z1 = np.minimum(np.searchsorted(cdf, u, side="right"), 23).astype(float)
    Z1 = Z1[rng.permutation(N)]

    Z2 = rng.poisson(LAM, N).astype(float)
    Z3 = rng.random((N, 3)).sum(axis=1)
    Z4 = rng.standard_normal(N)
    Z5 = rng.random(N)
    G = rng.standard_normal(N)  # W(T)/sqrt(T): exact GBM transition

    # log-shocks (each Y_k normalised to mean one)
    s = (A1 * Z1 - L1) + (A2 * Z2 - L2) + (A3 * Z3 - L3) + (A5 * Z5 - L5)
    C = s + (A4 * Z4 - L4)

    # Exact log-GBM over [0, T]; the multiplicative shocks add to the log.
    logX = math.log(X0) + (MU - 0.5 * SIGMA * SIGMA) * T + SIGMA * math.sqrt(T) * G + C

    terminal = np.column_stack([logX, C])

    # Hinge: conditional Monte Carlo over the non-Gaussian shocks, with the
    # Brownian leg and the Gaussian market shock integrated out exactly.
    nodes, weights = np.polynomial.legendre.leggauss(32)
    hvals = _hinge_conditional(s, L4, T, nodes, weights)
    hinge = float(np.mean(hvals))
    hinge_se = float(np.std(hvals, ddof=1) / math.sqrt(N))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))],
        "empirical_variance": [float(np.var(terminal[:, 0], ddof=1)),
                               float(np.var(terminal[:, 1], ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": N,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=200000, dt=0.01, T=1, seed=42)
    print("mean:", r["empirical_mean"])
    print("var :", r["empirical_variance"])
    print("hinge:", r["functionals"]["hinge"], "+/-", r["functional_se"]["hinge"])
