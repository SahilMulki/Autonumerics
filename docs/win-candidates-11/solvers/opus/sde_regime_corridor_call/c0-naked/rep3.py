import math

import numpy as np


SIG_HI = 0.46
SIG_LO = 0.14
R_HI = 1.6
R_LO = 2.4
MU = 0.03
A_SHOCK = 0.08
K_STRIKE = 1.25
CORR_LO = 0.50
CORR_HI = 0.70


def _norm_cdf(x):
    """Vectorised standard normal CDF (Numerical Recipes erfc, rel err < 1.2e-7)."""
    x = np.asarray(x, dtype=float)
    z = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
            + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398
            + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    r = t * np.exp(-z * z + poly)  # erfc(z)
    return np.where(x >= 0.0, 1.0 - 0.5 * r, 0.5 * r)


def _simulate_occupation(rng, n, T):
    """Exact simulation of the high-regime occupation time of the chain on [0, T]."""
    t = np.zeros(n)
    tau = np.zeros(n)
    state = np.ones(n, dtype=bool)  # True = high regime; J(0) = 1
    active = np.arange(n)
    while active.size > 0:
        st = state[active]
        rates = np.where(st, R_HI, R_LO)
        hold = rng.exponential(1.0, size=active.size) / rates
        remaining = T - t[active]
        step = np.minimum(hold, remaining)
        tau[active] += np.where(st, step, 0.0)
        t[active] += step
        state[active] = ~st
        still = hold < remaining
        active = active[still]
    return tau


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt  # the chain and the GBM given the chain are sampled exactly on [0, T]

    n = int(num_paths)

    # Regime chain -> exact occupation time Tau(T)
    tau = _simulate_occupation(rng, n, T)

    # Given the chain path, log X(T-) is Gaussian with integrated variance V
    V = SIG_HI ** 2 * tau + SIG_LO ** 2 * (T - tau)
    Z = rng.standard_normal(n)
    U = rng.random(n)

    c_shock = (math.exp(A_SHOCK) - 1.0) / A_SHOCK  # E[exp(a U)]
    shock = np.exp(A_SHOCK * U) / c_shock
    X = np.exp(MU * T - 0.5 * V + np.sqrt(V) * Z) * shock

    terminal = np.column_stack([X, tau])
    mean = terminal.mean(axis=0)
    var = terminal.var(axis=0, ddof=1)

    # Hinge by conditional Monte Carlo: given Tau, integrate the Brownian part
    # in closed form (Black-Scholes) and the uniform shock by Gauss-Legendre.
    in_corr = (tau >= CORR_LO) & (tau <= CORR_HI)
    contrib = np.zeros(n)
    if np.any(in_corr):
        Vc = V[in_corr]
        sV = np.sqrt(Vc)
        nodes, weights = np.polynomial.legendre.leggauss(16)
        u_nodes = 0.5 * (nodes + 1.0)
        u_w = 0.5 * weights
        price = np.zeros(Vc.size)
        F0 = math.exp(MU * T)
        for u, w in zip(u_nodes, u_w):
            F = F0 * math.exp(A_SHOCK * u) / c_shock
            d1 = (np.log(F / K_STRIKE) + 0.5 * Vc) / sV
            d2 = d1 - sV
            price += w * (F * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2))
        contrib[in_corr] = price
    hinge = float(contrib.mean())

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(m) for m in mean],
        "empirical_variance": [float(v) for v in var],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=200000, dt=0.01, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
