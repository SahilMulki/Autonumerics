import math

import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    f = np.frompyfunc(lambda v: 0.5 * (1.0 + math.erf(v / math.sqrt(2.0))), 1, 1)
    return f(x).astype(float)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu = 0.03
    sigma = 0.20
    lam = 1.50
    K = 2.2

    rng = np.random.default_rng(seed)
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    n = int(num_paths)

    # Brownian path (exact GBM in log space between steps) and jumps per step.
    logX = np.zeros(n)
    A = np.zeros(n)
    sq = math.sqrt(dt)
    for _ in range(Nt):
        dW = rng.standard_normal(n) * sq
        cnt = rng.poisson(lam * dt, n)
        tot = int(cnt.sum())
        jump_log = np.zeros(n)
        if tot > 0:
            B = rng.beta(2.0, 5.0, tot)
            J = 0.15 + 0.65 * B
            idx = np.repeat(np.arange(n), cnt)
            jump_log = np.bincount(idx, weights=J, minlength=n)
        logX += (mu - 0.5 * sigma * sigma) * dt + sigma * dW + jump_log
        A += jump_log

    X = np.exp(logX)
    paths = np.column_stack([X, A])

    # Hinge: conditional on the jump path, X(T) is lognormal -> Black-Scholes
    # conditional expectation (conditional Monte Carlo over the jumps).
    S0 = np.exp(mu * T + A)
    sT = sigma * math.sqrt(T)
    d1 = (np.log(S0 / K) + 0.5 * sigma * sigma * T) / sT
    d2 = d1 - sT
    cond = S0 * _norm_cdf(d1) - K * _norm_cdf(d2)
    hinge = float(np.mean(cond))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(v) for v in paths.mean(axis=0)],
        "empirical_variance": [float(v) for v in paths.var(axis=0, ddof=1)],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
