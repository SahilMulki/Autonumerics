import math

import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.vectorize(math.erf, otypes=[float])
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu = 0.03
    sigma = 0.20
    lam = 1.50
    K = 2.2

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    sqdt = math.sqrt(dt)

    logX = np.zeros(num_paths)
    A = np.zeros(num_paths)
    idx_all = np.arange(num_paths)
    drift = (mu - 0.5 * sigma * sigma) * dt

    for _ in range(Nt):
        dW = rng.standard_normal(num_paths) * sqdt
        n = rng.poisson(lam * dt, num_paths)
        tot = int(n.sum())
        if tot > 0:
            J = 0.15 + 0.65 * rng.beta(2.0, 5.0, tot)
            idx = np.repeat(idx_all, n)
            jsum = np.bincount(idx, weights=J, minlength=num_paths)
        else:
            jsum = np.zeros(num_paths)
        # exact log-space update: GBM step times product of jump factors
        logX += drift + sigma * dW + jsum
        A += jsum

    X = np.exp(logX)
    paths = np.column_stack([X, A])

    # Hinge via conditional Monte Carlo: given the jump path (A),
    # X(T) = exp(A) * GBM(T), so E[(X-K)^+ | A] is Black-Scholes in closed form.
    s = sigma * math.sqrt(T)
    F = np.exp(A + mu * T)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    cond = F * _norm_cdf(d1) - K * _norm_cdf(d2)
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
