import math

import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)).astype(float))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu = 0.03
    sigma = 0.20
    lam = 1.50
    K = 2.2

    rng = np.random.default_rng(seed)
    n = int(num_paths)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    sqdt = math.sqrt(dt)

    logX = np.zeros(n)
    A = np.zeros(n)
    drift = (mu - 0.5 * sigma * sigma) * dt
    path_idx = np.arange(n)

    # Exact transition per step: GBM in log coordinates plus compound Poisson log-jumps
    for _ in range(Nt):
        dW = rng.standard_normal(n) * sqdt
        counts = rng.poisson(lam * dt, size=n)
        total = int(counts.sum())
        if total > 0:
            B = rng.beta(2.0, 5.0, size=total)
            J = 0.15 + 0.65 * B
            idx = np.repeat(path_idx, counts)
            sumJ = np.bincount(idx, weights=J, minlength=n)
        else:
            sumJ = np.zeros(n)
        logX += drift + sigma * dW + sumJ
        A += sumJ

    X = np.exp(logX)
    terminal = np.column_stack([X, A])

    # Conditional Monte Carlo for the probit: integrate the Brownian part analytically.
    # Given A, log X(T) = (mu - sigma^2/2) T + A + sigma W_T, so
    # E[Phi(2(log X - log K)) | A] = Phi(2(m + A - log K) / sqrt(1 + 4 sigma^2 T)).
    m = (mu - 0.5 * sigma * sigma) * T
    denom = math.sqrt(1.0 + 4.0 * sigma * sigma * T)
    arg = 2.0 * (m + A - math.log(K)) / denom
    probit = float(np.mean(_norm_cdf(arg)))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(X)), float(np.mean(A))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(A, ddof=1))],
        "functionals": {"probit": probit},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
