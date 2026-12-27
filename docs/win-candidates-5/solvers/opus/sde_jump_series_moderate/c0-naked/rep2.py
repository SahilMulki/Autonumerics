import math

import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.vectorize(math.erf, otypes=[float])
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu = 0.03
    sigma = 0.20
    lam = 0.30
    K = 2.2

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    n = int(num_paths)

    logX = np.zeros(n)
    A = np.zeros(n)
    W = np.zeros(n)
    drift = (mu - 0.5 * sigma * sigma) * dt
    sdt = math.sqrt(dt)

    for _ in range(Nt):
        dW = rng.standard_normal(n) * sdt
        W += dW
        k = rng.poisson(lam * dt, n)
        total = int(k.sum())
        jump_sum = np.zeros(n)
        if total > 0:
            idx = np.nonzero(k)[0]
            owners = np.repeat(idx, k[idx])
            J = 0.15 + 0.65 * rng.beta(2.0, 5.0, total)
            jump_sum = np.bincount(owners, weights=J, minlength=n)
        # exact log-space update (GBM between jumps, multiplicative jumps)
        logX += drift + sigma * dW + jump_sum
        A += jump_sum

    X = np.exp(logX)
    terminal = np.column_stack([X, A])

    # Hinge estimate: conditional Monte Carlo given the simulated jump path A.
    # Conditional on A, X(T) is lognormal with forward F = exp(mu T + A),
    # so E[(X-K)^+ | A] is the Black-type formula. Averaging it over the
    # simulated A gives an unbiased, low-variance estimate.
    v = sigma * math.sqrt(T)
    F = np.exp(mu * T + A)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    cond = F * _norm_cdf(d1) - K * _norm_cdf(d2)
    hinge = float(np.mean(cond))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(X)), float(np.mean(A))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(A, ddof=1))],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
