import math

import numpy as np


_erf_vec = np.frompyfunc(math.erf, 1, 1)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + _erf_vec(x / math.sqrt(2.0)).astype(float))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu = 0.03
    sigma = 0.20
    lam = 1.50
    K = 2.2
    b = 2.0

    rng = np.random.default_rng(seed)
    n = int(num_paths)
    T = float(T)
    Nt = max(1, int(round(T / dt)))
    h = T / Nt
    sqh = math.sqrt(h)

    W = np.zeros(n)
    A = np.zeros(n)
    idx_all = np.arange(n)

    for _ in range(Nt):
        # Brownian increment (log-scheme is exact for GBM part)
        W += sqh * rng.standard_normal(n)
        # Poisson jumps in this step, with Beta-distributed log-sizes
        k = rng.poisson(lam * h, size=n)
        tot = int(k.sum())
        if tot > 0:
            Bv = rng.beta(2.0, 5.0, size=tot)
            Jv = 0.15 + 0.65 * Bv
            idx = np.repeat(idx_all, k)
            A += np.bincount(idx, weights=Jv, minlength=n)

    drift = (mu - 0.5 * sigma * sigma) * T
    logX = drift + sigma * W + A
    X = np.exp(logX)

    paths = np.empty((n, 2))
    paths[:, 0] = X
    paths[:, 1] = A

    mean = paths.mean(axis=0)
    var = paths.var(axis=0, ddof=1)

    # Conditional (Rao-Blackwellised) estimator of the probit functional:
    # given the jump part A, log X(T) ~ N(drift + A, sigma^2 T), and
    # E[Phi(b(Y - k))] for Y ~ N(m, s^2) equals Phi(b(m - k)/sqrt(1 + b^2 s^2)).
    logK = math.log(K)
    s2 = sigma * sigma * T
    z = b * (drift + A - logK) / math.sqrt(1.0 + b * b * s2)
    probit = float(np.mean(_norm_cdf(z)))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(mean[0]), float(mean[1])],
        "empirical_variance": [float(var[0]), float(var[1])],
        "functionals": {"probit": probit},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
    out2 = solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)
    print(out2["empirical_mean"], out2["empirical_variance"], out2["functionals"])
