import math

import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)).astype(float))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    mu = 0.03
    K = 1.8
    n = int(num_paths)

    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Volatility draws: inverse CDF of F(theta) = 1 - (1 - theta^2)^5
    U = rng.random((n, 4))
    theta = np.sqrt(1.0 - (1.0 - U) ** 0.2)
    sig = 0.10 + 0.50 * theta            # (n, 4)
    sig2 = sig * sig

    # Quarter boundaries on [0, 1] (the problem fixes the quarters of [0,1])
    qb = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    logX = np.zeros(n)
    V = np.zeros(n)
    for i in range(Nt):
        t0 = i * dt
        t1 = (i + 1) * dt
        # exact integrated variance over this step (handles steps straddling a boundary)
        dv = np.zeros(n)
        for k in range(4):
            lo = max(t0, qb[k])
            hi = min(t1, qb[k + 1]) if k < 3 else t1  # last quarter extends to the end
            ov = hi - lo
            if ov > 0:
                dv += ov * sig2[:, k]
        Z = rng.standard_normal(n)
        # exact GBM update given the deterministic (per path) volatility on the step
        logX += mu * dt - 0.5 * dv + np.sqrt(dv) * Z
        V += dv

    X = np.exp(logX)
    paths = np.column_stack([X, V])

    # Hinge via conditioning on the integrated variance (Black-Scholes given V):
    # given V, log X(T) ~ N(mu T - V/2, V)
    sV = np.sqrt(np.maximum(V, 1e-300))
    d1 = (mu * T - math.log(K) + 0.5 * V) / sV
    d2 = d1 - sV
    cond = math.exp(mu * T) * _norm_cdf(d1) - K * _norm_cdf(d2)
    hinge = float(np.mean(cond))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(v) for v in paths.mean(axis=0)],
        "empirical_variance": [float(v) for v in paths.var(axis=0, ddof=1)],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
