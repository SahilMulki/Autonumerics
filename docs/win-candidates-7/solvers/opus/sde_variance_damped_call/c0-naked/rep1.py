import math

import numpy as np


_erf_vec = np.frompyfunc(math.erf, 1, 1)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + _erf_vec(x / math.sqrt(2.0)).astype(float))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = int(num_paths)
    T = float(T)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    mu = 0.03
    K = 1.45
    a0 = 0.05

    # Per-path volatility draws via inverse CDF: F(theta) = 1 - (1 - theta^2)^5
    U = rng.random((n, 4))
    theta = np.sqrt(np.clip(1.0 - (1.0 - U) ** 0.2, 0.0, 1.0))
    sig = 0.10 + 0.50 * theta  # shape (n, 4)
    sig2 = sig * sig

    logX = np.zeros(n)
    V = np.zeros(n)
    A = np.zeros(n)
    sqdt = math.sqrt(dt)

    for i in range(Nt):
        tmid = (i + 0.5) * dt
        # quarter index on [0,1] (horizon fractions of T=1 as specified)
        k = int(tmid * 4.0)
        if k > 3:
            k = 3
        if k < 0:
            k = 0
        s = sig[:, k]
        s2 = sig2[:, k]
        Z = rng.standard_normal(n)
        # exact log-step for piecewise-constant coefficients
        logX += (mu - 0.5 * s2) * dt + s * sqdt * Z
        V += s2 * dt
        if tmid < 0.5:
            A += s2 * dt

    X = np.exp(logX)
    terminal = np.column_stack([X, V])

    # Conditional Monte Carlo for the hinge: given the volatility draws, X(T) is
    # lognormal with mean exp(mu T) and total log-variance V, so the conditional
    # call value is Black's formula; average it with the damping factor.
    F = math.exp(mu * T)
    sqV = np.sqrt(np.maximum(V, 1e-300))
    d1 = (np.log(F / K) + 0.5 * V) / sqV
    d2 = d1 - sqV
    call = F * _norm_cdf(d1) - K * _norm_cdf(d2)
    call = np.maximum(call, 0.0)
    damp = np.exp(-A / a0)
    hinge = float(np.mean(damp * call))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
    out2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print(out2["empirical_mean"], out2["empirical_variance"], out2["functionals"])
