import math

import numpy as np


MU = 0.03
K_STRIKE = 1.45
A0 = 0.05
SIG_BASE = 0.10
SIG_SLOPE = 0.50
QUARTER_EDGES = [0.0, 0.25, 0.5, 0.75, 1.0]


def _erfc(x):
    """Complementary error function (Numerical Recipes Chebyshev fit, rel err < 1.2e-7)."""
    x = np.asarray(x, dtype=float)
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
            + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587
            + t * (-0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(poly)
    return np.where(x >= 0.0, ans, 2.0 - ans)


def _norm_cdf(x):
    return 0.5 * _erfc(-np.asarray(x, dtype=float) / math.sqrt(2.0))


def _quarter_overlaps(a, b):
    """Length of overlap of [a, b] with each quarter; last quarter extends to +inf."""
    out = np.zeros(4)
    for k in range(4):
        lo = QUARTER_EDGES[k]
        hi = QUARTER_EDGES[k + 1] if k < 3 else np.inf
        out[k] = max(0.0, min(b, hi) - max(a, lo))
    return out


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = int(num_paths)
    T = float(T)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Volatility draws: inverse CDF of F(theta) = 1 - (1 - theta^2)^5
    U = 1.0 - rng.random((n, 4))  # in (0, 1]
    theta = np.sqrt(np.clip(1.0 - U ** 0.2, 0.0, 1.0))
    sig = SIG_BASE + SIG_SLOPE * theta
    sig2 = sig * sig  # (n, 4)

    # Exact per-step integrated variance (handles quarter boundaries inside a step)
    W = np.empty((Nt, 4))
    for i in range(Nt):
        W[i] = _quarter_overlaps(i * dt, (i + 1) * dt)

    logX = np.zeros(n)
    V = np.zeros(n)
    for i in range(Nt):
        v = sig2 @ W[i]  # (n,)
        Z = rng.standard_normal(n)
        # Exact GBM step with deterministic (given theta) variance over the step
        logX += MU * dt - 0.5 * v + np.sqrt(v) * Z
        V += v

    X = np.exp(logX)
    terminal = np.column_stack([X, V])

    # First-half accumulated variance A = int_0^{1/2} sigma^2 dt
    wA = _quarter_overlaps(0.0, min(0.5, T))
    A = sig2 @ wA

    # Hinge via conditional Monte Carlo (Rao-Blackwellisation over the Brownian path):
    # given the vol draws, ln X(T) ~ N(mu T - V/2, V), so E[(X-K)^+ | theta] is
    # the undiscounted Black-Scholes call with forward F = exp(mu T), total variance V.
    F = math.exp(MU * T)
    sV = np.sqrt(np.maximum(V, 1e-300))
    d1 = (np.log(F / K_STRIKE) + 0.5 * V) / sV
    d2 = d1 - sV
    call = F * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)
    call = np.maximum(call, 0.0)
    hinge_samples = np.exp(-A / A0) * call
    hinge = float(np.mean(hinge_samples))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print(r2["empirical_mean"], r2["empirical_variance"], r2["functionals"])
