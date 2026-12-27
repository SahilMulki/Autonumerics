import math

import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf_v = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + erf_v(x / math.sqrt(2.0)).astype(float))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = int(num_paths)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    mu = 0.03
    lam = 0.80
    K = 2.1
    a0 = 0.05

    # Volatility draws: theta via inverse CDF of F(t) = 1 - (1 - t^2)^5
    U = rng.random((n, 4))
    theta = np.sqrt(1.0 - (1.0 - U) ** 0.2)
    sig = 0.10 + 0.50 * theta
    sig2 = sig * sig

    # Quarter boundaries (scaled to the horizon [0,1] as specified)
    qb = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    # overlap of each grid step with each quarter
    overlap = np.zeros((Nt, 4))
    for i in range(Nt):
        t0 = i * dt
        t1 = (i + 1) * dt
        for k in range(4):
            lo = qb[k]
            hi = qb[k + 1] if k < 3 else max(qb[k + 1], T)
            ov = min(t1, hi) - max(t0, lo)
            if ov > 0:
                overlap[i, k] = ov

    logX = np.zeros(n)
    V = np.zeros(n)
    Jsum = np.zeros(n)
    A = np.zeros(n)

    for i in range(Nt):
        v = sig2 @ overlap[i]
        Z = rng.standard_normal(n)
        logX += mu * dt - 0.5 * v + np.sqrt(v) * Z
        V += v
        # A: variance over the first half of the horizon [0, 1/2]
        t0 = i * dt
        t1 = (i + 1) * dt
        ovA = np.zeros(4)
        for k in range(4):
            lo = qb[k]
            hi = qb[k + 1]
            lo2 = max(lo, 0.0)
            hi2 = min(hi, 0.5)
            ov = min(t1, hi2) - max(t0, lo2)
            if ov > 0:
                ovA[k] = ov
        if ovA.any():
            A += sig2 @ ovA
        # jumps
        counts = rng.poisson(lam * dt, n)
        maxc = int(counts.max()) if n > 0 else 0
        for c in range(1, maxc + 1):
            idx = np.nonzero(counts >= c)[0]
            if idx.size == 0:
                break
            J = 0.15 + 0.65 * rng.beta(2.0, 5.0, idx.size)
            logX[idx] += J
            Jsum[idx] += J

    X = np.exp(logX)

    # Hinge via conditional (Black-Scholes) expectation given vols and jumps
    Vs = np.maximum(V, 1e-300)
    sqV = np.sqrt(Vs)
    F = np.exp(mu * T + Jsum)
    d1 = (np.log(F / K) + 0.5 * Vs) / sqV
    d2 = d1 - sqV
    call = F * _norm_cdf(d1) - K * _norm_cdf(d2)
    call = np.maximum(call, 0.0)
    hinge = float(np.mean(np.exp(-A / a0) * call))

    terminal = np.column_stack([X, V])
    mean = terminal.mean(axis=0)
    var = terminal.var(axis=0, ddof=1)

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(m) for m in mean],
        "empirical_variance": [float(s) for s in var],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print(r2["empirical_mean"], r2["empirical_variance"], r2["functionals"])
