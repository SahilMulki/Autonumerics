import math

import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erfc = np.vectorize(math.erfc, otypes=[float])
    return 0.5 * erfc(-x / math.sqrt(2.0))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu = 0.03
    sigma = 0.20
    lam = 0.30
    K = 16.0

    rng = np.random.default_rng(seed)
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    n = int(num_paths)

    # ---------------- Honest path simulation (exact per step) ----------------
    logC = np.zeros(n)
    A = np.zeros(n)
    drift = (mu - 0.5 * sigma * sigma) * dt
    sq = math.sqrt(dt)
    idx = np.arange(n)
    for _ in range(Nt):
        dW = rng.standard_normal(n) * sq
        logC += drift + sigma * dW
        counts = rng.poisson(lam * dt, n)
        tot = int(counts.sum())
        if tot > 0:
            J = 0.15 + 0.65 * rng.beta(2.0, 5.0, tot)
            ids = np.repeat(idx, counts)
            A += np.bincount(ids, weights=J, minlength=n)
    X = np.exp(logC + A)
    paths = np.column_stack([X, A])

    # ------------- Hinge: importance sampling on the jump count -------------
    # Conditional on the jumps, X(T) is lognormal; the Brownian part is
    # integrated in closed form (Black-Scholes), the jump count is drawn from a
    # tilted Poisson(lam_is) with likelihood-ratio weights.
    lam_T = lam * T
    lam_is = 9.0
    m_is = n
    nj = rng.poisson(lam_is, m_is)
    logw = -(lam_T - lam_is) + nj * math.log(lam_T / lam_is)
    tot = int(nj.sum())
    S = np.zeros(m_is)
    if tot > 0:
        J = 0.15 + 0.65 * rng.beta(2.0, 5.0, tot)
        ids = np.repeat(np.arange(m_is), nj)
        S = np.bincount(ids, weights=J, minlength=m_is)
    sT = sigma * math.sqrt(T)
    m = (mu - 0.5 * sigma * sigma) * T
    d2 = (m + S - math.log(K)) / sT
    d1 = d2 + sT
    fwd = np.exp(m + S + 0.5 * sT * sT)
    cond = fwd * _norm_cdf(d1) - K * _norm_cdf(d2)
    cond = np.maximum(cond, 0.0)
    vals = np.exp(logw) * cond
    hinge = float(np.mean(vals))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(v) for v in paths.mean(axis=0)],
        "empirical_variance": [float(v) for v in paths.var(axis=0, ddof=1)],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
