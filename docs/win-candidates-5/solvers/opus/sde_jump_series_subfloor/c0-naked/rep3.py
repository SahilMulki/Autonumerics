import math
import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erfc = np.vectorize(math.erfc, otypes=[float])
    return 0.5 * erfc(-x / math.sqrt(2.0))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu, sigma, lam = 0.03, 0.20, 0.30
    K = 16.0
    rng = np.random.default_rng(seed)

    Nt = max(1, round(T / dt))
    dt = T / Nt

    # ---- path simulation (exact log-space stepping on the dt grid) ----
    logX = np.zeros(num_paths)
    A = np.zeros(num_paths)
    drift = (mu - 0.5 * sigma ** 2) * dt
    sq = math.sqrt(dt)
    for _ in range(Nt):
        dW = rng.standard_normal(num_paths) * sq
        nj = rng.poisson(lam * dt, size=num_paths)
        tot = int(nj.sum())
        jump_sum = np.zeros(num_paths)
        if tot > 0:
            J = 0.15 + 0.65 * rng.beta(2.0, 5.0, size=tot)
            idx = np.repeat(np.arange(num_paths), nj)
            np.add.at(jump_sum, idx, J)
        logX += drift + sigma * dW + jump_sum
        A += jump_sum
    X = np.exp(logX)
    paths = np.column_stack([X, A])

    # ---- hinge: condition on jump count, Black-Scholes in W, IS on jump sizes ----
    m = (mu - 0.5 * sigma ** 2) * T
    sT = sigma * math.sqrt(T)
    lnK = math.log(K)

    def cond_hinge(Asum):
        Asum = np.asarray(Asum, dtype=float)
        d2 = (m + Asum - lnK) / sT
        d1 = d2 + sT
        return np.exp(m + Asum + 0.5 * sT ** 2) * _norm_cdf(d1) - K * _norm_cdf(d2)

    LT = lam * T
    nmax = 14
    M = max(1000, num_paths // 4)
    hinge = 0.0
    # n = 0 term (deterministic)
    hinge += math.exp(-LT) * float(cond_hinge(np.array([0.0]))[0])
    for n in range(1, nmax + 1):
        pn = math.exp(-LT) * LT ** n / math.factorial(n)
        # proposal Beta(3,2); target Beta(2,5); weight = 2.5 (1-B)^3 / B
        B = rng.beta(3.0, 2.0, size=(M, n))
        B = np.clip(B, 1e-300, 1.0)
        logw = np.sum(math.log(2.5) + 3.0 * np.log1p(-np.minimum(B, 1 - 1e-16)) - np.log(B), axis=1)
        w = np.exp(logw)
        Asum = np.sum(0.15 + 0.65 * B, axis=1)
        hinge += pn * float(np.mean(w * cond_hinge(Asum)))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(v) for v in paths.mean(axis=0)],
        "empirical_variance": [float(v) for v in paths.var(axis=0, ddof=1)],
        "functionals": {"hinge": float(hinge)},
    }


if __name__ == "__main__":
    r = solve_sde(400000, 0.04, 1, 42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
