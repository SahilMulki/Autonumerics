import math
import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)).astype(float))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu, sigma, lam = 0.03, 0.20, 0.30
    K = 2.2
    X0 = 1.0

    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)

    # Exact stepping: log X advances by its exact Gaussian increment plus the
    # sum of the log-jumps in the step (no discretisation error at any dt).
    logX = np.full(num_paths, math.log(X0))
    A = np.zeros(num_paths)
    drift = (mu - 0.5 * sigma ** 2) * dt
    sqdt = math.sqrt(dt)
    idx_all = np.arange(num_paths)

    for _ in range(Nt):
        Z = rng.standard_normal(num_paths)
        n = rng.poisson(lam * dt, size=num_paths)
        tot = int(n.sum())
        jump_sum = np.zeros(num_paths)
        if tot > 0:
            J = 0.15 + 0.65 * rng.beta(2.0, 5.0, size=tot)
            owners = np.repeat(idx_all, n)
            jump_sum = np.bincount(owners, weights=J, minlength=num_paths)
        logX = logX + drift + sigma * sqdt * Z + jump_sum
        A = A + jump_sum

    X = np.exp(logX)
    paths = np.column_stack([X, A])

    # Hinge by conditional Monte Carlo: given the jump path (through A), X(T) is
    # lognormal with forward F = X0 exp(mu T + A) and vol sigma sqrt(T).
    sT = sigma * math.sqrt(T)
    F = X0 * np.exp(mu * T + A)
    d1 = (np.log(F / K) + 0.5 * sT ** 2) / sT
    d2 = d1 - sT
    cond = F * _norm_cdf(d1) - K * _norm_cdf(d2)
    hinge = float(np.mean(cond))
    hinge_se = float(np.std(cond, ddof=1) / math.sqrt(num_paths))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(X)), float(np.mean(A))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(A, ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
