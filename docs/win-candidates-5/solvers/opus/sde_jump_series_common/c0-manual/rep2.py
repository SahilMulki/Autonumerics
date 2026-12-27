import math
import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu, sigma, lam = 0.03, 0.20, 1.50
    K = 2.2
    X0 = 1.0

    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)

    # State in log space: log X = log X0 + (mu - sigma^2/2) t + sigma W_t + A_t
    # Each step is sampled from its exact transition law (no discretization error).
    logX = np.full(num_paths, math.log(X0), dtype=float)
    A = np.zeros(num_paths, dtype=float)
    drift = (mu - 0.5 * sigma * sigma) * dt
    sqdt = math.sqrt(dt)

    for _ in range(Nt):
        dW = sqdt * rng.standard_normal(num_paths)
        counts = rng.poisson(lam * dt, size=num_paths)
        total = int(counts.sum())
        if total > 0:
            J = 0.15 + 0.65 * rng.beta(2.0, 5.0, size=total)
            idx = np.repeat(np.arange(num_paths), counts)
            jump_sum = np.bincount(idx, weights=J, minlength=num_paths)
        else:
            jump_sum = np.zeros(num_paths)
        logX += drift + sigma * dW + jump_sum
        A += jump_sum

    X = np.exp(logX)
    paths = np.column_stack([X, A])

    payoff = np.maximum(X - K, 0.0)
    hinge = float(np.mean(payoff))
    hinge_se = float(np.std(payoff, ddof=1) / math.sqrt(num_paths))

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
