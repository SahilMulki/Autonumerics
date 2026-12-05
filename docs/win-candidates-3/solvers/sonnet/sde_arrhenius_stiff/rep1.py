import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L = 50.0
    K = 2.0
    sigma = 1.0

    rng = np.random.default_rng(seed)

    Nt = max(1, round(T / dt))
    dt = T / Nt

    # The outer step dt = 0.04 gives L*K*dt = 4, which is far too large for an
    # accurate explicit scheme. Each outer step is therefore split into m
    # substeps, using exact Brownian increments on the fine grid.
    m = 40
    h = dt / m
    sq = sigma * np.sqrt(h)

    X = np.zeros(num_paths, dtype=np.float64)

    for _ in range(Nt * m):
        dW = sq * rng.standard_normal(num_paths)
        a0 = -L * (np.exp(X) - K)
        Xp = X + h * a0 + dW
        a1 = -L * (np.exp(Xp) - K)
        # Stochastic Heun (trapezoidal) step: weak order 2 for additive noise.
        X = X + 0.5 * h * (a0 + a1) + dW

    mean = float(np.mean(X))
    var = float(np.var(X, ddof=1))

    return {
        "terminal_paths": X,
        "empirical_mean": mean,
        "empirical_variance": var,
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=20000, dt=0.04, T=1, seed=42)
    print(res["empirical_mean"], res["empirical_variance"])
