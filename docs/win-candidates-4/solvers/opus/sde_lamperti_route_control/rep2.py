import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    s0 = 1.0
    gamma = 2.0
    c = 1.2

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal substeps within each outer step to reduce weak bias
    M = 8
    h = dt / M
    sqh = np.sqrt(h)

    X = np.zeros(num_paths, dtype=np.float64)
    for _ in range(Nt):
        for _ in range(M):
            dW = sqh * rng.standard_normal(num_paths)
            b = s0 * np.sqrt(1.0 + X * X)
            # Milstein: b*b' = s0^2 * X
            X = X + (c - gamma * X) * h + b * dW + 0.5 * s0 * s0 * X * (dW * dW - h)

    mean = float(np.mean(X))
    var = float(np.var(X, ddof=1))
    return {
        "terminal_paths": X,
        "empirical_mean": mean,
        "empirical_variance": var,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
