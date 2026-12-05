import math

import numpy as np


def _drift(x, L=10.0, c=5.0, eps=0.2):
    return c - L * x / (eps + np.abs(x))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L, c, eps, sigma = 10.0, 5.0, 0.2, 0.3
    rng = np.random.default_rng(seed)

    Nt = max(1, round(T / dt))
    dt = T / Nt

    # The drift's Jacobian reaches -L/eps = -50 near the origin, so plain
    # Euler at dt = 0.04 would be unstable and biased. Each outer step is
    # split into M substeps (h <= 0.002, so h*|f'| <= 0.1), and each substep
    # uses the stochastic Heun scheme, which has weak order 2 for additive
    # noise.
    h_target = 0.002
    M = max(1, int(math.ceil(dt / h_target)))
    h = dt / M
    sq = math.sqrt(h)

    x = np.zeros(num_paths, dtype=np.float64)
    for _ in range(Nt):
        for _ in range(M):
            dW = sigma * sq * rng.standard_normal(num_paths)
            f0 = _drift(x, L, c, eps)
            xp = x + f0 * h + dW
            f1 = _drift(xp, L, c, eps)
            x = x + 0.5 * (f0 + f1) * h + dW

    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
