import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    s0 = 0.9
    gamma = 2.4
    c = 1.4

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal refinement of each outer step for weak accuracy.
    M = 8
    h = dt / M
    sqh = np.sqrt(h)

    # Ito form of the Stratonovich SDE:
    # drift_Ito = c - gamma X + 0.5 * b b' = c - (gamma - 0.5 s0^2) X
    a = gamma - 0.5 * s0 ** 2

    X = np.zeros(num_paths, dtype=np.float64)
    for _ in range(Nt):
        for _ in range(M):
            dW = rng.standard_normal(num_paths) * sqh
            b = s0 * np.sqrt(1.0 + X * X)
            # Milstein correction: 0.5 * b * b' * (dW^2 - h), b b' = s0^2 X
            X = (X + (c - a * X) * h + b * dW
                 + 0.5 * s0 ** 2 * X * (dW * dW - h))

    mean = float(np.mean(X))
    var = float(np.var(X, ddof=1))
    return {
        "terminal_paths": X,
        "empirical_mean": mean,
        "empirical_variance": var,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"])
