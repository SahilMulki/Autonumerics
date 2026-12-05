import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    s0 = 1.0
    gamma = 2.0
    c = 1.2

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Exponential (linear-drift-exact) Euler scheme: keeps the mean exact,
    # and the second-moment recursion closely matches the exact decay.
    a = np.exp(-gamma * dt)
    b = (c / gamma) * (1.0 - a)
    sd = np.sqrt((1.0 - a * a) / (2.0 * gamma))

    X = np.zeros(num_paths, dtype=float)
    for _ in range(Nt):
        Z = rng.standard_normal(num_paths)
        X = a * X + b + s0 * np.sqrt(1.0 + X * X) * sd * Z

    return {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
