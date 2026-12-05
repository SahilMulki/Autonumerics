import numpy as np

L, K, SIGMA, X0 = 12.5, 2.0, 1.0, 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    """Tamed Euler: the standard fix for a superlinear drift. Stable, biased."""
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt)); dt = T / Nt
    x = np.full(num_paths, X0)
    for _ in range(Nt):
        z = rng.standard_normal(num_paths)
        b = -L * (x ** 3 + x - K)
        x = x + b * dt / (1.0 + dt * np.abs(b)) + SIGMA * np.sqrt(dt) * z
    return {"terminal_paths": x, "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1)),
            "num_paths": num_paths, "dt": dt, "T": T}
