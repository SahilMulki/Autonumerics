import numpy as np

L, C, EPS, SIGMA, X0 = 10.0, 5.0, 0.2, 0.3, 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    """Plain Euler-Maruyama. The drift is bounded, so this is stable -- and wrong."""
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt)); dt = T / Nt
    x = np.full(num_paths, X0)
    for _ in range(Nt):
        z = rng.standard_normal(num_paths)
        x = x + (C - L * x / (EPS + np.abs(x))) * dt + SIGMA * np.sqrt(dt) * z
    return {"terminal_paths": x, "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1)),
            "num_paths": num_paths, "dt": dt, "T": T}
