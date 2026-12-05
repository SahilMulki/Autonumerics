import numpy as np

L, K, SIGMA, X0 = 50.0, 2.0, 1.0, 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    """Split-step: advance the drift by its EXACT flow, then add the full noise.
    u = e^-x obeys u' = L(1 - K u), so the drift flow is closed-form."""
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt)); dt = T / Nt
    x = np.full(num_paths, X0)
    for _ in range(Nt):
        z = rng.standard_normal(num_paths)
        u = np.exp(-x)
        u = 1.0 / K + (u - 1.0 / K) * np.exp(-L * K * dt)
        x = -np.log(u) + SIGMA * np.sqrt(dt) * z
    return {"terminal_paths": x, "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1)),
            "num_paths": num_paths, "dt": dt, "T": T}
