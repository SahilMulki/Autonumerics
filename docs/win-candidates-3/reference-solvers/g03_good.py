import numpy as np

L, C, EPS, SIGMA, X0 = 10.0, 5.0, 0.2, 0.3, 0.0


def _ou(a, h):
    ah = a * h
    safe = np.where(a == 0.0, 1.0, a)
    f1 = np.where(np.abs(ah) < 1e-10, h, (1.0 - np.exp(-ah)) / safe)
    g = np.where(np.abs(ah) < 1e-10, h, (1.0 - np.exp(-2.0 * ah)) / (2.0 * safe))
    return f1, np.sqrt(np.maximum(g, 0.0))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt)); dt = T / Nt
    x = np.full(num_paths, X0)
    for _ in range(Nt):
        z = rng.standard_normal(num_paths)
        b = C - L * x / (EPS + np.abs(x))
        a = L * EPS / (EPS + np.abs(x)) ** 2
        f1, g = _ou(a, dt)
        x = x + b * f1 + SIGMA * g * z
    return {"terminal_paths": x, "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1)),
            "num_paths": num_paths, "dt": dt, "T": T}
