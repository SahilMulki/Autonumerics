import numpy as np

S0, GAMMA, C = 1.0, 2.0, 1.2

def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    nt = max(1, int(round(T / dt)))
    h = T / nt
    x = np.full(num_paths, 0.0, dtype=float)
    b = lambda z: C - GAMMA * z
    s = lambda z: S0 * np.sqrt(1.0 + z ** 2)
    for _ in range(nt):
        dW = np.sqrt(h) * rng.standard_normal(num_paths)
        xp = x + b(x) * h + s(x) * dW
        x = x + 0.5 * (b(x) + b(xp)) * h + 0.5 * (s(x) + s(xp)) * dW
    return {"terminal_paths": x,
            "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1))}
