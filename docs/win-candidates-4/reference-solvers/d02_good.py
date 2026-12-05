import numpy as np

S0, GAMMA, C = 0.9, 2.4, 1.4

def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    nt = max(1, int(round(T / dt)))
    h = T / nt
    x = np.full(num_paths, 0.0, dtype=float)
    b = lambda z: C - GAMMA * z + 0.5 * S0 ** 2 * z
    s = lambda z: S0 * np.sqrt(1.0 + z ** 2)
    for _ in range(nt):
        dW = np.sqrt(h) * rng.standard_normal(num_paths)
        x = x + b(x) * h + s(x) * dW
    return {"terminal_paths": x,
            "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1))}
