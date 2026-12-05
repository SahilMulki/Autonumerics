import numpy as np

KAPPA, W, GAMMA, C = 4.0, 0.45, 1.0, 0.8
L = lambda z: 0.5 * (1.0 + np.tanh(-0.5 * z / W))
D = lambda z: 1.0 + KAPPA * L(z)
DP = lambda z: -(KAPPA / W) * L(z) * (1.0 - L(z))

def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    nt = max(1, int(round(T / dt)))
    h = T / nt
    x = np.full(num_paths, 1.2, dtype=float)
    b = lambda z: 0.5 * DP(z) + C - GAMMA * z
    s = lambda z: np.sqrt(D(z))
    for _ in range(nt):
        dW = np.sqrt(h) * rng.standard_normal(num_paths)
        xp = x + b(x) * h + s(x) * dW
        x = x + 0.5 * (b(x) + b(xp)) * h + 0.5 * (s(x) + s(xp)) * dW
    return {"terminal_paths": x,
            "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1))}
