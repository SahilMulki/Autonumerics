import numpy as np


def _coeffs(x, kappa, w, gamma, c):
    z = np.clip(x / w, -60.0, 60.0)
    s = 1.0 / (1.0 + np.exp(z))
    D = 1.0 + kappa * s
    Dp = -(kappa / w) * s * (1.0 - s)
    drift = -(gamma * x - c) + 0.5 * Dp
    return drift, np.sqrt(D)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa, w, gamma, c = 4.0, 0.45, 1.0, 0.8
    x0 = 1.2
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    M = 8  # internal substeps per outer step for weak accuracy
    h = dt / M
    sh = np.sqrt(h)
    x = np.full(num_paths, x0, dtype=float)
    for _ in range(Nt):
        for _ in range(M):
            b, sig = _coeffs(x, kappa, w, gamma, c)
            x = x + b * h + sig * sh * rng.standard_normal(num_paths)
    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"])
