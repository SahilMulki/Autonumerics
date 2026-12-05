import numpy as np

KAPPA = 5.0
W = 0.4
GAMMA = 1.0
C = 0.6
X0 = -1.2


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _drift_diff(x):
    s = _sigmoid(x / W)
    D = 1.0 + KAPPA * s
    dD = KAPPA * s * (1.0 - s) / W
    # (1/2)(D f')' = (1/2) D f'' + (1/2) D' f'
    mu = C - GAMMA * x + 0.5 * dD
    sig = np.sqrt(D)
    return mu, sig


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    M = 10  # internal substeps per outer step to control weak bias
    h = dt / M
    sqh = np.sqrt(h)
    x = np.full(num_paths, X0, dtype=np.float64)
    for _ in range(Nt):
        for _ in range(M):
            mu, sig = _drift_diff(x)
            x = x + mu * h + sig * sqh * rng.standard_normal(num_paths)
    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"])
