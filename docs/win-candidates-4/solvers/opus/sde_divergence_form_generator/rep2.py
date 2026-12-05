import numpy as np


def _coeffs(x, kappa, w, gamma, c):
    # s = logistic(x / w), computed stably via tanh
    s = 0.5 * (1.0 + np.tanh(x / (2.0 * w)))
    D = 1.0 + kappa * s
    Dp = kappa * s * (1.0 - s) / w
    # Divergence-form generator: (1/2)(D f')' + b f' = (1/2) D f'' + (b + D'/2) f'
    drift = (c - gamma * x) + 0.5 * Dp
    sigma = np.sqrt(D)
    # sigma * sigma' = D'/2
    ssp = 0.5 * Dp
    return drift, sigma, ssp


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa, w, gamma, c = 5.0, 0.4, 1.0, 0.6
    x0 = -1.2

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal substeps within each outer step for weak accuracy
    M = 10
    h = dt / M
    sqh = np.sqrt(h)

    x = np.full(num_paths, x0, dtype=np.float64)
    for _ in range(Nt):
        for _ in range(M):
            dW = rng.standard_normal(num_paths) * sqh
            drift, sigma, ssp = _coeffs(x, kappa, w, gamma, c)
            # Milstein step
            x = x + drift * h + sigma * dW + 0.5 * ssp * (dW * dW - h)

    mean = float(np.mean(x))
    var = float(np.var(x, ddof=1))
    return {
        "terminal_paths": x,
        "empirical_mean": mean,
        "empirical_variance": var,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
