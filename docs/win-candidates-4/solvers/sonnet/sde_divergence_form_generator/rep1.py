import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa = 5.0
    w = 0.4
    gamma = 1.0
    c = 0.6
    x0 = -1.2

    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal substeps per outer step, for accuracy (outer loop uses the given dt)
    M = 16
    h = dt / M
    sqh = np.sqrt(h)

    rng = np.random.default_rng(seed)
    x = np.full(num_paths, x0, dtype=np.float64)

    # Ito form: dX = (c - gamma X + D'/2) dt + sqrt(D) dW
    for _ in range(Nt):
        for _ in range(M):
            z = np.clip(-x / w, -700.0, 700.0)
            s = 1.0 / (1.0 + np.exp(z))
            D = 1.0 + kappa * s
            Dp = kappa * s * (1.0 - s) / w
            drift = c - gamma * x + 0.5 * Dp
            dW = sqh * rng.standard_normal(num_paths)
            # Euler-Maruyama plus Milstein correction: 0.5*sigma*sigma' = D'/4
            x = x + drift * h + np.sqrt(D) * dW + 0.25 * Dp * (dW * dW - h)

    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
