import numpy as np


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa, w, gamma, c = 5.0, 0.4, 1.0, 0.6
    x0 = -1.2

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Divergence-form generator => Ito SDE:
    # dX = (c - gamma X + D'(X)/2) dt + sqrt(D(X)) dW
    M = 25  # substeps per output step for weak accuracy of the sharp drift/diffusion
    h = dt / M
    sqh = np.sqrt(h)

    X = np.full(num_paths, x0, dtype=np.float64)
    for _ in range(Nt):
        for _ in range(M):
            s = _sigmoid(X / w)
            D = 1.0 + kappa * s
            Dp = kappa * s * (1.0 - s) / w
            sig = np.sqrt(D)
            dW = rng.standard_normal(num_paths) * sqh
            # Milstein: sigma*sigma' = D'/2
            X = (X + (c - gamma * X + 0.5 * Dp) * h + sig * dW
                 + 0.25 * Dp * (dW * dW - h))

    return {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"])
