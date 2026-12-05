import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa = 4.0
    w = 0.45
    gamma = 1.0
    c = 0.8
    x0 = 1.2

    rng = np.random.default_rng(seed)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Sub-stepping inside each outer step for accuracy (outer grid is the given dt).
    M = 10
    h = dt / M
    sqh = np.sqrt(h)

    x = np.full(num_paths, x0, dtype=np.float64)

    # Ito form: dX = (c - gamma X + D'(X)/2) dt + sqrt(D(X)) dW
    # (from the flux form: (1/2)(D p_x)_x = (1/2)(D p)_xx - (1/2)(D' p)_x)
    for _ in range(Nt):
        for _m in range(M):
            u = np.clip(x / w, -50.0, 50.0)
            s = 1.0 / (1.0 + np.exp(u))
            D = 1.0 + kappa * s
            Dp = -(kappa / w) * s * (1.0 - s)
            drift = c - gamma * x + 0.5 * Dp
            dW = rng.standard_normal(num_paths) * sqh
            # Milstein: sigma*sigma' = D'/2
            x = x + drift * h + np.sqrt(D) * dW + 0.25 * Dp * (dW * dW - h)

    mean = float(np.mean(x))
    var = float(np.var(x, ddof=1)) if num_paths > 1 else 0.0

    return {
        "terminal_paths": x,
        "empirical_mean": mean,
        "empirical_variance": var,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=20000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"])
