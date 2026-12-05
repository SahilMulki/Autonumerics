import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa = 4.0
    w = 0.45
    gamma = 1.0
    c = 0.8
    x0 = 1.2

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Internal substeps for accuracy (outer loop uses the given dt).
    M = 12
    h = dt / M
    sqh = np.sqrt(h)

    rng = np.random.default_rng(seed)
    x = np.full(num_paths, x0, dtype=np.float64)

    # Ito form of the flux-form Fokker-Planck equation:
    # dp/dt = d/dx[(gamma x - c) p] + 1/2 d/dx[D p_x]
    #       = -d/dx[a p] + 1/2 d^2/dx^2 [D p],
    # with a = c - gamma x + D'/2, sigma^2 = D.
    for _ in range(Nt):
        for _ in range(M):
            z = np.clip(x / w, -60.0, 60.0)
            s = 1.0 / (1.0 + np.exp(z))
            D = 1.0 + kappa * s
            dD = -(kappa / w) * s * (1.0 - s)
            a = c - gamma * x + 0.5 * dD
            xi = rng.standard_normal(num_paths)
            x = x + a * h + np.sqrt(D) * sqh * xi

    mean = float(np.mean(x))
    var = float(np.var(x, ddof=1))
    return {
        "terminal_paths": x,
        "empirical_mean": mean,
        "empirical_variance": var,
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(res["empirical_mean"], res["empirical_variance"])
