import numpy as np


def _drift(x, L, c, eps):
    return c - L * x / (eps + np.abs(x))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L, c, eps, sigma = 10.0, 5.0, 0.2, 0.3

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # The drift's stiffness reaches L/eps = 50 near the origin and about 12.5 at the
    # equilibrium. Each step of the given dt is split into substeps so that
    # stiffness * h stays small. Each substep uses stochastic Heun, which is weak order 2
    # for additive noise. The Brownian increments are refined consistently.
    h_target = 0.002
    M = max(1, int(np.ceil(dt / h_target)))
    h = dt / M
    sq = np.sqrt(h)

    x = np.zeros(num_paths, dtype=np.float64)
    for _ in range(Nt):
        for _ in range(M):
            dW = sq * rng.standard_normal(num_paths)
            noise = sigma * dW
            f0 = _drift(x, L, c, eps)
            xp = x + f0 * h + noise
            f1 = _drift(xp, L, c, eps)
            x = x + 0.5 * (f0 + f1) * h + noise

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
