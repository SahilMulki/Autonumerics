import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L = 50.0
    K = 2.0
    sigma = 1.0

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal substepping with a local-linearization (exponential) scheme:
    # the drift is linearized about the current state, and the resulting
    # linear SDE is integrated exactly over each substep. This keeps OU-type
    # stationary variance exact and handles the stiff relaxation (rate ~100).
    n_sub = 40
    h = dt / n_sub

    x = np.zeros(num_paths, dtype=np.float64)
    for _ in range(Nt):
        for _ in range(n_sub):
            ex = np.exp(x)
            f = -L * (ex - K)
            J = -L * ex  # always < 0
            Jh = J * h
            phi1 = np.expm1(Jh) / J
            var = np.expm1(2.0 * Jh) / (2.0 * J)
            xi = rng.standard_normal(num_paths)
            x = x + phi1 * f + sigma * np.sqrt(var) * xi

    mean = float(np.mean(x))
    variance = float(np.var(x, ddof=1))
    return {
        "terminal_paths": x,
        "empirical_mean": mean,
        "empirical_variance": variance,
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(res["empirical_mean"], res["empirical_variance"])
