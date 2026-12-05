import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L = 50.0
    K = 2.0
    sigma = 1.0

    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal substepping with the trapezoidal (theta = 1/2) drift-implicit scheme.
    # theta=1/2 reproduces the exact stationary variance for linearised (OU) dynamics,
    # and substeps keep L*K*h small so the nonlinear bias is negligible.
    n_sub = 40
    h = dt / n_sub
    sq = sigma * np.sqrt(h)
    a = 0.5 * h * L

    rng = np.random.default_rng(seed)
    x = np.zeros(num_paths)

    for _ in range(Nt):
        for _ in range(n_sub):
            dW = rng.standard_normal(num_paths) * sq
            ex0 = np.exp(x)
            # Solve y + a*e^y = c
            c = x - a * (ex0 - K) + a * K + dW
            y = c.copy()  # G(c) > 0 and G convex increasing -> monotone Newton convergence
            for _ in range(5):
                ey = np.exp(y)
                y -= (y + a * ey - c) / (1.0 + a * ey)
            x = y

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
