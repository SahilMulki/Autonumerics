import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L = 12.5
    K = 2.0
    sigma = 1.0

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal substeps of the trapezoidal (Crank-Nicolson) drift-implicit scheme.
    # The trapezoidal rule reproduces the exact stationary variance for linear OU,
    # and with h*lambda ~ 0.1 the nonlinear corrections are negligible.
    nsub = 20
    h = dt / nsub
    sqh = np.sqrt(h)
    half = 0.5 * h * L

    x = np.zeros(num_paths)
    for _ in range(Nt):
        for _ in range(nsub):
            dW = sqh * rng.standard_normal(num_paths)
            fx = -(x * x * x + x - K)
            rhs = x + half * fx + sigma * dW
            # Solve y + half*(y^3 + y - K) = rhs  (strictly monotone in y)
            y = x + sigma * dW
            for _ in range(6):
                g = y + half * (y * y * y + y - K) - rhs
                gp = 1.0 + half * (3.0 * y * y + 1.0)
                y = y - g / gp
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
