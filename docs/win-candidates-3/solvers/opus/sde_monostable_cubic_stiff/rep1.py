import math
import numpy as np

L_COEF = 12.5
K_COEF = 2.0
SIGMA = 1.0


def _drift(x):
    return -L_COEF * (x * x * x + x - K_COEF)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal substepping of each macro step (stiffness: linear rate 50).
    h_target = 0.002
    M = max(1, int(math.ceil(dt / h_target - 1e-12)))
    h = dt / M
    sqh = math.sqrt(h)
    c = 0.5 * h * L_COEF  # trapezoidal (theta = 1/2) drift weight

    x = np.zeros(num_paths, dtype=np.float64)

    for _ in range(Nt):
        for _ in range(M):
            dW = rng.standard_normal(num_paths) * sqh
            # Trapezoidal drift-implicit step:
            # y + c*(y^3 + y - K) = x - c*(x^3 + x - K) + sigma*dW
            rhs = x + 0.5 * h * _drift(x) + SIGMA * dW + c * K_COEF
            y = x.copy()
            for _ in range(5):
                y2 = y * y
                f = y + c * (y2 * y + y) - rhs
                fp = 1.0 + c * (3.0 * y2 + 1.0)
                y = y - f / fp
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
