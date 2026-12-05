import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L = 12.5
    K = 2.0
    sigma = 1.0

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    h = T / Nt

    x = np.zeros(num_paths, dtype=np.float64)

    for _ in range(Nt):
        f = -L * (x ** 3 + x - K)

        # Predictor: exponential Euler with Jacobian at the current state
        a0 = -L * (3.0 * x * x + 1.0)
        xp = x + np.expm1(a0 * h) / a0 * f

        # Linearisation rate evaluated at the midpoint of x and its predictor
        xm = 0.5 * (x + xp)
        a = -L * (3.0 * xm * xm + 1.0)

        # Exact solution of the locally linearised (OU-type) SDE over one step
        drift_part = np.expm1(a * h) / a * f
        noise_sd = sigma * np.sqrt(np.expm1(2.0 * a * h) / (2.0 * a))

        z = rng.standard_normal(num_paths)
        x = x + drift_part + noise_sd * z

    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"])
