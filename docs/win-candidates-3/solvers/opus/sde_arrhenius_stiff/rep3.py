import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L = 50.0
    K = 2.0
    sigma = 1.0
    x0 = 0.0

    rng = np.random.default_rng(seed)

    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal substepping: stiffness L*K = 100; the trapezoidal (theta=1/2)
    # drift-implicit scheme reproduces the exact stationary variance in the
    # linearised (OU) regime and has O(h^2) bias otherwise.
    nsub = max(1, int(np.ceil(dt / 8e-4)))
    h = dt / nsub
    sqh = np.sqrt(h)
    half_hL = 0.5 * h * L

    def f(x):
        return -L * (np.exp(x) - K)

    X = np.full(num_paths, x0, dtype=np.float64)

    for _ in range(Nt):
        for _ in range(nsub):
            dW = sqh * rng.standard_normal(num_paths)
            fx = f(X)
            rhs = X + 0.5 * h * fx + sigma * dW
            # Initial guess: explicit Euler predictor (safe for lambda*h ~ 0.08)
            Y = X + h * fx + sigma * dW
            # Newton on g(Y) = Y - rhs - (h/2) f(Y) = Y - rhs + half_hL*(e^Y - K)
            for _ in range(4):
                eY = np.exp(Y)
                g = Y - rhs + half_hL * (eY - K)
                gp = 1.0 + half_hL * eY
                Y = Y - g / gp
            X = Y

    mean = float(np.mean(X))
    var = float(np.var(X, ddof=1))
    return {
        "terminal_paths": X,
        "empirical_mean": mean,
        "empirical_variance": var,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
