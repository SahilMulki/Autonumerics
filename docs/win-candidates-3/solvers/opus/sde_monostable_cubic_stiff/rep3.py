import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L = 12.5
    K = 2.0
    sigma = 1.0

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Substep each macro step: the linearised stiffness is L*(3x^2+1) = 50,
    # so 50*dt = 2. Inside each step, use the trapezoidal (Crank-Nicolson)
    # drift rule. For a linear OU process it gives the exact stationary
    # variance, and it stays stable. Solve the implicit stage with Newton.
    n_sub = 20
    h = dt / n_sub
    sqh = np.sqrt(h)
    c = 0.5 * h * L

    def f(x):
        return -L * (x * x * x + x - K)

    X = np.zeros(num_paths, dtype=np.float64)

    for _ in range(Nt):
        for _ in range(n_sub):
            dW = rng.standard_normal(num_paths) * sqh
            fx = f(X)
            R = X + 0.5 * h * fx + sigma * dW
            # Predictor: explicit Euler
            Y = X + h * fx + sigma * dW
            # Newton on g(Y) = Y + c*(Y^3 + Y - K) - R  (strictly increasing)
            for _ in range(4):
                Y2 = Y * Y
                g = Y + c * (Y2 * Y + Y - K) - R
                gp = 1.0 + c * (3.0 * Y2 + 1.0)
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
