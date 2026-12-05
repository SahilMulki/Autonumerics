import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    s0 = 0.9
    gamma = 2.4
    c = 1.4

    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Lamperti transform Y = asinh(X): Stratonovich SDE becomes additive-noise
    # dY = (c - gamma*sinh Y)/cosh Y dt + s0 dW  (Ito == Stratonovich here).
    sub = 5
    h = dt / sub
    sq = np.sqrt(h)

    def a(y):
        return c / np.cosh(y) - gamma * np.tanh(y)

    Y = np.zeros(num_paths, dtype=np.float64)
    for _ in range(Nt * sub):
        dW = s0 * sq * rng.standard_normal(num_paths)
        a0 = a(Y)
        Ys = Y + a0 * h + dW
        Y = Y + 0.5 * (a0 + a(Ys)) * h + dW

    X = np.sinh(Y)
    return {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"])
