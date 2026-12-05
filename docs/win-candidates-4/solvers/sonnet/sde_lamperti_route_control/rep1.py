import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    s0 = 1.0
    gamma = 2.0
    c = 1.2

    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    sqdt = np.sqrt(dt)

    # Lamperti transform: Y = asinh(X), with additive noise s0 dW.
    # dY = [ (c - gamma sinh Y)/cosh Y - 0.5 s0^2 tanh Y ] dt + s0 dW
    def drift(y):
        return (c - gamma * np.sinh(y)) / np.cosh(y) - 0.5 * s0 ** 2 * np.tanh(y)

    y = np.zeros(num_paths, dtype=np.float64)  # X(0)=0 -> Y(0)=0
    for _ in range(Nt):
        dW = sqdt * rng.standard_normal(num_paths)
        a0 = drift(y)
        y_pred = y + a0 * dt + s0 * dW
        a1 = drift(y_pred)
        y = y + 0.5 * (a0 + a1) * dt + s0 * dW

    x = np.sinh(y)
    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
