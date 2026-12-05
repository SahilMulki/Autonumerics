import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    s0 = 1.0
    gamma = 2.0
    c = 1.2

    rng = np.random.default_rng(seed)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Lamperti transform Y = asinh(X / 1) gives unit (additive) noise:
    # dY = [ c/cosh(Y) - (gamma + 0.5*s0^2) * tanh(Y) ] dt + s0 dW
    # Then X = sinh(Y).
    kappa = gamma + 0.5 * s0 * s0

    def drift(y):
        return c / np.cosh(y) - kappa * np.tanh(y)

    M = 5  # substeps per outer step
    h = dt / M
    sqh = np.sqrt(h)

    y = np.zeros(num_paths, dtype=np.float64)  # X(0)=0 -> Y(0)=0

    for _ in range(Nt):
        for _ in range(M):
            dw = s0 * sqh * rng.standard_normal(num_paths)
            f0 = drift(y)
            y_pred = y + f0 * h + dw
            f1 = drift(y_pred)
            y = y + 0.5 * (f0 + f1) * h + dw

    x = np.sinh(y)

    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(res["empirical_mean"], res["empirical_variance"])
