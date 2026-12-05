import numpy as np


def _drift(y, s0, gamma, c):
    # Lamperti variable Y = asinh(X)/s0; Stratonovich chain rule is ordinary:
    # dY = (c - gamma*X) / (s0*sqrt(1+X^2)) dt + dW,  X = sinh(s0*Y)
    z = s0 * y
    return (c - gamma * np.sinh(z)) / (s0 * np.cosh(z))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    s0 = 0.9
    gamma = 2.4
    c = 1.4
    x0 = 0.0

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal substeps of the additive-noise (Lamperti) equation for accuracy
    M = 10
    h = dt / M
    sqh = np.sqrt(h)

    y = np.full(num_paths, np.arcsinh(x0) / s0, dtype=np.float64)

    for _ in range(Nt):
        for _ in range(M):
            dW = sqh * rng.standard_normal(num_paths)
            f0 = _drift(y, s0, gamma, c)
            ypred = y + f0 * h + dW
            f1 = _drift(ypred, s0, gamma, c)
            y = y + 0.5 * (f0 + f1) * h + dW

    x = np.sinh(s0 * y)

    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
