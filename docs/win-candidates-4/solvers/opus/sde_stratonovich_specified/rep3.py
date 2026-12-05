import numpy as np


def _drift_y(y, s0, gamma, c):
    # Lamperti variable Y = asinh(X)/s0; under Stratonovich calculus the ordinary
    # chain rule applies, giving dY = (c - gamma*X)/(s0*sqrt(1+X^2)) dt + dW,
    # with X = sinh(s0*Y), sqrt(1+X^2) = cosh(s0*Y). Additive noise => Ito = Strat.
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

    # internal substeps for accuracy (outer grid of Nt steps is respected)
    M = 10
    h = dt / M
    sqh = np.sqrt(h)

    y = np.full(num_paths, np.arcsinh(x0) / s0, dtype=float)

    for _ in range(Nt):
        for _ in range(M):
            dW = rng.standard_normal(num_paths) * sqh
            f0 = _drift_y(y, s0, gamma, c)
            yp = y + f0 * h + dW
            f1 = _drift_y(yp, s0, gamma, c)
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
