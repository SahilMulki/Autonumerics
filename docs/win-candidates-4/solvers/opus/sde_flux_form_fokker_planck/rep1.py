import numpy as np


def _coeffs(x, kappa, w, gamma, c):
    # f(x) = 1/(1+exp(x/w)) = 0.5*(1 - tanh(x/(2w)))
    th = np.tanh(x / (2.0 * w))
    f = 0.5 * (1.0 - th)
    D = 1.0 + kappa * f
    # D'(x) = -(kappa/w) f (1-f) = -(kappa/w) * 0.25 * (1 - th^2)
    Dp = -(kappa / w) * 0.25 * (1.0 - th * th)
    # Flux form -> Ito drift: b = c - gamma x + 0.5 D'(x), sigma^2 = D
    b = c - gamma * x + 0.5 * Dp
    sig = np.sqrt(D)
    return b, sig


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa, w, gamma, c = 4.0, 0.45, 1.0, 0.8
    x0 = 1.2

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal substeps within each outer step for weak accuracy
    M = 10
    h = dt / M
    sqh = np.sqrt(h)

    x = np.full(num_paths, x0, dtype=np.float64)
    for _ in range(Nt):
        for _ in range(M):
            b, sig = _coeffs(x, kappa, w, gamma, c)
            x = x + b * h + sig * sqh * rng.standard_normal(num_paths)

    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
