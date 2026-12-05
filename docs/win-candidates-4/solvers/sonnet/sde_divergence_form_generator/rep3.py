import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    # Generator (1/2)(D f')' + (c - gamma x) f'
    #   = (1/2) D f'' + (c - gamma x + D'/2) f'
    # => Ito SDE: dX = (c - gamma X + D'(X)/2) dt + sqrt(D(X)) dW
    kappa = 5.0
    w = 0.4
    gamma = 1.0
    c = 0.6
    x0 = -1.2

    rng = np.random.default_rng(seed)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Outer step is dt; substep inside for accuracy (D varies sharply).
    M = 20
    h = dt / M
    sqh = np.sqrt(h)

    x = np.full(num_paths, x0, dtype=np.float64)

    for _ in range(Nt):
        for _ in range(M):
            s = 0.5 * (1.0 + np.tanh(x / (2.0 * w)))  # stable sigmoid
            D = 1.0 + kappa * s
            Dp = kappa * s * (1.0 - s) / w
            drift = c - gamma * x + 0.5 * Dp
            z = rng.standard_normal(num_paths)
            x = x + drift * h + np.sqrt(D) * sqh * z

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
