import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    s0 = 0.9
    gamma = 2.4
    c = 1.4

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Sub-stepping inside each outer step for accuracy
    M = 8
    h = dt / M
    sq = np.sqrt(h)

    rng = np.random.default_rng(seed)
    X = np.zeros(num_paths, dtype=np.float64)

    # Stratonovich -> Ito: extra drift 0.5 * b * b' = 0.5 * s0^2 * X
    lam = gamma - 0.5 * s0 * s0

    for _ in range(Nt):
        for _ in range(M):
            dW = rng.standard_normal(num_paths) * sq
            b = s0 * np.sqrt(1.0 + X * X)
            drift = c - lam * X
            # Milstein for the Ito form: 0.5 * b * b' * (dW^2 - h), b*b' = s0^2 * X
            X = X + drift * h + b * dW + 0.5 * s0 * s0 * X * (dW * dW - h)

    return {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"])
