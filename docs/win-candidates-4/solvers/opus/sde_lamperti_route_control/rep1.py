import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    s0, gamma, c = 1.0, 2.0, 1.2
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    sq = np.sqrt(dt)
    e = np.exp(-gamma * dt)
    shift = c * (1.0 - e) / gamma

    X = np.zeros(num_paths)
    for _ in range(Nt):
        dW = sq * rng.standard_normal(num_paths)
        sig = s0 * np.sqrt(1.0 + X * X)
        # Milstein diffusion term: sigma*sigma' = s0^2 * X
        noise = sig * dW + 0.5 * s0 * s0 * X * (dW * dW - dt)
        # exact flow of the linear drift, plus the noise increment
        X = e * X + shift + noise

    return {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"])
