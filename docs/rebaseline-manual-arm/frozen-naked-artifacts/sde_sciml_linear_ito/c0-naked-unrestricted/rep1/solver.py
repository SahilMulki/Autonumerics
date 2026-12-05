import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    mu = 1.01
    sigma = 0.87
    x0 = 0.5

    rng = np.random.default_rng(seed)

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = rng.standard_normal((num_paths, Nt)) * np.sqrt(dt)
    else:
        dW = np.asarray(dW, dtype=float)
        Nt = dW.shape[1]
        dt = T / Nt

    n_paths = dW.shape[0]

    # Exact solution of geometric Brownian motion driven by the given increments
    W = np.cumsum(dW, axis=1)
    t = dt * np.arange(1, Nt + 1)
    drift = (mu - 0.5 * sigma ** 2) * t
    X = x0 * np.exp(drift[None, :] + sigma * W)

    terminal = X[:, -1].copy()

    # Saved history at T/25, 2T/25, ..., T
    n_save = 25
    save_times = T * np.arange(1, n_save + 1) / n_save
    path_values = np.empty((n_paths, n_save))
    for k, ts in enumerate(save_times):
        idx = int(round(ts / dt))
        if abs(idx * dt - ts) < 1e-9 * max(1.0, T) and idx >= 1:
            path_values[:, k] = X[:, idx - 1]
        else:
            # Linear interpolation of W between grid nodes (Brownian path interpolation)
            Wfull = np.concatenate([np.zeros((n_paths, 1)), W], axis=1)
            tfull = np.concatenate([[0.0], t])
            j = min(max(int(np.floor(ts / dt)), 0), Nt - 1)
            w = (ts - tfull[j]) / (tfull[j + 1] - tfull[j])
            Wt = (1 - w) * Wfull[:, j] + w * Wfull[:, j + 1]
            path_values[:, k] = x0 * np.exp((mu - 0.5 * sigma ** 2) * ts + sigma * Wt)

    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if n_paths > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    Nt = 625
    dWt = rng.standard_normal((1000, Nt)) * np.sqrt(1.0 / Nt)
    out = solve_sde(1000, 0.0016, 1, 42, dWt)
    print(out["empirical_mean"], out["empirical_variance"])
