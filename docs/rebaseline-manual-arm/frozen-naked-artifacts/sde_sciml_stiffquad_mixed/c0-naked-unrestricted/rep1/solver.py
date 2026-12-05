import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    alpha = 5000.0
    beta = 70.0
    x0 = 0.5

    rng = np.random.default_rng(seed)

    if dW is None:
        Nt = max(1, int(round(T / dt)))
        dt = T / Nt
        dW = rng.standard_normal((num_paths, Nt)) * np.sqrt(dt)
    else:
        dW = np.asarray(dW, dtype=float)
        if dW.ndim == 1:
            dW = dW.reshape(1, -1)
        Nt = dW.shape[1]
        dt = T / Nt

    n = dW.shape[0]

    # Lamperti transform: Y = artanh(X) satisfies dY = -alpha dt + beta dW exactly.
    W = np.cumsum(dW, axis=1)                       # W at t_1..t_Nt
    t = dt * np.arange(1, Nt + 1)
    Y = np.arctanh(x0) - alpha * t[None, :] + beta * W
    X = np.tanh(Y)

    terminal = X[:, -1].copy()

    # Saved history at T/25, 2T/25, ..., T
    n_save = 25
    save_times = T * np.arange(1, n_save + 1) / n_save
    W_full = np.concatenate([np.zeros((n, 1)), W], axis=1)  # W at t_0..t_Nt
    grid = dt * np.arange(0, Nt + 1)
    path_values = np.empty((n, n_save))
    for k, ts in enumerate(save_times):
        pos = ts / dt
        i = int(round(pos))
        if abs(pos - i) < 1e-9:
            i = min(max(i, 0), Nt)
            Ws = W_full[:, i]
        else:
            # Brownian path only known at grid points: linear interpolation
            i0 = min(int(np.floor(pos)), Nt - 1)
            w = (ts - grid[i0]) / dt
            Ws = (1.0 - w) * W_full[:, i0] + w * W_full[:, i0 + 1]
        path_values[:, k] = np.tanh(np.arctanh(x0) - alpha * ts + beta * Ws)

    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if n > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=1000, dt=1e-06, T=0.0001, seed=42,
                    dW=np.random.default_rng(0).standard_normal((1000, 100)) * np.sqrt(1e-6))
    print(res["empirical_mean"], res["empirical_variance"])
