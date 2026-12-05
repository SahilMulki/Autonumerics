import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    alpha = 0.1
    beta = 0.05
    x0 = 1.0
    T = float(T)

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
        num_paths = dW.shape[0]

    # Exact solution: X(t) = (1+t)^{-1/2} * (x0 + beta*t + alpha*beta*W_t)
    W = np.concatenate([np.zeros((num_paths, 1)), np.cumsum(dW, axis=1)], axis=1)
    t_grid = np.linspace(0.0, T, Nt + 1)
    X = (x0 + beta * t_grid[None, :] + alpha * beta * W) / np.sqrt(1.0 + t_grid[None, :])

    terminal = X[:, -1].copy()

    n_save = 25
    save_times = T * np.arange(1, n_save + 1) / n_save
    path_values = np.empty((num_paths, n_save))
    for k, ts in enumerate(save_times):
        pos = ts / dt
        i0 = int(np.floor(pos + 1e-9))
        if i0 >= Nt:
            path_values[:, k] = X[:, Nt]
            continue
        frac = pos - i0
        if abs(frac) < 1e-9:
            path_values[:, k] = X[:, i0]
        else:
            Wt = W[:, i0] + frac * (W[:, i0 + 1] - W[:, i0])
            path_values[:, k] = (x0 + beta * ts + alpha * beta * Wt) / np.sqrt(1.0 + ts)

    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if num_paths > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=1000, dt=0.0016, T=1, seed=42,
                    dW=np.random.default_rng(0).standard_normal((1000, 625)) * np.sqrt(0.0016))
    print(res["empirical_mean"], res["empirical_variance"])
