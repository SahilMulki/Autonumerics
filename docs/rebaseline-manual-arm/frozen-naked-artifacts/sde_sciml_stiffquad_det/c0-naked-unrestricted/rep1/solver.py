import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    alpha = 500.0
    beta = 1.0
    x0 = 0.5

    rng = np.random.default_rng(seed)

    Nt = max(1, round(T / dt))
    if dW is None:
        dt = T / Nt
        dW = rng.standard_normal((num_paths, Nt)) * np.sqrt(dt)
    else:
        dW = np.asarray(dW, dtype=float)
        Nt = dW.shape[1]
        num_paths = dW.shape[0]
    dt = T / Nt

    # Exact solution: X = tanh(Y), dY = -alpha dt + beta dW
    y0 = np.arctanh(x0)
    W = np.cumsum(dW, axis=1)
    t = dt * np.arange(1, Nt + 1)
    Y = y0 - alpha * t[None, :] + beta * W
    X = np.tanh(Y)

    terminal = X[:, -1].copy()

    n_save = 25
    path_values = np.empty((num_paths, n_save))
    W_full = np.concatenate([np.zeros((num_paths, 1)), W], axis=1)
    for k in range(n_save):
        tk = (k + 1) * T / n_save
        pos = tk / dt
        i = int(round(pos))
        if abs(pos - i) < 1e-9 and 0 <= i <= Nt:
            Wk = W_full[:, i]
        else:
            # linear interpolation of Brownian path if not on grid
            i0 = int(np.floor(pos))
            i0 = min(max(i0, 0), Nt - 1)
            frac = pos - i0
            Wk = W_full[:, i0] + frac * (W_full[:, i0 + 1] - W_full[:, i0])
        path_values[:, k] = np.tanh(y0 - alpha * tk + beta * Wk)

    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if num_paths > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    dW = rng.standard_normal((1000, 100)) * np.sqrt(1e-5)
    out = solve_sde(1000, 1e-5, 0.001, 42, dW=dW)
    print(out["empirical_mean"], out["empirical_variance"])
