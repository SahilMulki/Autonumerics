import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    # Exact solution: with Y = tan(X), Ito's formula gives
    #   dY = (a + b^2) sin(X)cos(X) dt + b dW,  a = -0.01, b = 0.1  ->  a + b^2 = 0
    # so Y = tan(X0) + 0.1 W_t and X_t = arctan(tan(1) + 0.1 W_t).
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    if dW is None:
        dt = T / Nt
        dW = rng.standard_normal((num_paths, Nt)) * np.sqrt(dt)
    dW = np.asarray(dW, dtype=float)
    num_paths, Nt = dW.shape
    dt = T / Nt

    x0 = 1.0
    b = 0.1
    W = np.cumsum(dW, axis=1)
    X = np.arctan(np.tan(x0) + b * W)

    terminal = X[:, -1].copy()

    n_save = 25
    path_values = np.empty((num_paths, n_save))
    t_grid = np.arange(1, Nt + 1) * dt
    for k in range(n_save):
        tk = (k + 1) * T / n_save
        idx = int(round(tk / dt)) - 1
        idx = min(max(idx, -1), Nt - 1)
        if idx < 0:
            path_values[:, k] = x0
        elif abs(t_grid[idx] - tk) < 1e-9 * max(1.0, T):
            path_values[:, k] = X[:, idx]
        else:
            # interpolate Brownian path linearly, then apply exact map
            Wfull = np.concatenate([np.zeros((num_paths, 1)), W], axis=1)
            tfull = np.concatenate([[0.0], t_grid])
            j = np.searchsorted(tfull, tk) - 1
            j = min(max(j, 0), Nt - 1)
            w = (tk - tfull[j]) / (tfull[j + 1] - tfull[j])
            Wt = (1 - w) * Wfull[:, j] + w * Wfull[:, j + 1]
            path_values[:, k] = np.arctan(np.tan(x0) + b * Wt)

    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if num_paths > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    out = solve_sde(1000, 0.0016, 1.0, 42,
                    dW=np.random.default_rng(0).standard_normal((1000, 625)) * np.sqrt(0.0016))
    print(out["empirical_mean"], out["empirical_variance"])
