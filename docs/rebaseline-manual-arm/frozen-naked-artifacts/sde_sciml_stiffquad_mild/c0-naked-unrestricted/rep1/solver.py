import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    alpha = 50.0
    beta = 1.0
    x0 = 0.5

    rng = np.random.default_rng(seed)
    if dW is None:
        Nt = max(1, int(round(T / dt)))
        dt = T / Nt
        dW = rng.standard_normal((num_paths, Nt)) * np.sqrt(dt)
    else:
        dW = np.asarray(dW, dtype=float)
        Nt = dW.shape[1]
        dt = T / Nt
    num_paths = dW.shape[0]

    # Exact solution: X = tanh(Y), dY = -alpha dt + beta dW
    # (Ito: dX = (1-X^2) dY - X(1-X^2) d<Y>, giving drift -(alpha + beta^2 X)(1-X^2))
    W = np.concatenate([np.zeros((num_paths, 1)), np.cumsum(dW, axis=1)], axis=1)
    t = np.linspace(0.0, T, Nt + 1)
    y0 = np.arctanh(x0)
    X = np.tanh(y0 - alpha * t[None, :] + beta * W)

    terminal = X[:, -1].copy()

    n_save = 25
    save_t = np.arange(1, n_save + 1) * T / n_save
    path_values = np.empty((num_paths, n_save))
    for j, ts in enumerate(save_t):
        pos = ts / dt
        i = int(round(pos))
        if abs(pos - i) < 1e-9:
            path_values[:, j] = X[:, min(i, Nt)]
        else:
            i0 = int(np.floor(pos))
            i1 = min(i0 + 1, Nt)
            w = pos - i0
            Wi = (1 - w) * W[:, i0] + w * W[:, i1]
            path_values[:, j] = np.tanh(y0 - alpha * ts + beta * Wi)

    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)),
        "path_values": path_values,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=1000, dt=0.0001, T=0.01, seed=42,
                    dW=np.random.default_rng(0).standard_normal((1000, 100)) * 0.01)
    print(out["empirical_mean"], out["empirical_variance"])
