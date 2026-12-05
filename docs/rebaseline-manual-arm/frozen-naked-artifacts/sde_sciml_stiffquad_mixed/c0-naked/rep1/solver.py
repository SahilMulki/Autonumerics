import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    alpha = 5000.0
    beta = 70.0
    x0 = 0.5

    rng = np.random.default_rng(seed)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    if dW is None:
        dW = rng.standard_normal((num_paths, Nt)) * np.sqrt(dt)
    else:
        dW = np.asarray(dW, dtype=float)
        num_paths = dW.shape[0]
        Nt = dW.shape[1]
        dt = T / Nt

    n_save = 25
    save_steps = [int(round((k + 1) * Nt / n_save)) for k in range(n_save)]
    save_map = {}
    for idx, s in enumerate(save_steps):
        save_map.setdefault(max(1, min(Nt, s)), []).append(idx)

    path_values = np.empty((num_paths, n_save))
    X = np.full(num_paths, x0, dtype=float)
    b2 = beta * beta
    lim = 1.0 - 1e-12

    for n in range(Nt):
        w = dW[:, n]
        one_m = 1.0 - X * X
        drift = -(alpha + b2 * X) * one_m
        diff = beta * one_m
        # Milstein correction: 0.5 * b * b' * (dW^2 - dt), b' = -2*beta*X
        mil = -b2 * X * one_m * (w * w - dt)
        X = X + drift * dt + diff * w + mil
        X = np.clip(X, -lim, lim)
        step = n + 1
        if step in save_map:
            for idx in save_map[step]:
                path_values[:, idx] = X

    terminal = X.copy()
    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if num_paths > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    T = 1e-4
    dt = 1e-6
    Nt = int(round(T / dt))
    rng = np.random.default_rng(0)
    dW = rng.standard_normal((1000, Nt)) * np.sqrt(dt)
    out = solve_sde(1000, dt, T, dW=dW)
    W = dW.sum(axis=1)
    exact = np.tanh(np.arctanh(0.5) - 5000.0 * T + 70.0 * W)
    err = np.sqrt(np.mean((out["terminal_paths"] - exact) ** 2)) / np.sqrt(np.mean(exact ** 2))
    print("rel strong error:", err)
