import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    alpha = 500.0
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

    n_save = 25
    save_steps = [int(round((k + 1) * Nt / n_save)) for k in range(n_save)]
    save_map = {}
    for k, s in enumerate(save_steps):
        s = max(1, min(Nt, s))
        save_map.setdefault(s, []).append(k)

    path_values = np.empty((num_paths, n_save))
    X = np.full(num_paths, x0, dtype=float)

    def drift(x):
        return -(alpha + beta * beta * x) * (1.0 - x * x)

    for n in range(Nt):
        dw = dW[:, n]
        one_m = 1.0 - X * X
        g = beta * one_m
        gp = -2.0 * beta * X
        # Heun-type predictor-corrector for drift, Milstein for diffusion
        a0 = drift(X)
        Xp = X + a0 * dt + g * dw
        Xp = np.clip(Xp, -1.0, 1.0)
        a1 = drift(Xp)
        X = (X + 0.5 * (a0 + a1) * dt + g * dw
             + 0.5 * g * gp * (dw * dw - dt))
        X = np.clip(X, -1.0, 1.0)
        step = n + 1
        if step in save_map:
            for k in save_map[step]:
                path_values[:, k] = X

    terminal = X.copy()
    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if num_paths > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    T = 0.001
    dt = 1e-5
    Nt = int(round(T / dt))
    rng = np.random.default_rng(0)
    dW = rng.standard_normal((1000, Nt)) * np.sqrt(T / Nt)
    out = solve_sde(1000, dt, T, 42, dW)
    W = dW.sum(axis=1)
    exact = np.tanh(np.arctanh(0.5) - 500.0 * T + W)
    err = np.sqrt(np.mean((out["terminal_paths"] - exact) ** 2)) / np.sqrt(np.mean(exact ** 2))
    print("rel strong err:", err)
