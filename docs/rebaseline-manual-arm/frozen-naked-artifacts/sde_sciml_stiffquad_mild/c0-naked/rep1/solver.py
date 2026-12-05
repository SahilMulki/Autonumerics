import numpy as np


ALPHA = 50.0
BETA = 1.0
X0 = 0.5


def _drift(x):
    return -(ALPHA + BETA * BETA * x) * (1.0 - x * x)


def _diff(x):
    return BETA * (1.0 - x * x)


def _diff_prime(x):
    return -2.0 * BETA * x


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)

    if dW is not None:
        dW = np.asarray(dW, dtype=float)
        num_paths = dW.shape[0]
        Nt = int(dW.shape[1])
        dt = T / Nt
    else:
        Nt = max(1, int(round(T / dt)))
        dt = T / Nt
        dW = rng.standard_normal((num_paths, Nt)) * np.sqrt(dt)

    n_save = 25
    # step indices (1-based count of completed steps) at which to save
    save_steps = [int(round((k + 1) * Nt / n_save)) for k in range(n_save)]
    save_map = {}
    for idx, s in enumerate(save_steps):
        save_map.setdefault(max(1, min(Nt, s)), []).append(idx)

    x = np.full(num_paths, X0, dtype=float)
    path_values = np.empty((num_paths, n_save), dtype=float)

    for n in range(Nt):
        dw = dW[:, n]
        b = _diff(x)
        # Milstein scheme (Ito)
        x = (x + _drift(x) * dt + b * dw
             + 0.5 * b * _diff_prime(x) * (dw * dw - dt))
        # keep within the invariant interval [-1, 1]
        np.clip(x, -1.0, 1.0, out=x)
        step = n + 1
        if step in save_map:
            for idx in save_map[step]:
                path_values[:, idx] = x

    terminal = x.copy()
    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if num_paths > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    T = 0.01
    dt = 0.0001
    Nt = int(round(T / dt))
    rng = np.random.default_rng(0)
    dW = rng.standard_normal((1000, Nt)) * np.sqrt(T / Nt)
    out = solve_sde(1000, dt, T, seed=42, dW=dW)
    W = dW.sum(axis=1)
    exact = np.tanh(np.arctanh(X0) - ALPHA * T + BETA * W)
    err = np.sqrt(np.mean((out["terminal_paths"] - exact) ** 2)) / np.sqrt(np.mean(exact ** 2))
    print("relative strong error:", err)
