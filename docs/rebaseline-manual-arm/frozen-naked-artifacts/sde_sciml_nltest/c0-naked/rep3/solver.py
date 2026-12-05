import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    if dW is None:
        dt = T / Nt
        dW = rng.standard_normal((num_paths, Nt)) * np.sqrt(dt)
    else:
        dW = np.asarray(dW, dtype=float)
        num_paths = dW.shape[0]
        Nt = dW.shape[1]
    dt = T / Nt

    n_save = 25
    save_steps = set()
    save_map = {}
    for k in range(1, n_save + 1):
        idx = int(round(k * Nt / n_save))
        idx = min(max(idx, 1), Nt)
        save_map.setdefault(idx, []).append(k - 1)
        save_steps.add(idx)

    x = np.full(num_paths, 1.0)
    path_values = np.empty((num_paths, n_save))

    for n in range(Nt):
        dw = dW[:, n]
        c = np.cbrt(x)          # real cube root, X^(1/3)
        c2 = c * c              # X^(2/3)
        drift = (1.0 / 3.0) * c + 6.0 * c2
        diff = c2
        # Milstein correction: 0.5 * b * b' * (dW^2 - dt), b b' = (2/3) X^(1/3)
        milstein = (1.0 / 3.0) * c * (dw * dw - dt)
        x = x + drift * dt + diff * dw + milstein
        step = n + 1
        if step in save_steps:
            for j in save_map[step]:
                path_values[:, j] = x

    terminal = x.copy()
    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if num_paths > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    T = 10.0
    dt = 0.004
    Nt = int(round(T / dt))
    rng = np.random.default_rng(0)
    dW = rng.standard_normal((1000, Nt)) * np.sqrt(T / Nt)
    out = solve_sde(1000, dt, T, seed=42, dW=dW)
    W = dW.sum(axis=1)
    exact = (1.0 + 2.0 * T + W / 3.0) ** 3
    err = np.sqrt(np.mean((out["terminal_paths"] - exact) ** 2)) / np.sqrt(np.mean(exact ** 2))
    print("relative strong error:", err)
