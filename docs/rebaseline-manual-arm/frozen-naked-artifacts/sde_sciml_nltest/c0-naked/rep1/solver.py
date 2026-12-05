import numpy as np


def _cbrt(x):
    return np.cbrt(x)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    if dW is None:
        dW = rng.standard_normal((num_paths, Nt)) * np.sqrt(dt)
    else:
        dW = np.asarray(dW, dtype=float)
        num_paths, Nt = dW.shape
        dt = T / Nt

    n_save = 25
    save_steps = [int(round((k + 1) * Nt / n_save)) for k in range(n_save)]
    save_idx = {s: k for k, s in enumerate(save_steps)}
    path_values = np.zeros((num_paths, n_save))

    X = np.full(num_paths, 1.0)
    for n in range(Nt):
        dw = dW[:, n]
        c1 = _cbrt(X)          # X^(1/3), real cube root
        c2 = c1 * c1           # X^(2/3)
        a = (1.0 / 3.0) * c1 + 6.0 * c2
        b = c2
        bbp = (2.0 / 3.0) * c1  # b * b'
        X = X + a * dt + b * dw + 0.5 * bbp * (dw * dw - dt)
        step = n + 1
        if step in save_idx:
            path_values[:, save_idx[step]] = X

    terminal = X.copy()
    return {
        "terminal_paths": terminal,
        "empirical_mean": float(np.mean(terminal)),
        "empirical_variance": float(np.var(terminal, ddof=1)) if num_paths > 1 else 0.0,
        "path_values": path_values,
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=1000, dt=0.004, T=10, seed=42)
    print(res["empirical_mean"], res["empirical_variance"])
