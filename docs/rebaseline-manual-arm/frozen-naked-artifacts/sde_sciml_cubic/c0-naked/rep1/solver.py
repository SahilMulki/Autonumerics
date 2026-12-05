import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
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

    X = np.full(num_paths, 0.5, dtype=float)
    path_values = np.empty((num_paths, n_save), dtype=float)

    for n in range(Nt):
        dw = dW[:, n]
        one_m = 1.0 - X * X
        a = -0.25 * X * one_m          # Ito drift
        b = 0.5 * one_m                # diffusion
        bb = b * (-X)                  # b * b'  (b' = -X)
        # Milstein step
        X = X + a * dt + b * dw + 0.5 * bb * (dw * dw - dt)
        np.clip(X, -1.0, 1.0, out=X)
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
    out = solve_sde(num_paths=1000, dt=0.0016, T=1, seed=42,
                    dW=np.random.default_rng(0).standard_normal((1000, 625)) * np.sqrt(0.0016))
    print(out["empirical_mean"], out["empirical_variance"])
