import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    mu = 1.01
    sigma = 0.87
    x0 = 0.5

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
    save_steps = [int(round((k + 1) * Nt / n_save)) for k in range(n_save)]
    save_map = {}
    for idx, s in enumerate(save_steps):
        save_map.setdefault(max(1, min(Nt, s)), []).append(idx)

    path_values = np.empty((num_paths, n_save))
    X = np.full(num_paths, x0, dtype=float)
    half_s2 = 0.5 * sigma * sigma

    # Milstein scheme (strong order 1) for geometric Brownian motion
    for n in range(Nt):
        dw = dW[:, n]
        X = X * (1.0 + mu * dt + sigma * dw + half_s2 * (dw * dw - dt))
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
    res = solve_sde(num_paths=1000, dt=0.0016, T=1, seed=42,
                    dW=np.random.default_rng(0).standard_normal((1000, 625)) * np.sqrt(0.0016))
    print(res["empirical_mean"], res["empirical_variance"])
