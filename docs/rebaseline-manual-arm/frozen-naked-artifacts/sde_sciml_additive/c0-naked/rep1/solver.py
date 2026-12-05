import numpy as np


def _drift(t, x, beta):
    return beta / np.sqrt(1.0 + t) - x / (2.0 * (1.0 + t))


def _diff(t, alpha, beta):
    return alpha * beta / np.sqrt(1.0 + t)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    alpha = 0.1
    beta = 0.05
    x0 = 1.0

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
        save_map.setdefault(s, []).append(idx)

    path_values = np.empty((num_paths, n_save))
    x = np.full(num_paths, x0, dtype=float)

    for n in range(Nt):
        t = n * dt
        t1 = t + dt
        gmid = _diff(t + 0.5 * dt, alpha, beta)
        noise = gmid * dW[:, n]
        f0 = _drift(t, x, beta)
        xp = x + f0 * dt + noise
        f1 = _drift(t1, xp, beta)
        x = x + 0.5 * (f0 + f1) * dt + noise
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
    rng = np.random.default_rng(0)
    Nt = 625
    dW = rng.standard_normal((1000, Nt)) * np.sqrt(1.0 / Nt)
    out = solve_sde(1000, 0.0016, 1.0, 42, dW)
    print(out["empirical_mean"], out["empirical_variance"])
