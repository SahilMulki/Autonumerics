import numpy as np


def _drift(x):
    c = np.cos(x)
    return -0.01 * np.sin(x) * c ** 3


def _diff(x):
    c = np.cos(x)
    return 0.1 * c * c


def _diff_dx(x):
    # d/dx [0.1 cos^2 x] = -0.2 sin x cos x
    return -0.2 * np.sin(x) * np.cos(x)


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
    save_steps = set()
    save_map = {}
    for k in range(1, n_save + 1):
        s = int(round(k * Nt / n_save))
        s = min(max(s, 1), Nt)
        save_map.setdefault(s, []).append(k - 1)
        save_steps.add(s)

    x = np.full(num_paths, 1.0)
    path_values = np.empty((num_paths, n_save))

    for n in range(Nt):
        dw = dW[:, n]
        a = _drift(x)
        b = _diff(x)
        bp = _diff_dx(x)
        # Milstein scheme (strong order 1)
        x = x + a * dt + b * dw + 0.5 * b * bp * (dw * dw - dt)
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
    out = solve_sde(1000, 0.0016, 1.0, 42,
                    dW=np.random.default_rng(0).standard_normal((1000, 625)) * np.sqrt(0.0016))
    print(out["empirical_mean"], out["empirical_variance"])
