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
    h = dt

    n_save = 25
    save_steps = set()
    save_map = {}
    for k in range(1, n_save + 1):
        s = int(round(k * Nt / n_save))
        s = min(max(s, 1), Nt)
        save_map.setdefault(s, []).append(k - 1)
        save_steps.add(s)
    path_values = np.empty((num_paths, n_save))

    x = np.full(num_paths, 1.0)
    for n in range(Nt):
        w = dW[:, n]
        y = np.cbrt(x)          # real cube root
        y2 = y * y              # x^(2/3)
        a = y / 3.0 + 6.0 * y2
        b = y2
        # Milstein: 0.5*b*b' = (1/3) x^(1/3)
        mil = (y / 3.0) * (w * w - h)
        # Order-1.5 strong Taylor terms (L1a = L0b = 4y + 1/9, commutative;
        # dZ replaced by its conditional mean h*dW/2)
        mixed = (4.0 * y + 1.0 / 9.0) * h * w
        # L1L1 b = 2/9 -> (2/9) * (dW^3 - 3 h dW)/6
        triple = (w * w * w - 3.0 * h * w) / 27.0
        # L0 a * h^2/2 :  a' = 1/9 y^-2 + 4/y, a'' = -2/27 y^-5 - 4/3 y^-4
        with np.errstate(divide="ignore", invalid="ignore"):
            yi = np.where(np.abs(y) > 1e-12, 1.0 / y, 0.0)
        ap = (1.0 / 9.0) * yi * yi + 4.0 * yi
        app = (-2.0 / 27.0) * yi ** 5 - (4.0 / 3.0) * yi ** 4
        L0a = a * ap + 0.5 * b * b * app
        L0a = np.where(np.isfinite(L0a), L0a, 0.0)
        x = x + a * h + b * w + mil + mixed + triple + 0.5 * L0a * h * h
        step = n + 1
        if step in save_steps:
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
    T = 10.0
    dt = 0.004
    Nt = round(T / dt)
    rng = np.random.default_rng(0)
    dW = rng.standard_normal((1000, Nt)) * np.sqrt(T / Nt)
    out = solve_sde(1000, dt, T, dW=dW)
    W = dW.sum(axis=1)
    exact = (1.0 + 2.0 * T + W / 3.0) ** 3
    err = np.sqrt(np.mean((out["terminal_paths"] - exact) ** 2)) / np.sqrt(np.mean(exact ** 2))
    print("relative strong error:", err)
