import numpy as np


def _coeffs(X):
    # real cube root; guard the derivative terms against c -> 0
    c = np.cbrt(X)
    cs = np.where(np.abs(c) < 1e-3, np.where(c < 0, -1e-3, 1e-3), c)
    inv = 1.0 / cs
    a = c / 3.0 + 6.0 * c * c
    a1 = inv * inv / 9.0 + 4.0 * inv
    a2 = -(2.0 / 27.0) * inv**5 - (4.0 / 3.0) * inv**4
    b = c * c
    b1 = (2.0 / 3.0) * inv
    b2 = -(2.0 / 9.0) * inv**4
    return a, a1, a2, b, b1, b2


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        dW = np.asarray(dW, dtype=float)
        Nt = dW.shape[1]
        dt = T / Nt

    X = np.full(num_paths, 1.0, dtype=float)
    n_save = 25
    save_steps = {int(round((k + 1) * Nt / n_save)): k for k in range(n_save)}
    path_values = np.empty((num_paths, n_save))

    for n in range(Nt):
        w = dW[:, n]
        a, a1, a2, b, b1, b2 = _coeffs(X)
        # Ito-Taylor expansion (order-1.5 terms, with dZ replaced by its
        # conditional mean 0.5*dt*dW, which draws no extra randomness)
        X = (X
             + a * dt
             + b * w
             + 0.5 * b * b1 * (w * w - dt)
             + 0.5 * dt * w * (a1 * b + a * b1 + 0.5 * b * b * b2)
             + 0.5 * (a * a1 + 0.5 * b * b * a2) * dt * dt
             + (1.0 / 9.0) * (w**3 / 3.0 - dt * w))
        k = save_steps.get(n + 1)
        if k is not None:
            path_values[:, k] = X

    return {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "path_values": path_values,
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    dt = 0.004
    T = 10.0
    Nt = round(T / dt)
    dW = np.sqrt(dt) * np.random.default_rng(0).standard_normal((1000, Nt))
    r = solve_sde(1000, dt, T, dW=dW)
    W = dW.sum(axis=1)
    Xe = (1.0 + 2.0 * T + W / 3.0) ** 3
    err = np.sqrt(np.mean((r["terminal_paths"] - Xe) ** 2)) / np.sqrt(np.mean(Xe**2))
    print("relative strong error:", err)
