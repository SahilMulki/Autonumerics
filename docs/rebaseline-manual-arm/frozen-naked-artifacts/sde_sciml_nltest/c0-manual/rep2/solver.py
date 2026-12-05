import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    # SDE: dX = ((1/3) X^(1/3) + 6 X^(2/3)) dt + X^(2/3) dW
    # Scheme: scalar strong order-1.5 Ito-Taylor scheme. Every derivative
    # combination it needs, written in c = cbrt(X), comes out smooth with no
    # negative powers of c:
    #   a        = c/3 + 6c^2
    #   b        = c^2
    #   b b'     = (2/3) c
    #   a'b      = 1/9 + 4c
    #   a a' + 0.5 b^2 a''   = 4/3 + 24c
    #   a b' + 0.5 b^2 b''   = 1/9 + 4c
    #   b (b b')'            = 2/9
    # The two I_{10} / (dW dt - I_{10}) terms share the coefficient 1/9 + 4c,
    # so together they reduce to (1/9 + 4c) dW dt and no extra randomness is needed.
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        dW = np.asarray(dW, dtype=float)
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    X = np.full(num_paths, 1.0, dtype=float)

    n_save = 25
    save_steps = {}
    for k in range(1, n_save + 1):
        s = int(round(k * Nt / n_save))
        s = min(max(s, 1), Nt)
        save_steps.setdefault(s, []).append(k - 1)
    path_values = np.empty((num_paths, n_save), dtype=float)

    dt2 = dt * dt
    for n in range(Nt):
        w = dW[:, n]
        c = np.cbrt(X)
        w2 = w * w
        X = (X
             + (c / 3.0 + 6.0 * c * c) * dt
             + c * c * w
             + (c / 3.0) * (w2 - dt)
             + (1.0 / 9.0 + 4.0 * c) * w * dt
             + 0.5 * (4.0 / 3.0 + 24.0 * c) * dt2
             + (1.0 / 9.0) * (w2 / 3.0 - dt) * w)
        idxs = save_steps.get(n + 1)
        if idxs is not None:
            for j in idxs:
                path_values[:, j] = X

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
    res = solve_sde(num_paths=1000, dt=0.004, T=10, seed=42)
    print(res["empirical_mean"], res["empirical_variance"])
