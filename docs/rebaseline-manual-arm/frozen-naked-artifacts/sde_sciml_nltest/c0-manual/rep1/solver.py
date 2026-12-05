import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None) -> dict:
    """
    Strong order-1.5 Ito-Taylor scheme for
        dX = ((1/3) X^(1/3) + 6 X^(2/3)) dt + X^(2/3) dW,  X(0) = 1.

    With Y = cbrt(X) (real cube root, safe for negative undershoot):
        a   = Y/3 + 6 Y^2,  b = Y^2
        b b'          = (2/3) Y
        L0 a          = a a' + 0.5 b^2 a''  = 4/3 + 24 Y
        b a'          = 1/9 + 4 Y
        L0 b          = a b' + 0.5 b^2 b''  = 1/9 + 4 Y   (= b a', so the
                        double integral dZ cancels: no extra randomness needed)
        L1 L1 b       = b (b b'' + b'^2)    = 2/9
    Scheme:
        X+ = X + a dt + b dW + 0.5 b b' (dW^2 - dt)
               + (b a') dW dt
               + 0.5 (L0 a) dt^2
               + 0.5 (L1 L1 b) (dW^2/3 - dt) dW
    All coefficients are polynomials in Y, so the scheme has no singularity at 0.
    """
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

    n_save = 25
    save_steps = {}
    for k in range(1, n_save + 1):
        idx = int(round(k * Nt / n_save))
        idx = min(max(idx, 1), Nt)
        save_steps.setdefault(idx, []).append(k - 1)

    X = np.full(num_paths, 1.0, dtype=float)
    path_values = np.empty((num_paths, n_save), dtype=float)

    dt2 = dt * dt
    for n in range(Nt):
        w = dW[:, n]
        Y = np.cbrt(X)
        w2 = w * w
        X = (X
             + (Y / 3.0 + 6.0 * Y * Y) * dt
             + Y * Y * w
             + (Y / 3.0) * (w2 - dt)
             + (1.0 / 9.0 + 4.0 * Y) * w * dt
             + 0.5 * (4.0 / 3.0 + 24.0 * Y) * dt2
             + (1.0 / 9.0) * (w2 / 3.0 - dt) * w)
        step = n + 1
        if step in save_steps:
            for col in save_steps[step]:
                path_values[:, col] = X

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
    T, dt, M = 10.0, 0.004, 1000
    Nt = max(1, round(T / dt))
    dW = np.sqrt(T / Nt) * np.random.default_rng(0).standard_normal((M, Nt))
    res = solve_sde(M, dt, T, dW=dW)
    W = dW.sum(axis=1)
    Xex = (1.0 + 2.0 * T + W / 3.0) ** 3
    err = np.sqrt(np.mean((res["terminal_paths"] - Xex) ** 2)) / np.sqrt(np.mean(Xex ** 2))
    print("relative strong error:", err)
