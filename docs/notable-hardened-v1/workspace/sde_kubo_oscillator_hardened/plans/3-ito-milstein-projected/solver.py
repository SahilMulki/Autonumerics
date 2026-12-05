"""Kubo oscillator (Stratonovich), Ito-form Milstein with norm projection.

Stratonovich system   dX = -a Y dt - sigma Y o dW,  dY = a X dt + sigma X o dW
Ito form integrated   dX = (-a Y - 0.5 sigma^2 X) dt - sigma Y dW
                      dY = ( a X - 0.5 sigma^2 Y) dt + sigma X dW
Single noise channel -> commutative, no Levy area.  Milstein correction
0.5 (dg/dZ) g (dW^2 - dt) = -0.5 sigma^2 Z_n (dW^2 - dt).
After each step the state is projected back onto |Z| = |Z_0|.
"""
import numpy as np

A = 1.0
SIGMA = 1.0
X_0 = 1.0
Y_0 = 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    a, s = A, SIGMA
    half_s2 = 0.5 * s * s
    r0 = np.hypot(X_0, Y_0)

    x = np.full(num_paths, X_0, dtype=float)
    y = np.full(num_paths, Y_0, dtype=float)
    Z = np.stack([x, y], axis=1)

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        Z_prev = Z
        x, y = Z_prev[:, 0], Z_prev[:, 1]
        w = dW[:, n]
        corr = half_s2 * (w * w - dt)
        xt = x + (-a * y - half_s2 * x) * dt - s * y * w - corr * x
        yt = y + (a * x - half_s2 * y) * dt + s * x * w - corr * y
        scale = r0 / np.hypot(xt, yt)
        Z = np.stack([xt * scale, yt * scale], axis=1)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(Z_prev) + phi(Z)) * dt

    out = {
        "terminal_paths": Z,
        "empirical_mean": [float(v) for v in np.mean(Z, axis=0)],
        "empirical_variance": [float(v) for v in np.var(Z, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", res["empirical_mean"])
    print("Empirical variance:", res["empirical_variance"])
    print("max | |Z|-1 |:", float(np.max(np.abs(np.linalg.norm(res["terminal_paths"], axis=1) - 1.0))))

    # graded-contract style call with explicit dW (2000 x 25)
    dW = np.sqrt(0.04) * np.random.default_rng(42).standard_normal((2000, 25))
    r2 = solve_sde(2000, 0.04, 1.0, seed=42, dW=dW)
    print("dW hook: dt =", r2["dt"], "shape", r2["terminal_paths"].shape,
          "mean", r2["empirical_mean"])
    # exact pathwise reference on the same increments, strong error (diagnostic only)
    th = A * 1.0 + SIGMA * dW.sum(axis=1)
    ex = np.stack([np.cos(th), np.sin(th)], axis=1)
    num = r2["terminal_paths"]
    print("strong rel err per comp:",
          [float(np.sqrt(np.mean((num[:, i] - ex[:, i]) ** 2) / np.mean(ex[:, i] ** 2))) for i in range(2)])

    r3 = solve_sde(1000, 0.04, 1.0, observables={"x": lambda Z: Z[:, 0]})
    print("obs hook:", r3["path_integrals"]["x"].shape)
