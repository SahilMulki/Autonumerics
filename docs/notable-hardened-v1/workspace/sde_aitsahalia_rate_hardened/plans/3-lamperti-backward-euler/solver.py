"""Ait-Sahalia short-rate model, Lamperti transform + drift-implicit trapezoidal (theta = 1/2).

    dX = (a_m1/X - a_0 + a_1 X - a_2 X^2) dt + sigma X^1.5 dW,   X(0) = 1

Y = 2/(sigma sqrt(X))  gives  dY = b(Y) dt - dW  (additive noise), with
    b(Y) = -c5 Y^5 + c3 Y^3 - c1 Y + cm1 / Y.
Each step solves  Y' - (dt/2)*b(Y') = Y_n + (dt/2)*b(Y_n) - dW_n  for its unique positive root
(G strictly increasing, G' >= 1 since b' < 0), so X > 0 holds for every increment, no clipping.
Weak order 2 for additive noise (backward Euler, theta = 1, is weak order 1).
"""
import numpy as np

X_0 = 1.0
A_M1, A_0, A_1, A_2 = 2.0, 3.0, 4.0, 7.0
SIGMA = float(np.sqrt(2.0))

C5 = A_M1 * SIGMA ** 4 / 32.0
C3 = A_0 * SIGMA ** 2 / 8.0
C1 = A_1 / 2.0
CM1 = 2.0 * A_2 / SIGMA ** 2 + 1.5


def _b(Y):
    return -C5 * Y ** 5 + C3 * Y ** 3 - C1 * Y + CM1 / Y


def _db(Y):
    return -5.0 * C5 * Y ** 4 + 3.0 * C3 * Y ** 2 - C1 - CM1 / Y ** 2


def _implicit_root(r, h, y_guess, max_iter=200, rtol=1e-13):
    """Unique positive root of G(Y) = Y - h*b(Y) - r (G strictly increasing); h = theta*dt."""
    r = np.asarray(r, dtype=float)
    # bracket [lo, hi] with G(lo) < 0 < G(hi)
    lo = np.full(r.shape, 1e-3)
    for _ in range(400):
        bad = (lo - h * _b(lo) - r) >= 0.0
        if not bad.any():
            break
        lo = np.where(bad, lo * 0.1, lo)
    else:
        raise RuntimeError("could not bracket the root from below")
    hi = np.maximum(np.maximum(r, y_guess), 1e-3)
    for _ in range(400):
        bad = (hi - h * _b(hi) - r) <= 0.0
        if not bad.any():
            break
        hi = np.where(bad, hi * 2.0, hi)
    else:
        raise RuntimeError("could not bracket the root from above")

    y = np.clip(y_guess, lo, hi)
    done = np.zeros(r.shape, dtype=bool)
    for _ in range(max_iter):
        G = y - h * _b(y) - r
        lo = np.where(G < 0.0, y, lo)
        hi = np.where(G > 0.0, y, hi)
        dG = 1.0 - h * _db(y)
        y_new = y - G / dG
        out = ~((y_new > lo) & (y_new < hi))
        y_new = np.where(out, 0.5 * (lo + hi), y_new)
        done = done | (np.abs(y_new - y) <= rtol * np.abs(y_new)) | (G == 0.0)
        y = y_new
        if done.all():
            return y
    raise RuntimeError("implicit step: root solve did not converge")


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

    Y = np.full(num_paths, 2.0 / (SIGMA * np.sqrt(X_0)), dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    X = 4.0 / (SIGMA ** 2 * Y ** 2)

    for n in range(Nt):
        X_prev = X
        r = Y + 0.5 * dt * _b(Y) - dW[:, n]       # explicit half of the trapezoid; noise enters Y with a minus sign
        Y = _implicit_root(r, 0.5 * dt, np.maximum(np.maximum(r, Y), 1e-3))
        X = 4.0 / (SIGMA ** 2 * Y ** 2)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    # defect detectors, not clamps
    if not np.all(np.isfinite(X)):
        raise FloatingPointError("non-finite terminal state")
    if not np.all(X > 0.0):
        raise FloatingPointError("terminal state not strictly positive")

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"min X: {res['terminal_paths'].min():.4g}  max X: {res['terminal_paths'].max():.4g}")
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 10))
    print("dW hook dt:", solve_sde(1000, 0.02, 0.1, dW=dW)["dt"])
    po = solve_sde(1000, 0.02, 0.1, observables={"x": lambda a: a})["path_integrals"]["x"]
    print("obs hook shape:", po.shape)
