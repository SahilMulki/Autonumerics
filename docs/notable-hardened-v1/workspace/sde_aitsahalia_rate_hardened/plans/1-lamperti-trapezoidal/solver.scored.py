"""Ait-Sahalia short-rate SDE, Lamperti transform + drift-implicit trapezoidal step.

    dX = (a_m1/X - a_0 + a_1 X - a_2 X^2) dt + sigma X^1.5 dW,   X(0) = 1,  X > 0

Y = 2 / (sigma sqrt(X))  gives  dY = b(Y) dt - dW  (unit additive noise).  Each step solves
the strictly monotone scalar equation  Y - 0.5 dt b(Y) = Y_n + 0.5 dt b(Y_n) - dW_n  for its
unique positive root, so positivity and finiteness of X hold for every increment with no clipping.
"""
import numpy as np

X_0 = 1.0
A_M1, A_0, A_1, A_2 = 2.0, 3.0, 4.0, 7.0
SIGMA = float(np.sqrt(2.0))

# Lamperti-drift coefficients, computed from the parameters
C5 = A_M1 * SIGMA ** 4 / 32.0
C3 = A_0 * SIGMA ** 2 / 8.0
C1 = A_1 / 2.0
CM1 = 2.0 * A_2 / SIGMA ** 2 + 1.5

_MAX_ITER = 200
_RTOL = 1e-13


def _b(Y):
    return -C5 * Y ** 5 + C3 * Y ** 3 - C1 * Y + CM1 / Y


def _db(Y):
    return -5.0 * C5 * Y ** 4 + 3.0 * C3 * Y ** 2 - C1 - CM1 / Y ** 2


def _x_from_y(Y):
    return 4.0 / (SIGMA ** 2 * Y ** 2)


def _implicit_root(R, Y_n, dt):
    """Unique positive root Y of  G(Y) = Y - 0.5*dt*b(Y) - R = 0  (G strictly increasing)."""
    h = 0.5 * dt
    Y = np.maximum(np.maximum(R, Y_n), 1e-3)
    lo = np.zeros_like(Y)
    # upper bracket: G(hi) > 0
    hi = Y.copy()
    for _ in range(200):
        bad = (hi - h * _b(hi) - R) <= 0.0
        if not bad.any():
            break
        hi = np.where(bad, 2.0 * hi, hi)
    else:
        raise RuntimeError("could not bracket the implicit root")
    Y = np.minimum(Y, hi)
    active = np.ones(Y.shape, dtype=bool)
    for _ in range(_MAX_ITER):
        G = Y - h * _b(Y) - R
        lo = np.where(G < 0.0, Y, lo)
        hi = np.where(G > 0.0, Y, hi)
        dG = 1.0 - h * _db(Y)
        Y_new = Y - G / dG
        out = ~np.isfinite(Y_new) | (Y_new <= lo) | (Y_new >= hi)
        Y_new = np.where(out, 0.5 * (lo + hi), Y_new)
        active = np.abs(Y_new - Y) > _RTOL * np.abs(Y_new)
        Y = Y_new
        if not active.any():
            return Y
    raise RuntimeError(f"implicit solve failed to converge on {int(active.sum())} paths")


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
    X = _x_from_y(Y)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}

    for n in range(Nt):
        X_prev = X
        R = Y + 0.5 * dt * _b(Y) - dW[:, n]       # noise enters Y with a minus sign
        Y = _implicit_root(R, Y, dt)
        X = _x_from_y(Y)
        for k, phi in (observables or {}).items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    if not (np.all(np.isfinite(X)) and np.all(X > 0.0)):   # defect detector, not a clamp
        raise RuntimeError("non-finite or non-positive terminal state")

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
    # sanity: Lamperti drift against the direct Ito formula  b = -f/g + 0.75 sigma sqrt(X)
    Yt = np.array([0.5, 1.0, 1.4142, 2.0, 3.0])
    Xt = _x_from_y(Yt)
    direct = (-(A_M1 / Xt - A_0 + A_1 * Xt - A_2 * Xt ** 2) / (SIGMA * Xt ** 1.5)
              + 0.75 * SIGMA * np.sqrt(Xt))
    print("max |b - direct|:", float(np.max(np.abs(_b(Yt) - direct))))

    res = solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}   (reference ~0.74887)")
    print(f"Empirical variance: {res['empirical_variance']:.6f}   (reference ~0.049364)")
    print(f"min X = {res['terminal_paths'].min():.4f}, max X = {res['terminal_paths'].max():.4f}, dt = {res['dt']}")

    dWt = np.sqrt(0.02) * np.random.default_rng(0).standard_normal((1000, 5))
    print("dW hook:", solve_sde(1000, 0.02, 0.1, dW=dWt)["dt"])
    po = solve_sde(1000, 0.02, 0.1, observables={"x": lambda a: a})["path_integrals"]["x"]
    print("obs hook:", po.shape)
