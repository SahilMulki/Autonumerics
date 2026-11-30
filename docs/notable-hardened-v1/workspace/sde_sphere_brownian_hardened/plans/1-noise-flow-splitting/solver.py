"""Brownian motion on S^2 (Stratonovich), Ninomiya-Victoir-type splitting.

    dX = sigma * (I - X X^T) o dW,   X(0) = (0, 0, 1),   t in [0, 1]

The three noise vector fields V_k(x) = sigma * (e_k - x x_k) are advanced by their
exact closed-form flows over the supplied increment dW_k.  The composition order is
alternated with the step index (k = 0,1,2 on even steps, 2,1,0 on odd steps).  The
scheme draws no randomness of its own: it consumes exactly the supplied dW.
"""
import numpy as np

SIGMA = 0.7
X0 = (0.0, 0.0, 1.0)


def _flow(X, k, u):
    """Exact flow of V_k / sigma for 'time' u (= sigma * dW_k), in place on columns."""
    ch = np.cosh(u)
    sh = np.sinh(u)
    xk = X[:, k]
    D = ch + xk * sh
    newk = (xk * ch + sh) / D
    X = X / D[:, None]
    X[:, k] = newk
    return X


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    m = 3
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, m))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    X = np.empty((num_paths, 3), dtype=float)
    X[:] = np.asarray(X0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        order = (0, 1, 2) if n % 2 == 0 else (2, 1, 0)
        Y = X
        for k in order:
            Y = _flow(Y, k, SIGMA * dW[:, n, k])
        # mathematically a no-op; removes floating-point drift off the sphere
        Y = Y / np.sqrt(np.sum(Y * Y, axis=1))[:, None]
        X = Y
        for name, phi in obs.items():
            acc[name] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in np.mean(X, axis=0)],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=200000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", res["empirical_mean"])
    print("Empirical variance:", res["empirical_variance"])
    print("max | |X|-1 |:     ", float(np.max(np.abs(np.linalg.norm(res["terminal_paths"], axis=1) - 1.0))))
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25, 3))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dWt)["dt"])
    r = solve_sde(1000, 0.04, 1.0, observables={"x3": lambda a: a[:, 2]})
    print("obs hook:", r["path_integrals"]["x3"].shape)
