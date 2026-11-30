import numpy as np

SIGMA = 0.7
X0 = (0.0, 0.0, 1.0)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Brownian motion on S^2 (Stratonovich dX = sigma (I - X X^T) o dW).

    Geodesic random walk: each step projects the supplied Brownian increment onto
    the tangent plane at X and moves along the great circle by the exponential map.
    No Ito drift is added (the curvature of the exponential map supplies it).
    """
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, 3))  # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    X = np.empty((num_paths, 3), dtype=float)
    X[:] = np.asarray(X0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        dw = dW[:, n, :]
        # tangent vector v = G(X) dW = sigma (dW - X (X . dW))
        v = SIGMA * (dw - X * np.sum(X * dw, axis=1, keepdims=True))
        a = np.sqrt(np.sum(v * v, axis=1))
        # exponential map on S^2: cos(a) X + sin(a)/a v   (sinc guards a -> 0)
        X = np.cos(a)[:, None] * X + np.sinc(a / np.pi)[:, None] * v
        # no-op mathematically; removes floating-point drift off |X| = 1
        X = X / np.sqrt(np.sum(X * X, axis=1, keepdims=True))
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": [float(m) for m in np.mean(X, axis=0)],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=200000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", res["empirical_mean"])
    print("Empirical variance:", res["empirical_variance"])
    print("max | |X|-1 |:     ", float(np.max(np.abs(np.linalg.norm(res["terminal_paths"], axis=1) - 1.0))))
    print("dt used:", res["dt"])
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25, 3))
    print("dW hook:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    po = solve_sde(1000, 0.04, 1.0,
                   observables={"x3": lambda a: a[:, 2],
                                "x1sq": lambda a: a[:, 0] ** 2,
                                "tanh": lambda a: np.tanh(a[:, 0] + a[:, 2])})["path_integrals"]
    print("obs hook:", {k: v.shape for k, v in po.items()})
