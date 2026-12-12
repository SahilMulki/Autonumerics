"""Multi-noise Milstein (conditional-mean Levy area) for the Engel chain.

    dX1 = dW1;  dX2 = dW2;  dX3 = X1 dW2;  dX4 = X3 dW2,   X(0) = 0,  t in [0, 1]

Was plain vector Euler-Maruyama (scheme_family euler-maruyama); two Milstein
corrections now carry the O(dt) variance bias of X3/X4:
    X3 += E[I_(1,2) | dW1, dW2] = 0.5 * dW1 * dW2     (Levy area -> its conditional mean, 0)
    X4 += X1 * I_(2,2)           = 0.5 * X1 * (dW2**2 - dt)   (exact diagonal term)
Every component is stepped once per supplied increment, using start-of-step X1, X3.
No randomness is drawn when `dW` is supplied.
"""
import numpy as np

X0 = (0.0, 0.0, 0.0, 0.0)
D = 4
M = 2


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, M))  # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    X = np.empty((num_paths, D), dtype=float)
    X[:] = np.asarray(X0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    phi_prev = {k: np.asarray(phi(X), dtype=float) for k, phi in obs.items()}

    for n in range(Nt):
        a = dW[:, n, 0]
        b = dW[:, n, 1]
        Xn = np.empty_like(X)
        Xn[:, 0] = X[:, 0] + a
        Xn[:, 1] = X[:, 1] + b
        # start-of-step X1, X3 throughout
        Xn[:, 2] = X[:, 2] + X[:, 0] * b + 0.5 * a * b                 # + E[I_(1,2)]
        Xn[:, 3] = X[:, 3] + X[:, 2] * b + 0.5 * X[:, 0] * (b * b - dt)  # + X1 * I_(2,2)
        X = Xn
        for k, phi in obs.items():
            cur = np.asarray(phi(X), dtype=float)
            acc[k] += 0.5 * (phi_prev[k] + cur) * dt
            phi_prev[k] = cur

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
    res = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", [f"{v:.6f}" for v in res["empirical_mean"]])
    print("Empirical variance:", [f"{v:.6f}" for v in res["empirical_variance"]])
    print("Analytic variance: ", [1.0, 1.0, 0.5, 1.0 / 6.0])
    # confirm both hooks work
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25, 2))
    print("dW hook:", solve_sde(1000, 0.04, 1.0, dW=dWt)["dt"])
    po = solve_sde(1000, 0.04, 1.0, dW=dWt,
                   observables={"x3sq": lambda a: a[:, 2] ** 2})["path_integrals"]["x3sq"]
    print("obs hook:", po.shape)
