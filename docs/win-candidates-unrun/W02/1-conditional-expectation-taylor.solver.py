"""Conditional-expectation Ito-Taylor scheme for the Engel chain.

    dX1 = dW1;  dX2 = dW2;  dX3 = X1 dW2;  dX4 = X3 dW2,   X(0) = 0, W1 _|_ W2

Each step uses the exact (terminating) Ito-Taylor expansion of the affine flow,
with every iterated integral that is not a function of the step increments
replaced by its conditional expectation given (dW1, dW2):

    E[I_(1,2)   | a, b] = a*b/2
    E[I_(1,2,2) | a, b] = a*(b^2 - h)/6
    I_(2,2) = (b^2 - h)/2          (exact)
"""
import numpy as np

X0 = (0.0, 0.0, 0.0, 0.0)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, 2))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]
    h = dt

    X = np.empty((num_paths, 4), dtype=float)
    X[:] = np.asarray(X0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        a = dW[:, n, 0]
        b = dW[:, n, 1]
        b2h = b * b - h
        X1, X3 = X_prev[:, 0], X_prev[:, 2]       # start-of-step values
        Xn = np.empty_like(X_prev)
        Xn[:, 0] = X1 + a
        Xn[:, 1] = X_prev[:, 1] + b
        Xn[:, 2] = X3 + X1 * b + 0.5 * a * b
        Xn[:, 3] = X_prev[:, 3] + X3 * b + 0.5 * X1 * b2h + a * b2h / 6.0
        X = Xn
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in np.mean(X, axis=0)],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", res["empirical_mean"])
    print("Empirical variance:", res["empirical_variance"])
    print("(exact variance: 1, 1, 0.5, 0.166667)")
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25, 2))
    print("dW hook: dt =", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    po = solve_sde(1000, 0.04, 1.0,
                   observables={"x3sq": lambda x: x[:, 2] ** 2})["path_integrals"]["x3sq"]
    print("obs hook:", po.shape)
