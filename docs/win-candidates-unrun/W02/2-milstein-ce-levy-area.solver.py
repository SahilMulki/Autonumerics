"""Engel chain: dX1=dW1, dX2=dW2, dX3=X1 dW2, dX4=X3 dW2  (W1, W2 independent).

Multi-noise Milstein with the Levy area replaced by its conditional expectation
given the increments:
    I_(1,2) -> 0.5 * dW1 * dW2        (zero Levy area)
    I_(2,2)  = 0.5 * (dW2**2 - dt)    (exact, diagonal)
Every component consumes the supplied Brownian increments; no randomness is
drawn when dW is given.
"""
import numpy as np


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

    X = np.zeros((num_paths, 4), dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        a = dW[:, n, 0]
        b = dW[:, n, 1]
        x1 = X_prev[:, 0]
        x3 = X_prev[:, 2]
        X = np.empty_like(X_prev)
        X[:, 0] = x1 + a
        X[:, 1] = X_prev[:, 1] + b
        X[:, 2] = x3 + x1 * b + 0.5 * a * b
        X[:, 3] = X_prev[:, 3] + x3 * b + 0.5 * x1 * (b * b - dt)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in np.mean(X, axis=0)],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", np.round(res["empirical_mean"], 6))
    print("Empirical variance:", np.round(res["empirical_variance"], 6))
    print("Exact variance:    ", [1.0, 1.0, 0.5, 1.0 / 6.0])

    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25, 2))
    r2 = solve_sde(1000, 0.04, 1.0, dW=dWt)
    print("dW hook: dt =", r2["dt"], "shape", r2["terminal_paths"].shape)

    r3 = solve_sde(1000, 0.04, 1.0, observables={"x3sq": lambda x: x[:, 2] ** 2})
    print("obs hook:", r3["path_integrals"]["x3sq"].shape)
