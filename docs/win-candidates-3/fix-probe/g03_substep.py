"""The pipeline's own shipped G03 plan (`1-stochastic-trapezoidal`), with internal
substepping added and nothing else changed.  LAM = L*eps/(eps + x*)^2 = 12.5 at the
equilibrium, so H_MAX = 0.1/LAM = 0.008; supplied increments are Brownian-bridged.
"""
import math

import numpy as np

X_0 = 0.0
L = 10.0
C = 5.0
EPS = 0.2
SIGMA = 0.3
H_MAX = 0.1 / 12.5
_TOL, _MAXIT = 1e-13, 50


def _f(x):
    return C - L * x / (EPS + np.abs(x))


def _df(x):
    return -L * EPS / (EPS + np.abs(x)) ** 2


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        supplied = None
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]
        supplied = dW

    M = max(1, math.ceil(dt / H_MAX - 1e-12))
    h = dt / M
    sqh = math.sqrt(h)
    half = 0.5 * h

    X = np.full(num_paths, X_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        Z = sqh * rng.standard_normal((num_paths, M))
        sub = Z if supplied is None else (
            Z - Z.mean(axis=1, keepdims=True) + supplied[:, n:n + 1] / M)
        for k in range(M):
            X_prev = X
            fx = _f(X_prev)
            rhs = X_prev + half * fx + SIGMA * sub[:, k]
            Y = X_prev + fx * h + SIGMA * sub[:, k]
            for _ in range(_MAXIT):
                G = Y - rhs - half * _f(Y)
                if np.max(np.abs(G)) < _TOL:
                    break
                Y = Y - G / (1.0 - half * _df(Y))
            X = Y
            for key, phi in obs.items():
                acc[key] += 0.5 * (phi(X_prev) + phi(X)) * h

    out = {"terminal_paths": X, "empirical_mean": float(np.mean(X)),
           "empirical_variance": float(np.var(X, ddof=1)),
           "num_paths": int(num_paths), "dt": float(dt), "T": float(T)}
    if observables:
        out["path_integrals"] = acc
    return out
