"""The pipeline's own shipped G02 plan (`2-implicit-midpoint`), with ONE change:
each step of the graded grid is refined into M internal substeps, chosen so that
LAM*h <= 0.1 (LAM = 50, the linearisation at the equilibrium).  When increments are
supplied they are refined by an exact Brownian bridge, exactly as the pipeline's own
G01 winner does, so the supplied randomness is still consumed.

Nothing else differs: same Cardano-solved drift-implicit midpoint step.
"""
import math

import numpy as np

L = 12.5
K = 2.0
SIGMA = 1.0
X_0 = 0.0
LAM = L * (3.0 * 1.0 ** 2 + 1.0)    # 50
H_MAX = 0.1 / LAM                   # 0.002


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

    a = h * L
    p = (2.0 + a) / a
    p3_27 = p ** 3 / 27.0
    p_3 = p / 3.0

    X = np.full(num_paths, X_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        Z = sqh * rng.standard_normal((num_paths, M))
        if supplied is None:
            sub = Z
        else:
            # Brownian bridge: sub-increments sum exactly to the supplied increment.
            sub = Z - Z.mean(axis=1, keepdims=True) + supplied[:, n:n + 1] / M
        for k in range(M):
            X_prev = X
            q = (2.0 * X_prev + a * K + SIGMA * sub[:, k]) / a
            r = np.sqrt(0.25 * q * q + p3_27)
            A = np.cbrt(0.5 * np.abs(q) + r)
            m = np.sign(q) * (A - p_3 / A)
            X = 2.0 * m - X_prev
            for key, phi in obs.items():
                acc[key] += 0.5 * (phi(X_prev) + phi(X)) * h

    out = {"terminal_paths": X, "empirical_mean": float(np.mean(X)),
           "empirical_variance": float(np.var(X, ddof=1)),
           "num_paths": int(num_paths), "dt": float(dt), "T": float(T)}
    if observables:
        out["path_integrals"] = acc
    return out
