"""
Underdamped Langevin dynamics in a harmonic potential, on [0, T].

Scheme (declared): a fixed-step stochastic Ito-Taylor integrator for the linear
additive-noise SDE dX = A X dt + b dW, with X = (q, p).
  * Drift: the 4th-order Taylor propagator I + Ah + (Ah)^2/2 + (Ah)^3/6 + (Ah)^4/24
    (this is what classical RK4 gives on a linear system).
  * Noise: the stochastic integral over a step, int_0^h e^{A(h-s)} b dW(s), truncated
    after three terms, b J0 + A b J1 + A^2 b J2, where J_k = int_0^h (h-s)^k/k! dW(s).
    (J0, J1, J2) is a jointly Gaussian triple. Its exact covariance
    Cov(J_j, J_k) = h^{j+k+1} / ((j+k+1) j! k!) is sampled with a Cholesky factor.
The state is advanced step by step at the given dt.
"""
import math

import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    omega = 7.25
    gamma = 1.0
    beta = 1.0
    sigma = math.sqrt(2.0 * gamma / beta)

    Nt = max(1, round(T / dt))
    h = T / Nt

    rng = np.random.default_rng(seed)

    A = np.array([[0.0, 1.0], [-omega**2, -gamma]])
    I2 = np.eye(2)

    # 4th-order Taylor propagator for the drift
    Ah = A * h
    Ah2 = Ah @ Ah
    Ah3 = Ah2 @ Ah
    Ah4 = Ah3 @ Ah
    M = I2 + Ah + Ah2 / 2.0 + Ah3 / 6.0 + Ah4 / 24.0

    # Noise directions: sigma * A^k e_p, for k = 0, 1, 2
    b = np.array([0.0, sigma])
    g0 = b
    g1 = A @ b
    g2 = A @ g1
    G = np.vstack([g0, g1, g2])  # shape (3, 2)

    # Covariance of (J0, J1, J2)
    C = np.empty((3, 3))
    for j in range(3):
        for k in range(3):
            C[j, k] = h ** (j + k + 1) / ((j + k + 1) * math.factorial(j) * math.factorial(k))
    L = np.linalg.cholesky(C)

    X = np.zeros((num_paths, 2))
    X[:, 0] = 1.0
    X[:, 1] = 0.0

    MT = M.T
    LT = L.T
    for _ in range(Nt):
        Z = rng.standard_normal((num_paths, 3))
        J = Z @ LT  # rows are (J0, J1, J2)
        X = X @ MT + J @ G

    mean = X.mean(axis=0)
    var = X.var(axis=0, ddof=1)

    return {
        "terminal_paths": X,
        "empirical_mean": [float(m) for m in mean],
        "empirical_variance": [float(v) for v in var],
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)
    print("mean:", out["empirical_mean"])
    print("var:", out["empirical_variance"])
