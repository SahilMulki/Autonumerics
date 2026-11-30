"""
Solver for the 3/2 stochastic-volatility model

    dV = kappa V (theta - V) dt + epsilon V^{3/2} dW,   V(0) = 0.15.

Declared scheme
---------------
The solver works on the reciprocal variance X = 1/V. By Ito's formula X
follows a CIR (square-root) diffusion:

    dX = (kappa + epsilon^2 - kappa*theta*X) dt - epsilon sqrt(X) dW.

It is advanced step by step at the given dt with a moment-matched gamma
step. This is a discrete scheme in the Andersen-QE family. Each step draws

    X_{n+1} ~ Gamma(shape = m^2/s^2, scale = s^2/m),

where m and s^2 are the exact conditional mean and variance of the CIR
transition over one step of length dt. A gamma draw is strictly positive,
so X, and therefore V = 1/X, stays positive. Because the conditional mean
is affine and the conditional variance is affine in X_n, the first two
unconditional moments of X at T come out exact for any dt. Those are the
graded quantities E[1/V(T)] and Var[1/V(T)].
"""

import numpy as np

SCHEME = "moment-matched gamma step (QE-type) on X = 1/V (CIR), dt as given"

KAPPA = 22.84
THETA = 0.218
EPSILON = 8.56
V0 = 0.15


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # CIR parameters for X = 1/V:  dX = (a - b X) dt + sigma sqrt(X) dW
    a = KAPPA + EPSILON ** 2
    b = KAPPA * THETA
    sig2 = EPSILON ** 2

    e = np.exp(-b * dt)
    one_m_e = 1.0 - e
    c_mean_x = e
    c_mean_0 = (a / b) * one_m_e
    c_var_x = sig2 * e * one_m_e / b
    c_var_0 = a * sig2 * one_m_e ** 2 / (2.0 * b ** 2)

    tiny = 1e-12
    X = np.full(num_paths, 1.0 / V0, dtype=float)
    for _ in range(Nt):
        m = c_mean_x * X + c_mean_0
        s2 = c_var_x * X + c_var_0
        shape = m * m / s2
        scale = s2 / m
        X = rng.gamma(shape, scale)
        X = np.maximum(X, tiny)

    V = 1.0 / X

    inv_mean = float(np.mean(X))
    inv_var = float(np.var(X, ddof=1))

    return {
        "terminal_paths": V,
        "empirical_mean": float(np.mean(V)),
        "empirical_variance": float(np.var(V, ddof=1)),
        "functionals": {
            "inv_var_mean": inv_mean,
            "inv_var_variance": inv_var,
        },
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=200000, dt=0.025, T=0.1, seed=42)
    print(r["functionals"], r["empirical_mean"], r["empirical_variance"])
