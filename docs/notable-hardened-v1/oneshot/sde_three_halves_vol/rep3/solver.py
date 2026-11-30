"""
Solver for the 3/2 stochastic-volatility model

    dV = kappa V (theta - V) dt + epsilon V^{3/2} dW,   V(0) = 0.15

Scheme (declared): time-stepping on the reciprocal process X = 1/V.
By Ito's formula X satisfies the CIR-type SDE

    dX = (kappa + epsilon^2 - kappa*theta*X) dt - epsilon*sqrt(X) dW,

which is stepped at the given dt with a moment-matched lognormal
one-step scheme: each step draws X_{n+1} from a lognormal law whose
mean and variance equal the conditional one-step mean and variance of
the SDE (linear-drift exponential update for the mean, the
Ito-isometry variance for the diffusion).  This is a discretised
scheme (it is not the exact noncentral chi-square transition law),
it keeps X strictly positive, and because the conditional
moments are affine in X_n, it reproduces the first two moments of X_T
across steps.  V = 1/X is then returned.
"""
import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa = 22.84
    theta = 0.218
    eps = 8.56
    V0 = 0.15

    Nt = max(1, round(T / dt))
    dt = T / Nt

    rng = np.random.default_rng(seed)

    # Reciprocal process parameters: dX = a (mlr - X) dt - eps sqrt(X) dW
    a = kappa * theta
    b = kappa + eps ** 2
    mlr = b / a
    e1 = np.exp(-a * dt)
    # Conditional variance over one step: X*c1 + c2
    c1 = (eps ** 2 / a) * (e1 - e1 * e1)
    c2 = mlr * (eps ** 2) / (2.0 * a) * (1.0 - e1) ** 2

    X = np.full(num_paths, 1.0 / V0, dtype=float)

    for _ in range(Nt):
        m = mlr + (X - mlr) * e1
        s2 = X * c1 + c2
        sig2 = np.log1p(s2 / (m * m))
        Z = rng.standard_normal(num_paths)
        X = m * np.exp(-0.5 * sig2 + np.sqrt(sig2) * Z)
        X = np.maximum(X, 1e-300)

    V = 1.0 / X
    # guard (should never trigger): ensure finite positive
    V = np.where(np.isfinite(V) & (V > 0), V, np.finfo(float).max / 1e10)

    inv = 1.0 / V

    return {
        "terminal_paths": V,
        "empirical_mean": float(np.mean(V)),
        "empirical_variance": float(np.var(V, ddof=1)),
        "functionals": {
            "inv_var_mean": float(np.mean(inv)),
            "inv_var_variance": float(np.var(inv, ddof=1)),
        },
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=200000, dt=0.025, T=0.1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
