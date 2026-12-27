import math

import numpy as np


MU = 0.03
K_STRIKE = 1.8
SIG_LO = 0.10
SIG_SPAN = 0.50


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)).astype(float))


def _sample_theta(rng, shape):
    # Inverse of F(theta) = 1 - (1 - theta^2)^5
    u = rng.random(shape)
    w = 1.0 - (1.0 - u) ** 0.2
    return np.sqrt(np.clip(w, 0.0, 1.0))


def _quarter_overlaps(Nt, dt, T):
    # W[n, k] = length of overlap of step n's interval with quarter k
    q = T / 4.0
    W = np.zeros((Nt, 4))
    for n in range(Nt):
        a = n * dt
        b = (n + 1) * dt if n < Nt - 1 else T
        for k in range(4):
            lo = k * q
            hi = (k + 1) * q if k < 3 else T
            W[n, k] = max(0.0, min(b, hi) - max(a, lo))
    return W


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)

    # Random volatilities, one per quarter per path, drawn before the path starts
    theta = _sample_theta(rng, (num_paths, 4))
    sig = SIG_LO + SIG_SPAN * theta
    sig2 = sig * sig

    W = _quarter_overlaps(Nt, dt, T)

    X = np.ones(num_paths)
    V = np.zeros(num_paths)
    for n in range(Nt):
        v = sig2 @ W[n]            # exact integrated variance over this step
        h = W[n].sum()
        Z = rng.standard_normal(num_paths)
        # exact lognormal transition for GBM with piecewise-constant volatility
        X = X * np.exp(MU * h - 0.5 * v + np.sqrt(v) * Z)
        V = V + v

    # Conditional Monte Carlo for the hinge: given V(T), X(T) is lognormal
    sV = np.sqrt(np.maximum(V, 1e-300))
    fwd = math.exp(MU * T)
    d1 = (MU * T - math.log(K_STRIKE) + 0.5 * V) / sV
    d2 = d1 - sV
    cond_price = fwd * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)
    hinge = float(np.mean(cond_price))
    hinge_se = float(np.std(cond_price, ddof=1) / np.sqrt(num_paths))

    paths = np.column_stack([X, V])
    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
