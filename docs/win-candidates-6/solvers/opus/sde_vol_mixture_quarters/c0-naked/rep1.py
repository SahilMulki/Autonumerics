import math
import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.vectorize(math.erf, otypes=[float])
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def _theta_from_u(u):
    # F(theta) = 1 - (1 - theta^2)^5  ->  theta = sqrt(1 - (1-u)^(1/5))
    u = np.clip(u, 0.0, 1.0 - 1e-16)
    return np.sqrt(1.0 - (1.0 - u) ** 0.2)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    mu = 0.03
    K = 1.8
    n = int(num_paths)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Draw the four quarter volatilities per path (stratified uniforms, randomly permuted)
    sig = np.empty((4, n))
    for k in range(4):
        perm = rng.permutation(n)
        u = (perm + rng.random(n)) / n
        theta = _theta_from_u(u)
        sig[k] = 0.10 + 0.50 * theta
    sig2 = sig * sig

    # Quarter boundaries on [0, T] (volatility defined on quarters of [0,1]; T=1)
    qb = np.array([0.0, 0.25, 0.5, 0.75, np.inf])

    logX = np.zeros(n)
    V = np.zeros(n)
    for i in range(Nt):
        t0 = i * dt
        t1 = (i + 1) * dt if i < Nt - 1 else T
        # exact integrated variance over [t0, t1] for piecewise-constant sigma
        dv = np.zeros(n)
        for k in range(4):
            lo = max(t0, qb[k])
            hi = min(t1, qb[k + 1])
            if hi > lo:
                dv += sig2[k] * (hi - lo)
        h = t1 - t0
        Z = rng.standard_normal(n)
        # exact log-increment of GBM with deterministic (given theta) volatility
        logX += mu * h - 0.5 * dv + np.sqrt(dv) * Z
        V += dv

    X = np.exp(logX)
    terminal = np.column_stack([X, V])

    # Hinge via conditional Monte Carlo: given the volatility path, X(T) is
    # lognormal with log-mean mu*T - V/2 and log-variance V(T).
    sV = np.sqrt(np.maximum(V, 1e-300))
    d1 = (math.log(1.0 / K) + mu * T + 0.5 * V) / sV
    d2 = d1 - sV
    cond = math.exp(mu * T) * _norm_cdf(d1) - K * _norm_cdf(d2)
    hinge = float(np.mean(cond))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
