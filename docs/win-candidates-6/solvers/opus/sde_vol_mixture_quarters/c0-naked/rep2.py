import math

import numpy as np


MU = 0.03
K_STRIKE = 1.8
SIG0 = 0.10
SIG1 = 0.50


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)).astype(float))


def _step_quarter_overlaps(Nt, dt, T):
    """Matrix (Nt, 4): length of overlap of step n with quarter k."""
    edges = np.array([0.0, 0.25 * T, 0.5 * T, 0.75 * T, T])
    t0 = np.arange(Nt) * dt
    t1 = t0 + dt
    t1[-1] = T
    W = np.empty((Nt, 4))
    for k in range(4):
        lo = np.maximum(t0, edges[k])
        hi = np.minimum(t1, edges[k + 1])
        W[:, k] = np.clip(hi - lo, 0.0, None)
    return W


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    n = int(num_paths)

    # Draw thetas by inverse CDF: F(theta) = 1 - (1 - theta^2)^5
    U = rng.random((n, 4))
    theta = np.sqrt(1.0 - (1.0 - U) ** 0.2)
    sig = SIG0 + SIG1 * theta
    s2 = sig * sig  # (n, 4)

    overlaps = _step_quarter_overlaps(Nt, dt, T)  # (Nt, 4)

    logX = np.zeros(n)
    V = np.zeros(n)
    for step in range(Nt):
        v = s2 @ overlaps[step]  # integrated variance over this step, exact
        Z = rng.standard_normal(n)
        # exact log-normal transition with piecewise-constant volatility
        logX += MU * dt - 0.5 * v + np.sqrt(v) * Z
        V += v

    X = np.exp(logX)
    terminal = np.column_stack([X, V])

    # Hinge: conditional Monte Carlo (Black-Scholes given integrated variance V),
    # averaged over the simulated volatility draws of each path.
    sqV = np.sqrt(V)
    fwd = math.exp(MU * T)
    d1 = (math.log(fwd / K_STRIKE) + 0.5 * V) / sqV
    d2 = d1 - sqV
    cond = fwd * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)
    hinge = float(np.mean(cond))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in terminal.mean(axis=0)],
        "empirical_variance": [float(v) for v in terminal.var(axis=0, ddof=1)],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
    out2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print(out2["empirical_mean"], out2["empirical_variance"], out2["functionals"])
