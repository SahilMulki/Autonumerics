import math
import numpy as np


MU = 0.03
K_STRIKE = 1.15
VSTAR = 0.22
N_GRID = 64


def _lattice():
    j = np.arange(N_GRID)
    u = 0.0100 + 0.0055 * j
    w = 2.0 + ((j * j) % 23)
    p = w / w.sum()
    return u, p


def _norm_cdf(x):
    """Vectorised standard normal CDF via the Numerical Recipes erfc (rel. err < 1.2e-7)."""
    x = np.asarray(x, dtype=float)
    y = -x / math.sqrt(2.0)          # Phi(x) = 0.5 * erfc(-x / sqrt 2)
    z = np.abs(y)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
            + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398
            + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(-z * z + poly)
    erfc = np.where(y >= 0.0, ans, 2.0 - ans)
    return 0.5 * erfc


def _conditional_call(V):
    """E[(X(1)-K)^+ | V] for X(1) = exp(MU - V/2 + sqrt(V) Z)  (undiscounted)."""
    sv = np.sqrt(V)
    fwd = math.exp(MU)
    d1 = (MU - math.log(K_STRIKE) + 0.5 * V) / sv
    d2 = d1 - sv
    return fwd * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)
    n = int(num_paths)

    # --- per-path volatility draws (once per path, before the path starts) ---
    u_grid, p = _lattice()
    idx = rng.choice(N_GRID, size=(n, 4), p=p)
    u = u_grid[idx]                                   # (n, 4)
    U = rng.random((n, 4))
    theta = np.sqrt(1.0 - U ** 0.2)                   # inverse of F = 1 - (1 - th^2)^5
    s2 = u + 0.10 * theta                             # quarterly variances, (n, 4)

    # quarter boundaries (scaled to [0, T]; T = 1 in the contract)
    qlen = T / 4.0
    q_start = np.arange(4) * qlen

    def overlap(t):
        return np.clip(t - q_start, 0.0, qlen)        # (4,)

    # --- step X exactly (log-normal transition) and V exactly ---
    X = np.ones(n)
    V = np.zeros(n)
    for k in range(Nt):
        t0 = k * dt
        t1 = (k + 1) * dt if k < Nt - 1 else T
        wts = overlap(t1) - overlap(t0)               # time spent in each quarter
        dv = s2 @ wts                                 # exact integrated variance on the step
        Z = rng.standard_normal(n)
        X = X * np.exp(MU * (t1 - t0) - 0.5 * dv + np.sqrt(dv) * Z)
        V = V + dv

    paths = np.column_stack([X, V])

    # --- variance-triggered call: conditional Monte Carlo on the volatility path ---
    # Given the sigma path, X(1) is log-normal with total variance V(1), so the
    # payoff's W-dependence integrates out in closed form (Black-Scholes on V).
    trig = V >= VSTAR
    cond = np.where(trig, _conditional_call(np.maximum(V, 1e-12)), 0.0)
    hinge = float(np.mean(cond))
    hinge_se = float(np.std(cond, ddof=1) / math.sqrt(n))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": n,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print("mean:", r["empirical_mean"])
    print("var: ", r["empirical_variance"])
    print("hinge:", r["functionals"]["hinge"], "+/-", r["functional_se"]["hinge"])
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print("hinge (100k):", r2["functionals"]["hinge"], "+/-", r2["functional_se"]["hinge"])
