import math

import numpy as np


MU = 0.03
K_STRIKE = 1.15
VSTAR = 0.22


def _lattice():
    j = np.arange(64)
    u = 0.0100 + 0.0055 * j
    w = (2 + (j * j) % 23).astype(float)
    p = w / w.sum()
    return u, p


_erfc_vec = np.frompyfunc(math.erfc, 1, 1)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * _erfc_vec(-x / math.sqrt(2.0)).astype(float)


def _quarter_index(t):
    # quarters [0,1/4), [1/4,1/2), [1/2,3/4), [3/4,1]
    q = int(math.floor(t * 4.0))
    return min(max(q, 0), 3)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = int(num_paths)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # --- per-path volatility draws ---
    u_grid, p = _lattice()
    idx = rng.choice(64, size=(n, 4), p=p)
    u = u_grid[idx]
    U = rng.random((n, 4))
    theta = np.sqrt(np.clip(1.0 - (1.0 - U) ** 0.2, 0.0, 1.0))
    sig2 = u + 0.10 * theta  # (n, 4) quarterly variances

    # --- exact log-scheme stepping (sigma piecewise constant per step) ---
    logX = np.zeros(n)
    V = np.zeros(n)
    sqdt = math.sqrt(dt)
    for k in range(Nt):
        tm = (k + 0.5) * dt  # midpoint avoids boundary round-off
        q = _quarter_index(tm)
        s2 = sig2[:, q]
        z = rng.standard_normal(n)
        logX += (MU - 0.5 * s2) * dt + np.sqrt(s2) * sqdt * z
        V += s2 * dt
    X = np.exp(logX)

    terminal = np.column_stack([X, V])

    # --- hinge via conditional Monte Carlo on the variance path ---
    # Given the volatility draws, X(T) is lognormal with log-variance V(T):
    # E[(X-K)^+ | V] = e^{mu T} Phi(d1) - K Phi(d2)
    trig = V >= VSTAR
    payoff = np.zeros(n)
    if np.any(trig):
        Vt = V[trig]
        sv = np.sqrt(Vt)
        d1 = (math.log(1.0 / K_STRIKE) + MU * T + 0.5 * Vt) / sv
        d2 = d1 - sv
        payoff[trig] = math.exp(MU * T) * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)
    hinge = float(np.mean(payoff))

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
