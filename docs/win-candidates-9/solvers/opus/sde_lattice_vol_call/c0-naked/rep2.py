import math

import numpy as np


_MU = 0.03
_K = 1.15
_VSTAR = 0.22


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    f = np.frompyfunc(math.erfc, 1, 1)
    return 0.5 * f(-x / math.sqrt(2.0)).astype(float)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    n = int(num_paths)

    # Regime grid and weights
    j = np.arange(64)
    ugrid = 0.0100 + 0.0055 * j
    w = (2 + (j * j) % 23).astype(float)
    p = w / w.sum()

    # Per-path quarterly variances
    uidx = rng.choice(64, size=(n, 4), p=p)
    u = ugrid[uidx]
    U = rng.random((n, 4))
    # Inverse CDF: F(theta) = 1 - (1 - theta^2)^5  ->  theta = sqrt(1 - (1-U)^{1/5})
    theta = np.sqrt(np.maximum(0.0, 1.0 - (1.0 - U) ** 0.2))
    s2q = u + 0.10 * theta  # shape (n, 4)

    # Time stepping: exact lognormal step for X, exact integration for V
    logX = np.zeros(n)
    V = np.zeros(n)
    sqdt = math.sqrt(dt)
    for step in range(Nt):
        tmid = (step + 0.5) * dt
        k = min(3, max(0, int(tmid / 0.25)))
        s2 = s2q[:, k]
        Z = rng.standard_normal(n)
        logX += (_MU - 0.5 * s2) * dt + np.sqrt(s2) * sqdt * Z
        V += s2 * dt

    X = np.exp(logX)

    # Hinge via conditional Monte Carlo on the simulated V:
    # given V, log X(T) ~ N(mu*T - V/2, V), so E[(X-K)^+ | V] is Black-Scholes form.
    trig = V >= _VSTAR
    payoff = np.zeros(n)
    if np.any(trig):
        Vt = V[trig]
        sv = np.sqrt(Vt)
        fwd = math.exp(_MU * T)
        d1 = (math.log(fwd / _K) + 0.5 * Vt) / sv
        d2 = d1 - sv
        payoff[trig] = fwd * _norm_cdf(d1) - _K * _norm_cdf(d2)
    hinge = float(np.mean(payoff))

    terminal = np.column_stack([X, V])
    mean = terminal.mean(axis=0)
    var = terminal.var(axis=0, ddof=1)

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(m) for m in mean],
        "empirical_variance": [float(v) for v in var],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
