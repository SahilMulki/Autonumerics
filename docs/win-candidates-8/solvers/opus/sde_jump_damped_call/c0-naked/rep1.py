import math

import numpy as np


_MU = 0.03
_LAM = 0.80
_K = 2.1
_A0 = 0.05
_Q_EDGES = (0.0, 0.25, 0.5, 0.75)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    f = np.frompyfunc(math.erfc, 1, 1)
    return 0.5 * f(-x / math.sqrt(2.0)).astype(float)


def _quarter_overlaps(a, b):
    """Length of overlap of [a, b] with each of the four volatility quarters."""
    out = np.zeros(4)
    for q in range(4):
        lo = _Q_EDGES[q]
        hi = _Q_EDGES[q + 1] if q < 3 else np.inf
        out[q] = max(0.0, min(b, hi) - max(a, lo))
    return out


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = int(num_paths)
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # --- volatility draws: theta^2 ~ Beta(1,5)  =>  theta = sqrt(1 - U^{1/5})
    U = rng.random((n, 4))
    theta = np.sqrt(1.0 - U ** 0.2)
    sig2 = (0.10 + 0.50 * theta) ** 2  # (n, 4)

    # --- jumps: Poisson count, J = 0.15 + 0.65 * Beta(2,5); sum of log-jumps per path
    Nj = rng.poisson(_LAM * T, size=n)
    tot = int(Nj.sum())
    if tot > 0:
        J = 0.15 + 0.65 * rng.beta(2.0, 5.0, size=tot)
        idx = np.repeat(np.arange(n), Nj)
        S = np.bincount(idx, weights=J, minlength=n)
    else:
        S = np.zeros(n)

    # --- diffusion: exact log-increments per step (sigma piecewise constant)
    logX = np.zeros(n)
    V = np.zeros(n)
    for k in range(Nt):
        t0 = k * dt
        t1 = (k + 1) * dt
        ov = _quarter_overlaps(t0, t1)
        dv = sig2 @ ov
        Z = rng.standard_normal(n)
        logX += _MU * dt - 0.5 * dv + np.sqrt(dv) * Z
        V += dv
    # jumps are multiplicative and uncompensated: add total log-jump
    logX += S
    X = np.exp(logX)

    # --- A = integrated variance over the first half [0, 1/2]
    A = sig2 @ _quarter_overlaps(0.0, min(0.5, T))

    # --- hinge by conditional Monte Carlo: integrate the Brownian part exactly
    # given (theta, jumps): X(T) lognormal with forward F = exp(mu T + S), total var V
    F = np.exp(_MU * T + S)
    sv = np.sqrt(np.maximum(V, 1e-300))
    d1 = (np.log(F / _K) + 0.5 * V) / sv
    d2 = d1 - sv
    call = F * _norm_cdf(d1) - _K * _norm_cdf(d2)
    call = np.maximum(call, 0.0)
    hinge = float(np.mean(np.exp(-A / _A0) * call))

    terminal = np.column_stack([X, V])
    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in terminal.mean(axis=0)],
        "empirical_variance": [float(v) for v in terminal.var(axis=0, ddof=1)],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print(r2["empirical_mean"], r2["empirical_variance"], r2["functionals"])
