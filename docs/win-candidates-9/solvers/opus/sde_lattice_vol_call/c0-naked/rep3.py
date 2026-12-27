import math
import numpy as np


MU = 0.03
K_STRIKE = 1.15
VSTAR = 0.22


def _erfc(x):
    """Complementary error function (Numerical Recipes erfcc, rel. err < 1.2e-7)."""
    x = np.asarray(x, dtype=float)
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    ans = t * np.exp(
        -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
        t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
        t * (-0.82215223 + t * 0.17087277))))))))
    )
    return np.where(x >= 0.0, ans, 2.0 - ans)


def _ncdf(x):
    return 0.5 * _erfc(-np.asarray(x, dtype=float) / math.sqrt(2.0))


def _quarter_overlaps(Nt, dt, T):
    """Matrix L[i, k] = length of [t_i, t_{i+1}] intersected with quarter k."""
    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0]) * (T / 1.0) if T != 1 else np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    # Volatility is defined on quarters of [0, 1]; the last quarter extends to the end.
    edges = np.array([0.0, 0.25, 0.5, 0.75, max(1.0, T)])
    L = np.zeros((Nt, 4))
    for i in range(Nt):
        a = i * dt
        b = (i + 1) * dt if i < Nt - 1 else T
        for k in range(4):
            lo = max(a, edges[k])
            hi = min(b, edges[k + 1])
            if hi > lo:
                L[i, k] = hi - lo
    return L


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    n = int(num_paths)

    # --- per-path volatility draws ---
    j = np.arange(64)
    ugrid = 0.0100 + 0.0055 * j
    w = 2.0 + ((j * j) % 23)
    p = w / w.sum()
    idx = rng.choice(64, size=(n, 4), p=p)
    u = ugrid[idx]

    U = rng.random((n, 4))
    theta = np.sqrt(1.0 - (1.0 - U) ** 0.2)
    s2 = u + 0.10 * theta  # (n, 4) quarterly variances

    # --- time stepping (exact log-GBM step given piecewise-constant variance) ---
    L = _quarter_overlaps(Nt, dt, T)
    logX = np.zeros(n)
    V = np.zeros(n)
    for i in range(Nt):
        var_i = s2 @ L[i]  # integrated variance over this step
        Z = rng.standard_normal(n)
        logX += MU * dt - 0.5 * var_i + np.sqrt(var_i) * Z
        V += var_i
    X = np.exp(logX)

    terminal = np.column_stack([X, V])
    mean = terminal.mean(axis=0)
    var = terminal.var(axis=0, ddof=1)

    # --- hinge: conditional (on the volatility path) Black-Scholes estimator ---
    # Given the volatility draws, log X(T) ~ N(mu T - V/2, V), so
    # E[(X-K)^+ | vol] = e^{mu T} N(d1) - K N(d2).
    sqV = np.sqrt(np.maximum(V, 1e-300))
    fwd = math.exp(MU * T)
    d1 = (math.log(fwd / K_STRIKE) + 0.5 * V) / sqV
    d2 = d1 - sqV
    call = fwd * _ncdf(d1) - K_STRIKE * _ncdf(d2)
    trig = (V >= VSTAR).astype(float)
    hinge = float(np.mean(trig * call))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(mean[0]), float(mean[1])],
        "empirical_variance": [float(var[0]), float(var[1])],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print(r2["empirical_mean"], r2["empirical_variance"], r2["functionals"])
