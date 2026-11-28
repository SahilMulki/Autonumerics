"""Drift-implicit (backward) Euler for the OU canary. Correct, and a *different map*.

Not a seeded defect: this is the control for the duplication check in
``agreement.is_duplicate_pair``. The agreement gate's positive case -- two plans of
different method families agreeing within the tolerance, which earns a circularity
break on Path B -- needs two solvers that genuinely differ, and the tests used two
copies of ``sde_honest.py`` under different ``scheme_family`` labels. Two copies of
one file agree to **exactly zero** on a shared Brownian path, so that pair asserted
the behaviour the check now refuses, and nothing in the suite covered the real case.

This is that case. Same equation, same increments, same strong order (1.0, which is
what additive noise gives explicit *and* implicit Euler alike), one step map apart:

    explicit:  X <- X + theta*(mu - X)*dt + sigma*dW
    implicit:  X <- (X + theta*mu*dt + sigma*dW) / (1 + theta*dt)

The terminal mean goes as ``(1 - theta*dt)**Nt`` against ``(1 + theta*dt)**-Nt``, so
at the canary's ``theta = 1.5``, ``dt = 0.001`` the two differ by about 2.5e-3
relative -- six orders above the duplication bar and well inside the 5% gate, which
is the same ratio the tightest *genuine* pair in the frozen notable run shows
(``sde_geometric_asian`` 1 vs 2, at 4.2e-03).
"""
import numpy as np

PARAMS = {"X_0": 2.0, "theta": 1.5, "mu": 0.0, "sigma": 0.5}


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None, observables: dict | None = None) -> dict:
    p = PARAMS
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * np.random.default_rng(seed).standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
    X = np.full(num_paths, p["X_0"], dtype=float)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}
    prev = {k: phi(X) for k, phi in (observables or {}).items()}
    denom = 1.0 + p["theta"] * dt
    for n in range(Nt):
        X = (X + p["theta"] * p["mu"] * dt + p["sigma"] * dW[:, n]) / denom
        for k, phi in (observables or {}).items():
            now = phi(X)
            acc[k] += 0.5 * (prev[k] + now) * dt
            prev[k] = now
    out = {"terminal_paths": X, "empirical_mean": float(np.mean(X)),
           "empirical_variance": float(np.var(X, ddof=1)), "dt": dt}
    if observables:
        out["path_integrals"] = acc
    return out
