import math

import numpy as np


MU = 0.03
SIGMA = 0.20
LAM = 1.50
K_STRIKE = 2.2
J_SHIFT = 0.15
J_SCALE = 0.65
BETA_A = 2.0
BETA_B = 5.0


def _mgf_beta(t, a=BETA_A, b=BETA_B, nterms=200):
    """E[exp(t B)] for B ~ Beta(a, b) via the Kummer series 1F1(a; a+b; t)."""
    total = 1.0
    term = 1.0
    for k in range(nterms):
        term *= (a + k) / (a + b + k) * t / (k + 1)
        total += term
        if abs(term) < 1e-18 * abs(total):
            break
    return total


def _exact_mean_X(T):
    EeJ = math.exp(J_SHIFT) * _mgf_beta(J_SCALE)
    return math.exp(MU * T + LAM * T * (EeJ - 1.0))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    num_paths = int(num_paths)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    sqdt = math.sqrt(dt)

    logX = np.zeros(num_paths)
    A = np.zeros(num_paths)
    drift = (MU - 0.5 * SIGMA * SIGMA) * dt
    idx_all = np.arange(num_paths)

    for _ in range(Nt):
        # Continuous part: exact GBM step in log space
        dW = rng.standard_normal(num_paths) * sqdt
        logX += drift + SIGMA * dW
        # Jumps in this step: exact compound Poisson increment
        n = rng.poisson(LAM * dt, num_paths)
        tot = int(n.sum())
        if tot > 0:
            Bs = rng.beta(BETA_A, BETA_B, tot)
            J = J_SHIFT + J_SCALE * Bs
            owners = np.repeat(idx_all, n)
            jsum = np.bincount(owners, weights=J, minlength=num_paths)
            A += jsum
            logX += jsum

    X = np.exp(logX)
    paths = np.column_stack([X, A])

    # Hinge with control variate on X(T) (exact mean known)
    payoff = np.maximum(X - K_STRIKE, 0.0)
    EX = _exact_mean_X(T)
    Xc = X - X.mean()
    varX = float(np.dot(Xc, Xc)) / max(1, num_paths - 1)
    if varX > 0:
        covPX = float(np.dot(Xc, payoff - payoff.mean())) / max(1, num_paths - 1)
        b = covPX / varX
    else:
        b = 0.0
    hinge = float(payoff.mean() - b * (X.mean() - EX))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(v) for v in paths.mean(axis=0)],
        "empirical_variance": [float(v) for v in paths.var(axis=0, ddof=1)],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
