import math

import numpy as np

# Model parameters
_X0 = 1.0
_MU = 0.03
_SIGMA = 0.20
_LAM = 0.30
_J_LO = 0.15
_J_SCALE = 0.65
_BETA_A = 2.0
_BETA_B = 5.0
_K = 16.0
_N_CAP = 40


def _erfc_pos(z):
    # Numerical Recipes erfcc: fractional error < 1.2e-7 everywhere, z >= 0
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
            + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398
            + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    return t * np.exp(-z * z + poly)


def _ncdf(x):
    x = np.asarray(x, dtype=float)
    z = np.abs(x) / math.sqrt(2.0)
    half_erfc = 0.5 * _erfc_pos(z)
    return np.where(x >= 0.0, 1.0 - half_erfc, half_erfc)


def _cond_hinge(S, T):
    """E[(X_T - K)^+ | sum of log-jumps = S]: the Brownian part integrated out
    exactly (lognormal), i.e. a Black-Scholes-type formula with forward e^{S+mu T}."""
    sT = _SIGMA * math.sqrt(T)
    F = np.exp(S + _MU * T) * _X0
    d1 = (np.log(F / _K)) / sT + 0.5 * sT
    d2 = d1 - sT
    c = F * _ncdf(d1) - _K * _ncdf(d2)
    return np.maximum(c, 0.0)


def _poisson_pmf(n, m):
    return math.exp(-m + n * math.log(m) - math.lgamma(n + 1)) if m > 0 else (1.0 if n == 0 else 0.0)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)
    m = _LAM * T

    # ---------------- terminal paths (exact in law) ----------------
    # Continuous part: exact log-space GBM stepping with the Brownian increments.
    logX = np.full(num_paths, math.log(_X0))
    drift = (_MU - 0.5 * _SIGMA ** 2) * dt
    sq = math.sqrt(dt)
    for _ in range(Nt):
        logX += drift + _SIGMA * sq * rng.standard_normal(num_paths)

    # Jump counts: stratified Poisson draws (exact marginal law, reduced noise).
    pmf = np.array([_poisson_pmf(n, m) for n in range(_N_CAP + 1)])
    cdf = np.cumsum(pmf)
    u = (rng.permutation(num_paths) + rng.random(num_paths)) / num_paths
    N = np.searchsorted(cdf, u, side="right")
    N = np.minimum(N, _N_CAP)

    total = int(N.sum())
    J = _J_LO + _J_SCALE * rng.beta(_BETA_A, _BETA_B, size=total)
    idx = np.repeat(np.arange(num_paths), N)
    A = np.bincount(idx, weights=J, minlength=num_paths).astype(float)

    # Multiplicative jumps commute with the GBM flow: X_T = GBM_T * exp(sum J).
    X = np.exp(logX + A)
    paths = np.column_stack([X, A])

    # ---------------- hinge: conditional MC, stratified on jump count ----------------
    # hinge = sum_n P(N=n) E[ C(S_n) ],  S_n = sum of n log-jumps,
    # with the Brownian part integrated out analytically and E[C(S_n)] estimated by MC.
    hinge = 0.0
    hinge_var = 0.0
    M = int(num_paths)
    chunk = 200000
    for n in range(0, _N_CAP + 1):
        p_n = _poisson_pmf(n, m)
        # Upper bound on this stratum's contribution: p_n * E[X_T | S = 0.8 n]
        bound = p_n * math.exp(0.80 * n + _MU * T) * _X0
        if n > 10 and bound < 1e-9 * max(hinge, 1e-300):
            break
        if n == 0:
            c0 = float(_cond_hinge(np.zeros(1), T)[0])
            hinge += p_n * c0
            continue
        s1 = 0.0
        s2 = 0.0
        done = 0
        rows = max(1, chunk // max(1, n) * 4)
        while done < M:
            b = min(rows, M - done)
            S = (_J_LO * n + _J_SCALE * rng.beta(_BETA_A, _BETA_B, size=(b, n)).sum(axis=1))
            c = _cond_hinge(S, T)
            s1 += float(c.sum())
            s2 += float((c * c).sum())
            done += b
        mean_c = s1 / M
        var_c = max(s2 / M - mean_c * mean_c, 0.0) * M / max(M - 1, 1)
        hinge += p_n * mean_c
        hinge_var += p_n * p_n * var_c / M

    out = {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(X)), float(np.mean(A))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(A, ddof=1))],
        "functionals": {"hinge": float(hinge)},
        "functional_se": {"hinge": float(math.sqrt(hinge_var))},
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    return out


if __name__ == "__main__":
    r = solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)
    print("mean:", r["empirical_mean"])
    print("var:", r["empirical_variance"])
    print("hinge:", r["functionals"]["hinge"], "+/-", r["functional_se"]["hinge"])
