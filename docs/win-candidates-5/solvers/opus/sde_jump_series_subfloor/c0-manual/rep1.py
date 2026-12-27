import math

import numpy as np

# Problem parameters
_MU = 0.03
_SIGMA = 0.20
_LAM = 0.30
_J_LO = 0.15
_J_SPAN = 0.65
_BETA_A = 2.0
_BETA_B = 5.0
_X0 = 1.0
_K = 16.0


def _erfc(x):
    """Vectorised complementary error function (Numerical Recipes erfcc,
    fractional error < 1.2e-7 everywhere, including the tails)."""
    x = np.asarray(x, dtype=float)
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (
        0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (
            -1.13520398 + t * (1.48851587 + t * (
                -0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(poly)
    return np.where(x >= 0.0, ans, 2.0 - ans)


def _norm_cdf(d):
    return 0.5 * _erfc(-np.asarray(d, dtype=float) / math.sqrt(2.0))


def _cond_hinge(a, T):
    """E[(X_T - K)^+ | A_T = a]: given the jump total, log X_T is Gaussian
    with mean log X0 + (mu - sigma^2/2) T + a and std sigma sqrt(T)."""
    s = _SIGMA * math.sqrt(T)
    m = math.log(_X0) + (_MU - 0.5 * _SIGMA ** 2) * T + np.asarray(a, dtype=float)
    d2 = (m - math.log(_K)) / s
    d1 = d2 + s
    val = np.exp(m + 0.5 * s * s) * _norm_cdf(d1) - _K * _norm_cdf(d2)
    return np.maximum(val, 0.0)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    P = int(num_paths)

    # ---- Terminal state: exact sampling, step by step -------------------
    # Between jumps X is GBM (exact lognormal transition); jumps multiply X
    # by e^J. So X_T = X0 exp((mu - sigma^2/2) T + sigma W_T + A_T) exactly.
    W = np.zeros(P)
    counts = np.zeros(P, dtype=np.int64)
    sqdt = math.sqrt(dt)
    for _ in range(Nt):
        W += sqdt * rng.standard_normal(P)
        counts += rng.poisson(_LAM * dt, P)

    total = int(counts.sum())
    if total > 0:
        J = _J_LO + _J_SPAN * rng.beta(_BETA_A, _BETA_B, total)
        idx = np.repeat(np.arange(P), counts)
        A = np.bincount(idx, weights=J, minlength=P).astype(float)
    else:
        A = np.zeros(P)

    X = _X0 * np.exp((_MU - 0.5 * _SIGMA ** 2) * T + _SIGMA * W + A)
    paths = np.column_stack([X, A])

    # ---- Hinge: conditional Monte Carlo, stratified on the jump count -----
    # The strike K = 16 is only reached on paths with ~5+ jumps (probability
    # ~1e-5), so a naive payoff average is useless. Condition on N(T) = n
    # (Poisson weights known exactly) and on the jump total A (sampled); the
    # Brownian part is then integrated out in closed form (Black-Scholes).
    lamT = _LAM * T
    nmax = int(max(30, math.ceil(lamT + 10.0 * math.sqrt(lamT) + 30)))
    M = P
    pmf = math.exp(-lamT)
    hinge = pmf * float(_cond_hinge(0.0, T))
    var_h = 0.0
    S = np.zeros(M)
    for n in range(1, nmax + 1):
        pmf *= lamT / n
        S += _J_LO + _J_SPAN * rng.beta(_BETA_A, _BETA_B, M)
        if pmf < 1e-300:
            break
        h = _cond_hinge(S, T)
        hinge += pmf * float(np.mean(h))
        var_h += pmf * pmf * float(np.var(h, ddof=1)) / M

    mean = [float(np.mean(paths[:, i])) for i in range(2)]
    var = [float(np.var(paths[:, i], ddof=1)) for i in range(2)]

    return {
        "terminal_paths": paths,
        "empirical_mean": mean,
        "empirical_variance": var,
        "functionals": {"hinge": float(hinge)},
        "functional_se": {"hinge": float(math.sqrt(max(var_h, 0.0)))},
        "num_paths": P,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    for n in (400000, 100000):
        r = solve_sde(num_paths=n, dt=0.04, T=1, seed=42)
        print(n, r["empirical_mean"], r["empirical_variance"],
              r["functionals"], r["functional_se"])
