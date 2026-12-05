import math
import numpy as np


KAPPA = 2.58
THETA = 0.043
SIGMA = 1.0
V0 = 0.114
RHO = -0.36
STRIKE = 100.0
SPOTS = (75.0, 100.0, 125.0)


def _norm_cdf(x):
    # Phi(x) = 0.5 * erfc(-x / sqrt(2)); erfc via Numerical Recipes Chebyshev fit (rel err < 1.2e-7)
    y = -x / math.sqrt(2.0)
    z = np.abs(y)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
            t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(-z * z + poly)
    erfc = np.where(y >= 0.0, ans, 2.0 - ans)
    return 0.5 * erfc


def _bs_call(F, K, w):
    # zero-rate Black call with forward F, total variance w
    sw = np.sqrt(np.maximum(w, 1e-300))
    small = w < 1e-14
    sw_safe = np.where(small, 1.0, sw)
    d1 = (np.log(F / K) + 0.5 * w) / sw_safe
    d2 = d1 - sw_safe
    price = F * _norm_cdf(d1) - K * _norm_cdf(d2)
    intrinsic = np.maximum(F - K, 0.0)
    return np.where(small, intrinsic, price)


def _simulate_chunk(rng, n, Nt, dt):
    E = math.exp(-KAPPA * dt)
    c1 = SIGMA * SIGMA * E * (1.0 - E) / KAPPA
    c2 = THETA * SIGMA * SIGMA * (1.0 - E) ** 2 / (2.0 * KAPPA)
    psi_c = 1.5

    V = np.full(n, V0)
    I = np.zeros(n)
    for _ in range(Nt):
        m = THETA + (V - THETA) * E
        s2 = V * c1 + c2
        psi = s2 / (m * m)
        Z = rng.standard_normal(n)
        U = rng.random(n)
        Vn = np.empty(n)

        q = psi <= psi_c
        if q.any():
            pq = psi[q]
            inv = 2.0 / pq
            b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(np.maximum(inv - 1.0, 0.0))
            a = m[q] / (1.0 + b2)
            Vn[q] = a * (np.sqrt(b2) + Z[q]) ** 2
        e = ~q
        if e.any():
            pe = psi[e]
            p = (pe - 1.0) / (pe + 1.0)
            beta = (1.0 - p) / m[e]
            Ue = U[e]
            out = np.zeros(Ue.shape[0])
            pos = Ue > p
            out[pos] = np.log((1.0 - p[pos]) / (1.0 - Ue[pos])) / beta[pos]
            Vn[e] = out

        I += 0.5 * (V + Vn) * dt
        V = Vn
    return V, I


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    chunk = 250000
    xi_all = np.empty(num_paths)
    w_all = np.empty(num_paths)
    VT_all = np.empty(num_paths)

    start = 0
    while start < num_paths:
        n = min(chunk, num_paths - start)
        VT, I = _simulate_chunk(rng, n, Nt, dt)
        logxi = (RHO / SIGMA) * (VT - V0 - KAPPA * THETA * T + KAPPA * I) - 0.5 * RHO * RHO * I
        xi_all[start:start + n] = np.exp(logxi)
        w_all[start:start + n] = (1.0 - RHO * RHO) * I
        VT_all[start:start + n] = VT
        start += n

    # Conditional (mixing) Monte Carlo with control variate on xi (E[xi] = 1)
    xi_c = xi_all - xi_all.mean()
    var_xi = np.dot(xi_c, xi_c)
    functionals = {}
    for S0 in SPOTS:
        C = _bs_call(S0 * xi_all, STRIKE, w_all)
        b = np.dot(C - C.mean(), xi_c) / var_xi if var_xi > 0 else 0.0
        est = C.mean() - b * (xi_all.mean() - 1.0)
        key = "price_S%d" % int(S0)
        functionals[key] = float(est)

    # Terminal S for S0 = 100: sample the conditional lognormal
    Zp = rng.standard_normal(num_paths)
    ST = 100.0 * xi_all * np.exp(-0.5 * w_all + np.sqrt(w_all) * Zp)

    terminal = np.column_stack([ST, VT_all])
    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in terminal.mean(axis=0)],
        "empirical_variance": [float(v) for v in terminal.var(axis=0, ddof=1)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=200000, dt=0.002, T=1, seed=42)
    print(out["functionals"], out["empirical_mean"])
