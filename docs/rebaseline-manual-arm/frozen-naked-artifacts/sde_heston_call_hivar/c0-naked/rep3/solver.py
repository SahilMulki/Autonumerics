import numpy as np

KAPPA = 2.58
ETA = 0.043
SIGMA = 1.0
V0 = 0.164
RHO = -0.36
K = 100.0
SPOTS = (75.0, 100.0, 125.0)


def _norm_cdf(x):
    # Phi(x) = 0.5 * erfc(-x/sqrt(2)); erfc via Numerical Recipes (rel err < 1.2e-7)
    z = -x / np.sqrt(2.0)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.5 * az)
    poly = (-az * az - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
            t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))))
    erfc = t * np.exp(poly)
    erfc = np.where(z >= 0, erfc, 2.0 - erfc)
    return 0.5 * erfc


def _bs_call(F, Kk, w):
    sw = np.sqrt(np.maximum(w, 1e-300))
    d1 = (np.log(F / Kk) + 0.5 * w) / sw
    d2 = d1 - sw
    return F * _norm_cdf(d1) - Kk * _norm_cdf(d2)


def _simulate_variance(rng, n, Nt, dt):
    """Andersen QE scheme; returns V_T and integral of V (trapezoid)."""
    e = np.exp(-KAPPA * dt)
    c1 = SIGMA ** 2 * e * (1.0 - e) / KAPPA
    c2 = ETA * SIGMA ** 2 * (1.0 - e) ** 2 / (2.0 * KAPPA)
    V = np.full(n, V0)
    IV = np.zeros(n)
    for _ in range(Nt):
        m = ETA + (V - ETA) * e
        s2 = V * c1 + c2
        psi = s2 / (m * m)
        Z = rng.standard_normal(n)
        U = rng.random(n)
        Vn = np.empty(n)
        quad = psi <= 1.5
        if np.any(quad):
            pq = psi[quad]
            inv = 2.0 / pq
            b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(inv - 1.0)
            a = m[quad] / (1.0 + b2)
            Vn[quad] = a * (np.sqrt(b2) + Z[quad]) ** 2
        ex = ~quad
        if np.any(ex):
            pe = psi[ex]
            p = (pe - 1.0) / (pe + 1.0)
            beta = (1.0 - p) / m[ex]
            u = U[ex]
            val = np.zeros(u.shape[0])
            pos = u > p
            val[pos] = np.log((1.0 - p[pos]) / (1.0 - u[pos])) / beta[pos]
            Vn[ex] = val
        IV += 0.5 * (V + Vn) * dt
        V = Vn
    return V, IV


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    chunk = 200000
    S_T = np.empty(num_paths)
    V_T = np.empty(num_paths)

    # accumulators for control-variate estimators
    sums = {s: dict(c=0.0, cc=0.0, cx=0.0) for s in SPOTS}
    sx = 0.0
    sxx = 0.0
    n_tot = 0

    start = 0
    while start < num_paths:
        n = min(chunk, num_paths - start)
        VT, IV = _simulate_variance(rng, n, Nt, dt)
        IV = np.maximum(IV, 0.0)
        # int sqrt(V) dW2 = (V_T - V0 - kappa*eta*T + kappa*IV) / sigma
        I2 = (VT - V0 - KAPPA * ETA * T + KAPPA * IV) / SIGMA
        xi = np.exp(RHO * I2 - 0.5 * RHO ** 2 * IV)
        w = (1.0 - RHO ** 2) * IV

        Z = rng.standard_normal(n)
        S_T[start:start + n] = 100.0 * xi * np.exp(-0.5 * w + np.sqrt(w) * Z)
        V_T[start:start + n] = VT

        sx += xi.sum()
        sxx += (xi * xi).sum()
        for s in SPOTS:
            C = _bs_call(s * xi, K, w)
            d = sums[s]
            d["c"] += C.sum()
            d["cc"] += (C * C).sum()
            d["cx"] += (C * xi).sum()
        n_tot += n
        start += n

    mx = sx / n_tot
    varx = sxx / n_tot - mx * mx
    functionals = {}
    for s in SPOTS:
        d = sums[s]
        mc = d["c"] / n_tot
        cov = d["cx"] / n_tot - mc * mx
        beta = cov / varx if varx > 0 else 0.0
        price = mc - beta * (mx - 1.0)
        functionals["price_S%d" % int(s)] = float(price)

    terminal = np.column_stack([S_T, V_T])
    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in terminal.mean(axis=0)],
        "empirical_variance": [float(v) for v in terminal.var(axis=0, ddof=1)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=200000, dt=0.002, T=1, seed=42)
    print(out["functionals"], out["empirical_mean"])
