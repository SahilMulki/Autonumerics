import numpy as np


def _erf(x):
    # Abramowitz-Stegun 7.1.26 (abs error < 1.5e-7)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
           + t * (-1.453152027 + t * 1.061405429))))
    return s * (1.0 - poly * np.exp(-a * a))


def _ncdf(x):
    return 0.5 * (1.0 + _erf(x / np.sqrt(2.0)))


def _bs_call(F, K, v):
    sv = np.sqrt(np.maximum(v, 1e-300))
    d1 = (np.log(F / K) + 0.5 * v) / sv
    d2 = d1 - sv
    return F * _ncdf(d1) - K * _ncdf(d2)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa, theta, sigma, V0, rho = 2.58, 0.043, 1.0, 0.114, -0.36
    K = 100.0
    spots = (75.0, 100.0, 125.0)

    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)

    ekdt = np.exp(-kappa * dt)
    c1 = sigma ** 2 * ekdt * (1.0 - ekdt) / kappa
    c2 = theta * sigma ** 2 * (1.0 - ekdt) ** 2 / (2.0 * kappa)
    psi_c = 1.5
    rho_c = np.sqrt(1.0 - rho * rho)

    S_term = np.empty(num_paths)
    V_term = np.empty(num_paths)

    # accumulators per spot: sum C, sum C^2, sum C*xi ; and shared sum xi, xi^2
    sC = {s: 0.0 for s in spots}
    sCC = {s: 0.0 for s in spots}
    sCX = {s: 0.0 for s in spots}
    sX = 0.0
    sXX = 0.0

    chunk = 200000
    start = 0
    while start < num_paths:
        n = min(chunk, num_paths - start)
        V = np.full(n, V0)
        I = np.zeros(n)
        for _ in range(Nt):
            Z = rng.standard_normal(n)
            U = rng.random(n)
            m = theta + (V - theta) * ekdt
            s2 = V * c1 + c2
            psi = s2 / (m * m)
            Vn = np.empty(n)
            low = psi <= psi_c
            if np.any(low):
                pl = psi[low]
                ip = 2.0 / pl
                b2 = ip - 1.0 + np.sqrt(ip) * np.sqrt(np.maximum(ip - 1.0, 0.0))
                a = m[low] / (1.0 + b2)
                Vn[low] = a * (np.sqrt(b2) + Z[low]) ** 2
            high = ~low
            if np.any(high):
                ph = psi[high]
                p = (ph - 1.0) / (ph + 1.0)
                beta = (1.0 - p) / m[high]
                u = U[high]
                val = np.zeros_like(u)
                pos = u > p
                val[pos] = np.log((1.0 - p[pos]) / (1.0 - u[pos])) / beta[pos]
                Vn[high] = val
            I += 0.5 * dt * (V + Vn)
            V = Vn

        # integral of sqrt(V) dW2 from the CIR dynamics
        intSdW = (V - V0 - kappa * theta * T + kappa * I) / sigma
        xi = np.exp(rho * intSdW - 0.5 * rho * rho * I)
        vres = (1.0 - rho * rho) * I

        sX += xi.sum()
        sXX += (xi * xi).sum()
        for s in spots:
            C = _bs_call(s * xi, K, vres)
            sC[s] += C.sum()
            sCC[s] += (C * C).sum()
            sCX[s] += (C * xi).sum()

        Zs = rng.standard_normal(n)
        S_term[start:start + n] = 100.0 * xi * np.exp(
            rho_c * np.sqrt(I) * Zs - 0.5 * vres)
        V_term[start:start + n] = V
        start += n

    N = float(num_paths)
    mX = sX / N
    varX = sXX / N - mX * mX
    prices = {}
    for s in spots:
        mC = sC[s] / N
        cov = sCX[s] / N - mC * mX
        b = cov / varX if varX > 0 else 0.0
        prices[s] = float(mC - b * (mX - 1.0))

    tp = np.column_stack([S_term, V_term])
    return {
        "terminal_paths": tp,
        "empirical_mean": [float(x) for x in tp.mean(axis=0)],
        "empirical_variance": [float(x) for x in tp.var(axis=0, ddof=1)],
        "functionals": {
            "price_S75": prices[75.0],
            "price_S100": prices[100.0],
            "price_S125": prices[125.0],
        },
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=200000, dt=0.002, T=1, seed=42)
    print(r["functionals"], r["empirical_mean"])
