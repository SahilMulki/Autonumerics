import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    kappa, theta, sigma, rho, v0 = 2.58, 0.043, 1.0, -0.36, 0.114
    L, U = 50.0, 150.0
    spots = (75.0, 100.0, 125.0)

    N = int(num_paths)
    V = np.full(N, v0)
    X = np.zeros(N)  # log(S/S0), common to all spots

    lo = [np.log(L / s0) for s0 in spots]
    hi = [np.log(U / s0) for s0 in spots]
    W = [np.ones(N) for _ in spots]

    # Andersen QE constants
    e = np.exp(-kappa * dt)
    c1 = sigma**2 * e * (1.0 - e) / kappa
    c2 = theta * sigma**2 * (1.0 - e) ** 2 / (2.0 * kappa)
    psi_c = 1.5
    g1 = g2 = 0.5
    K0 = -rho * kappa * theta / sigma * dt
    K1 = g1 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
    K2 = g2 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    K3 = g1 * dt * (1.0 - rho**2)
    K4 = g2 * dt * (1.0 - rho**2)

    for _ in range(Nt):
        Zv = rng.standard_normal(N)
        Uv = rng.random(N)
        Zs = rng.standard_normal(N)

        m = theta + (V - theta) * e
        s2 = V * c1 + c2
        psi = s2 / (m * m)
        Vn = np.empty(N)

        q = psi <= psi_c
        if np.any(q):
            pq = psi[q]
            inv = 2.0 / pq
            b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(inv - 1.0)
            a = m[q] / (1.0 + b2)
            Vn[q] = a * (np.sqrt(b2) + Zv[q]) ** 2
        r = ~q
        if np.any(r):
            pr = psi[r]
            p = (pr - 1.0) / (pr + 1.0)
            beta = (1.0 - p) / m[r]
            u = Uv[r]
            out = np.zeros(u.shape)
            pos = u > p
            out[pos] = np.log((1.0 - p[pos]) / (1.0 - u[pos])) / beta[pos]
            Vn[r] = out

        var_inc = np.maximum(K3 * V + K4 * Vn, 0.0)
        Xn = X + K0 + K1 * V + K2 * Vn + np.sqrt(var_inc) * Zs

        # Brownian-bridge continuous-monitoring correction
        s2b = np.maximum(0.5 * (V + Vn) * dt, 1e-300)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for k in range(len(spots)):
                dl0 = X - lo[k]
                dl1 = Xn - lo[k]
                du0 = hi[k] - X
                du1 = hi[k] - Xn
                inside = (dl1 > 0) & (du1 > 0)
                pl = 1.0 - np.exp(-2.0 * np.maximum(dl0, 0) * np.maximum(dl1, 0) / s2b)
                pu = 1.0 - np.exp(-2.0 * np.maximum(du0, 0) * np.maximum(du1, 0) / s2b)
                ps = np.clip(pl * pu, 0.0, 1.0)
                ps = np.where(inside, ps, 0.0)
                W[k] *= ps

        X = Xn
        V = Vn

    S_T = 100.0 * np.exp(X)
    paths = np.column_stack([S_T, V])

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(v) for v in paths.mean(axis=0)],
        "empirical_variance": [float(v) for v in paths.var(axis=0, ddof=1)],
        "functionals": {
            "no_touch_S75": float(W[0].mean()),
            "no_touch_S100": float(W[1].mean()),
            "no_touch_S125": float(W[2].mean()),
        },
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=100000, dt=0.002, T=1, seed=42)
    print(res["functionals"], res["empirical_mean"])
