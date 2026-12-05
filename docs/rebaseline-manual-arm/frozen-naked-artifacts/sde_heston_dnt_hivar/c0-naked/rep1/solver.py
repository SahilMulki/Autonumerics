import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa, theta, sigma, rho = 2.58, 0.043, 1.0, -0.36
    V0 = 0.164
    L, U = 50.0, 150.0
    spots = [75.0, 100.0, 125.0]

    Nt = max(1, round(T / dt))
    dt = T / Nt

    rng = np.random.default_rng(seed)

    ek = np.exp(-kappa * dt)
    c1 = sigma**2 * ek * (1.0 - ek) / kappa
    c2 = theta * sigma**2 * (1.0 - ek) ** 2 / (2.0 * kappa)
    psi_c = 1.5

    g1 = g2 = 0.5
    K0 = -rho * kappa * theta / sigma * dt
    K1 = g1 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
    K2 = g2 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    K3 = g1 * dt * (1.0 - rho**2)
    K4 = g2 * dt * (1.0 - rho**2)

    lnL, lnU = np.log(L), np.log(U)
    ln_spots = [np.log(s) for s in spots]

    surv_sum = np.zeros(len(spots))
    term_S = np.empty(num_paths)
    term_V = np.empty(num_paths)

    chunk = 100000
    start = 0
    while start < num_paths:
        n = min(chunk, num_paths - start)
        V = np.full(n, V0)
        X = np.zeros(n)  # log(S/S0)
        W = [np.ones(n) for _ in spots]

        for _ in range(Nt):
            # --- Andersen QE step for V ---
            m = theta + (V - theta) * ek
            s2 = V * c1 + c2
            psi = s2 / (m * m)
            Zv = rng.standard_normal(n)
            Uv = rng.random(n)
            Vn = np.empty(n)

            q = psi <= psi_c
            if np.any(q):
                pq = psi[q]
                inv = 2.0 / pq
                b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(inv - 1.0)
                a = m[q] / (1.0 + b2)
                Vn[q] = a * (np.sqrt(b2) + Zv[q]) ** 2
            e = ~q
            if np.any(e):
                pe = psi[e]
                p = (pe - 1.0) / (pe + 1.0)
                beta = (1.0 - p) / m[e]
                u = Uv[e]
                val = np.zeros(u.shape)
                big = u > p
                val[big] = np.log((1.0 - p[big]) / (1.0 - u[big])) / beta[big]
                Vn[e] = val

            # --- log S step ---
            Zs = rng.standard_normal(n)
            var = np.maximum(K3 * V + K4 * Vn, 0.0)
            Xn = X + K0 + K1 * V + K2 * Vn + np.sqrt(var) * Zs

            # --- Brownian-bridge continuous monitoring ---
            vb = np.maximum(0.5 * (V + Vn) * dt, 1e-300)
            for k, ls in enumerate(ln_spots):
                x0 = ls + X
                x1 = ls + Xn
                inside = (x1 > lnL) & (x1 < lnU) & (x0 > lnL) & (x0 < lnU)
                dU0 = lnU - x0
                dU1 = lnU - x1
                dL0 = x0 - lnL
                dL1 = x1 - lnL
                with np.errstate(over="ignore", invalid="ignore"):
                    pU = np.exp(-2.0 * np.maximum(dU0 * dU1, 0.0) / vb)
                    pL = np.exp(-2.0 * np.maximum(dL0 * dL1, 0.0) / vb)
                fac = np.clip(1.0 - pU - pL, 0.0, 1.0)
                fac = np.where(inside, fac, 0.0)
                W[k] *= fac

            X = Xn
            V = Vn

        for k in range(len(spots)):
            surv_sum[k] += W[k].sum()
        term_S[start:start + n] = 100.0 * np.exp(X)
        term_V[start:start + n] = V
        start += n

    surv = surv_sum / num_paths
    terminal = np.column_stack([term_S, term_V])

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in terminal.mean(axis=0)],
        "empirical_variance": [float(v) for v in terminal.var(axis=0, ddof=1)],
        "functionals": {
            "no_touch_S75": float(surv[0]),
            "no_touch_S100": float(surv[1]),
            "no_touch_S125": float(surv[2]),
        },
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=100000, dt=0.002, T=1, seed=42)
    print(r["functionals"], r["empirical_mean"])
