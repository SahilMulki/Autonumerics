import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa = 2.58
    theta = 0.043
    sigma = 1.0
    rho = -0.36
    V0 = 0.164
    spots = (75.0, 100.0, 125.0)
    lo, hi = 50.0, 150.0

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    rng = np.random.default_rng(seed)
    n = int(num_paths)

    # Andersen QE constants
    e = np.exp(-kappa * dt)
    c1 = sigma * sigma * e * (1.0 - e) / kappa
    c2 = theta * sigma * sigma * (1.0 - e) ** 2 / (2.0 * kappa)
    psi_c = 1.5
    g1 = g2 = 0.5
    K0 = -rho * kappa * theta * dt / sigma
    K1 = g1 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
    K2 = g2 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    K3 = g1 * dt * (1.0 - rho * rho)
    K4 = g2 * dt * (1.0 - rho * rho)

    bU = np.log(hi)
    bL = np.log(lo)
    x0s = [np.log(s) for s in spots]

    V = np.full(n, V0)
    X = np.zeros(n)  # common log-increment
    W = [np.ones(n) for _ in spots]

    for _ in range(Nt):
        Zv = rng.standard_normal(n)
        Uv = rng.random(n)
        Zs = rng.standard_normal(n)

        m = theta + (V - theta) * e
        s2 = V * c1 + c2
        psi = s2 / (m * m)

        Vn = np.empty(n)
        low = psi <= psi_c
        if np.any(low):
            ps = psi[low]
            inv = 2.0 / ps
            b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(np.maximum(inv - 1.0, 0.0))
            a = m[low] / (1.0 + b2)
            Vn[low] = a * (np.sqrt(b2) + Zv[low]) ** 2
        high = ~low
        if np.any(high):
            ps = psi[high]
            p = (ps - 1.0) / (ps + 1.0)
            beta = (1.0 - p) / m[high]
            u = Uv[high]
            val = np.zeros_like(u)
            pos = u > p
            val[pos] = np.log((1.0 - p[pos]) / (1.0 - u[pos])) / beta[pos]
            Vn[high] = val

        var_inc = np.maximum(K3 * V + K4 * Vn, 0.0)
        Xn = X + K0 + K1 * V + K2 * Vn + np.sqrt(var_inc) * Zs

        # local variance for Brownian-bridge crossing probability
        vdt = 0.5 * (V + Vn) * dt
        inv_vdt = np.where(vdt > 1e-300, 1.0 / np.maximum(vdt, 1e-300), np.inf)

        for k, x0 in enumerate(x0s):
            xa = x0 + X
            xb = x0 + Xn
            inside = (xb < bU) & (xb > bL)
            du_a = bU - xa
            du_b = bU - xb
            dl_a = xa - bL
            dl_b = xb - bL
            with np.errstate(invalid="ignore", over="ignore"):
                pu = np.exp(-2.0 * np.maximum(du_a * du_b, 0.0) * inv_vdt)
                pl = np.exp(-2.0 * np.maximum(dl_a * dl_b, 0.0) * inv_vdt)
            pu = np.nan_to_num(pu, nan=0.0)
            pl = np.nan_to_num(pl, nan=0.0)
            fac = (1.0 - pu) * (1.0 - pl)
            W[k] *= np.where(inside, fac, 0.0)

        X = Xn
        V = Vn

    S_T = 100.0 * np.exp(X)
    terminal = np.column_stack([S_T, V])

    functionals = {
        "no_touch_S75": float(np.mean(W[0])),
        "no_touch_S100": float(np.mean(W[1])),
        "no_touch_S125": float(np.mean(W[2])),
    }

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in terminal.mean(axis=0)],
        "empirical_variance": [float(v) for v in terminal.var(axis=0, ddof=1)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.002, T=1, seed=42)
    print(out["functionals"], out["empirical_mean"])
