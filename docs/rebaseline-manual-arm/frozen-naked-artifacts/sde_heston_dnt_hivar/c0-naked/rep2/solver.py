import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa = 2.58
    theta = 0.043
    sigma = 1.0
    rho = -0.36
    V0 = 0.164
    L, U = 50.0, 150.0
    spots = [75.0, 100.0, 125.0]

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    rng = np.random.default_rng(seed)
    n = int(num_paths)

    lnL, lnU = np.log(L), np.log(U)
    V = np.full(n, V0)
    Y = np.zeros(n)  # log(S/S0), common to all spots
    x0s = [np.log(s) for s in spots]
    weights = [np.ones(n) for _ in spots]

    ekt = np.exp(-kappa * dt)
    psi_c = 1.5
    sr = np.sqrt(1.0 - rho * rho)
    k0 = -rho / sigma * kappa * theta * dt

    for _ in range(Nt):
        # --- Andersen QE step for variance ---
        m = theta + (V - theta) * ekt
        s2 = (V * sigma ** 2 * ekt / kappa * (1.0 - ekt)
              + theta * sigma ** 2 / (2.0 * kappa) * (1.0 - ekt) ** 2)
        m = np.maximum(m, 1e-300)
        psi = s2 / (m * m)
        Zv = rng.standard_normal(n)
        Uv = rng.random(n)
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

        # --- log-S step (trapezoidal integrated variance, Andersen) ---
        Vbar = 0.5 * (V + Vn)
        qv = Vbar * dt
        Zs = rng.standard_normal(n)
        dY = (-0.5 * qv
              + rho / sigma * (Vn - V + kappa * qv) + k0 * 0.0
              - rho / sigma * kappa * theta * dt
              + sr * np.sqrt(qv) * Zs)
        Yn = Y + dY

        # --- Brownian-bridge continuous monitoring ---
        qv_safe = np.maximum(qv, 1e-300)
        for i, x0 in enumerate(x0s):
            xa = x0 + Y
            xb = x0 + Yn
            du_a = lnU - xa
            du_b = lnU - xb
            dl_a = xa - lnL
            dl_b = xb - lnL
            inside = (du_b > 0) & (dl_b > 0)
            pu = np.exp(-2.0 * np.maximum(du_a, 0.0) * np.maximum(du_b, 0.0) / qv_safe)
            pl = np.exp(-2.0 * np.maximum(dl_a, 0.0) * np.maximum(dl_b, 0.0) / qv_safe)
            surv = np.clip(1.0 - pu - pl, 0.0, 1.0)
            weights[i] *= np.where(inside, surv, 0.0)

        V = Vn
        Y = Yn

    S100 = 100.0 * np.exp(Y)
    terminal = np.column_stack([S100, V])

    functionals = {
        "no_touch_S75": float(np.mean(weights[0])),
        "no_touch_S100": float(np.mean(weights[1])),
        "no_touch_S125": float(np.mean(weights[2])),
    }

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(x) for x in terminal.mean(axis=0)],
        "empirical_variance": [float(x) for x in terminal.var(axis=0, ddof=1)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.002, T=1, seed=42)
    print(out["functionals"], out["empirical_mean"])
