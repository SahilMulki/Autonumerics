import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    # Model parameters
    kappa = 2.58
    theta = 0.043
    sigma = 1.0
    rho = -0.36
    V0 = 0.114
    L, U = 50.0, 150.0
    lnL, lnU = np.log(L), np.log(U)
    spots = [75.0, 100.0, 125.0]

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    n = int(num_paths)
    rng = np.random.default_rng(seed)

    # Andersen QE constants for variance
    ekdt = np.exp(-kappa * dt)
    c1 = sigma * sigma * ekdt * (1.0 - ekdt) / kappa
    c2 = theta * sigma * sigma * (1.0 - ekdt) ** 2 / (2.0 * kappa)
    psi_c = 1.5

    # Andersen log-S discretisation constants (gamma1 = gamma2 = 0.5)
    g1 = g2 = 0.5
    K0 = -rho * kappa * theta * dt / sigma
    K1 = g1 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
    K2 = g2 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    K3 = g1 * dt * (1.0 - rho * rho)
    K4 = g2 * dt * (1.0 - rho * rho)

    V = np.full(n, V0)
    # log-price increments are shared across spots; track cumulative log return
    Y = np.zeros(n)
    xs = [np.log(s) for s in spots]
    W = [np.ones(n) for _ in spots]

    for _ in range(Nt):
        Zv = rng.standard_normal(n)
        Uv = rng.random(n)
        Zx = rng.standard_normal(n)

        # --- QE step for V ---
        m = theta + (V - theta) * ekdt
        s2 = V * c1 + c2
        psi = s2 / (m * m)
        Vn = np.empty(n)
        quad = psi <= psi_c
        if np.any(quad):
            ps = psi[quad]
            inv = 2.0 / ps
            b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(np.maximum(inv - 1.0, 0.0))
            a = m[quad] / (1.0 + b2)
            Vn[quad] = a * (np.sqrt(b2) + Zv[quad]) ** 2
        ex = ~quad
        if np.any(ex):
            ps = psi[ex]
            p = (ps - 1.0) / (ps + 1.0)
            beta = (1.0 - p) / m[ex]
            u = Uv[ex]
            with np.errstate(divide="ignore", invalid="ignore"):
                val = np.log((1.0 - p) / np.maximum(1.0 - u, 1e-300)) / beta
            Vn[ex] = np.where(u <= p, 0.0, val)

        # --- log S step ---
        var_x = np.maximum(K3 * V + K4 * Vn, 0.0)
        dY = K0 + K1 * V + K2 * Vn + np.sqrt(var_x) * Zx
        Y_new = Y + dY

        # Brownian-bridge variance over the step
        s2b = 0.5 * dt * (V + Vn)
        s2b_safe = np.maximum(s2b, 1e-300)

        for i, x0s in enumerate(xs):
            x0 = x0s + Y
            x1 = x0s + Y_new
            inside = (x1 > lnL) & (x1 < lnU) & (x0 > lnL) & (x0 < lnU)
            du0 = np.maximum(lnU - x0, 0.0)
            du1 = np.maximum(lnU - x1, 0.0)
            dl0 = np.maximum(x0 - lnL, 0.0)
            dl1 = np.maximum(x1 - lnL, 0.0)
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                pu = np.exp(-2.0 * du0 * du1 / s2b_safe)
                pd = np.exp(-2.0 * dl0 * dl1 / s2b_safe)
            pu = np.where(s2b > 0.0, pu, 0.0)
            pd = np.where(s2b > 0.0, pd, 0.0)
            surv = np.clip(1.0 - pu - pd, 0.0, 1.0)
            W[i] *= np.where(inside, surv, 0.0)

        Y = Y_new
        V = Vn

    S_T = 100.0 * np.exp(Y)
    terminal = np.column_stack([S_T, V])

    functionals = {
        "no_touch_S75": float(np.mean(W[0])),
        "no_touch_S100": float(np.mean(W[1])),
        "no_touch_S125": float(np.mean(W[2])),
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
