import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    # Model parameters
    kappa = 2.58
    theta = 0.043
    sigma = 1.0
    rho = -0.36
    V0 = 0.114
    spots = (75.0, 100.0, 125.0)
    L_bar, U_bar = 50.0, 150.0

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    n = int(num_paths)

    rng = np.random.default_rng(seed)

    # QE constants (Andersen)
    ekdt = np.exp(-kappa * dt)
    c1 = sigma * sigma * ekdt * (1.0 - ekdt) / kappa
    c2 = theta * sigma * sigma * (1.0 - ekdt) ** 2 / (2.0 * kappa)
    psi_c = 1.5

    # log-S discretisation constants (gamma1 = gamma2 = 1/2)
    g1 = 0.5
    g2 = 0.5
    K0 = -rho * kappa * theta / sigma * dt
    K1 = g1 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
    K2 = g2 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    K3 = g1 * dt * (1.0 - rho * rho)
    K4 = g2 * dt * (1.0 - rho * rho)

    # X = log(S/S0), shared across spots
    X = np.zeros(n)
    V = np.full(n, V0)

    lows = [np.log(L_bar / s0) for s0 in spots]
    highs = [np.log(U_bar / s0) for s0 in spots]
    weights = [np.ones(n) for _ in spots]

    tiny = 1e-300

    for _ in range(Nt):
        Zv = rng.standard_normal(n)
        Uv = rng.random(n)
        Zx = rng.standard_normal(n)

        # --- QE step for variance ---
        m = theta + (V - theta) * ekdt
        s2 = V * c1 + c2
        m_safe = np.maximum(m, tiny)
        psi = s2 / (m_safe * m_safe)

        Vn = np.empty(n)
        quad = psi <= psi_c
        if np.any(quad):
            pq = psi[quad]
            inv = 2.0 / pq
            b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(np.maximum(inv - 1.0, 0.0))
            a = m[quad] / (1.0 + b2)
            b = np.sqrt(b2)
            Vn[quad] = a * (b + Zv[quad]) ** 2
        expo = ~quad
        if np.any(expo):
            pe = psi[expo]
            p = (pe - 1.0) / (pe + 1.0)
            beta = (1.0 - p) / m_safe[expo]
            u = Uv[expo]
            val = np.where(
                u <= p,
                0.0,
                np.log(np.maximum((1.0 - p) / np.maximum(1.0 - u, tiny), 1.0)) / beta,
            )
            Vn[expo] = val

        # --- log-S step ---
        var_x = np.maximum(K3 * V + K4 * Vn, 0.0)
        Xn = X + K0 + K1 * V + K2 * Vn + np.sqrt(var_x) * Zx

        # --- Brownian-bridge continuous-monitoring correction ---
        qv = np.maximum(0.5 * (V + Vn) * dt, tiny)
        two_over_qv = 2.0 / qv
        for k in range(len(spots)):
            lo = lows[k]
            hi = highs[k]
            w = weights[k]
            inside = (Xn > lo) & (Xn < hi)
            d0u = hi - X
            d1u = hi - Xn
            d0l = X - lo
            d1l = Xn - lo
            pu = np.exp(-np.maximum(d0u * d1u, 0.0) * two_over_qv)
            pl = np.exp(-np.maximum(d0l * d1l, 0.0) * two_over_qv)
            surv = (1.0 - pu) * (1.0 - pl)
            surv = np.where(inside, np.clip(surv, 0.0, 1.0), 0.0)
            w *= surv

        X = Xn
        V = Vn

    S_T = 100.0 * np.exp(X)
    terminal = np.column_stack([S_T, V])

    functionals = {
        "no_touch_S75": float(np.mean(weights[0])),
        "no_touch_S100": float(np.mean(weights[1])),
        "no_touch_S125": float(np.mean(weights[2])),
    }

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))],
        "empirical_variance": [
            float(np.var(terminal[:, 0], ddof=1)),
            float(np.var(terminal[:, 1], ddof=1)),
        ],
        "functionals": functionals,
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=100000, dt=0.002, T=1, seed=42)
    print(res["functionals"])
    print(res["empirical_mean"], res["empirical_variance"])
