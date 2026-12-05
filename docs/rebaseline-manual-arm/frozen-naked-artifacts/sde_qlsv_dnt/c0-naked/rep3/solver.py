import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    kappa, theta, sig_v, rho = 2.58, 0.043, 1.0, -0.36
    V0 = 0.114
    c = 0.01  # f(s) = c s^2
    spots = np.array([75.0, 100.0, 125.0])
    L_bar, U_bar = 50.0, 150.0
    # Y = 1/S ; barriers in Y-space
    Y_hi = 1.0 / L_bar  # S=50  -> Y=0.02
    Y_lo = 1.0 / U_bar  # S=150 -> Y=1/150

    n = num_paths
    V = np.full(n, V0)
    Y = np.repeat((1.0 / spots)[:, None], n, axis=1)  # shape (3, n)
    w = np.ones((3, n))  # survival weights (Brownian-bridge corrected)

    ek = np.exp(-kappa * dt)
    sq1mr = np.sqrt(1.0 - rho * rho)
    psi_c = 1.5
    tiny = 1e-300

    for _ in range(Nt):
        # --- Andersen QE step for variance ---
        m = theta + (V - theta) * ek
        s2 = (V * sig_v**2 * ek * (1.0 - ek) / kappa
              + theta * sig_v**2 * (1.0 - ek) ** 2 / (2.0 * kappa))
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
            ve = np.zeros(u.shape)
            pos = u > p
            ve[pos] = np.log((1.0 - p[pos]) / (1.0 - u[pos])) / beta[pos]
            Vn[e] = ve

        IV = 0.5 * (V + Vn) * dt
        intW2 = (Vn - V - kappa * theta * dt + kappa * IV) / sig_v

        # --- Y = 1/S step: dY = -c sqrt(V) dW1 + c^2 V / Y dt ---
        Z = rng.standard_normal(n)
        noise = -c * (rho * intW2 + sq1mr * np.sqrt(IV) * Z)
        drift_coef = c * c * IV
        Yold = Y
        Ynew = Yold + noise[None, :] + drift_coef[None, :] / np.maximum(Yold, 1e-8)
        Ynew = np.maximum(np.abs(Ynew), 1e-8)

        # --- Brownian-bridge continuous barrier monitoring in Y-space ---
        s2y = np.maximum(c * c * IV, tiny)[None, :]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            du0 = Y_hi - Yold
            du1 = Y_hi - Ynew
            pu = np.where((du0 <= 0) | (du1 <= 0), 1.0,
                          np.exp(-2.0 * np.maximum(du0, 0) * np.maximum(du1, 0) / s2y))
            dl0 = Yold - Y_lo
            dl1 = Ynew - Y_lo
            pl = np.where((dl0 <= 0) | (dl1 <= 0), 1.0,
                          np.exp(-2.0 * np.maximum(dl0, 0) * np.maximum(dl1, 0) / s2y))
        w *= np.clip((1.0 - pu) * (1.0 - pl), 0.0, 1.0)

        Y = Ynew
        V = Vn

    S100 = 1.0 / Y[1]
    terminal = np.column_stack([S100, V])
    surv = w.mean(axis=1)

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))],
        "empirical_variance": [float(np.var(terminal[:, 0], ddof=1)),
                               float(np.var(terminal[:, 1], ddof=1))],
        "functionals": {
            "no_touch_S75": float(surv[0]),
            "no_touch_S100": float(surv[1]),
            "no_touch_S125": float(surv[2]),
        },
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.002, T=1, seed=42)
    print(out["functionals"], out["empirical_mean"])
