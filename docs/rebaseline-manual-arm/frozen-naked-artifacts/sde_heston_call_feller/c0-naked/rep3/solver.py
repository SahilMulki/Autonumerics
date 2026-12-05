import numpy as np


def _cv_price(ST, S0, K):
    """European call price with the martingale control variate S_T - S0 (mean exactly 0)."""
    Y = np.maximum(ST - K, 0.0)
    C = ST - S0
    Ym = Y.mean()
    Cm = C.mean()
    dC = C - Cm
    varC = np.dot(dC, dC)
    if varC > 0.0:
        beta = np.dot(Y - Ym, dC) / varC
    else:
        beta = 0.0
    return float(Ym - beta * Cm)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    Nt = max(1, round(T / dt))
    dt = T / Nt

    kappa = 2.58
    theta = 0.043
    sigma = 1.0
    rho = -0.36
    V0 = 0.114
    K_strike = 100.0

    # Andersen QE moment-matching constants
    E = np.exp(-kappa * dt)
    c1 = sigma * sigma * E * (1.0 - E) / kappa
    c2 = theta * sigma * sigma * (1.0 - E) ** 2 / (2.0 * kappa)
    psi_c = 1.5

    # log-asset discretization constants (gamma1 = gamma2 = 1/2)
    g1 = 0.5
    g2 = 0.5
    K1 = g1 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
    K2 = g2 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    K3 = g1 * dt * (1.0 - rho * rho)
    K4 = g2 * dt * (1.0 - rho * rho)
    A = K2 + 0.5 * K4  # negative here, so martingale correction always well-defined

    X_all = np.empty(num_paths)
    V_all = np.empty(num_paths)

    chunk = 250000
    for start in range(0, num_paths, chunk):
        n = min(chunk, num_paths - start)
        V = np.full(n, V0)
        X = np.zeros(n)
        Vn = np.empty(n)
        lnM = np.empty(n)
        for _ in range(Nt):
            m = theta + (V - theta) * E
            s2 = V * c1 + c2
            psi = s2 / (m * m)
            Zv = rng.standard_normal(n)
            Z1 = rng.standard_normal(n)

            q = psi <= psi_c
            iq = np.nonzero(q)[0]
            ie = np.nonzero(~q)[0]

            if iq.size:
                pq = psi[iq]
                mq = m[iq]
                tw = 2.0 / pq
                b2 = tw - 1.0 + np.sqrt(tw * (tw - 1.0))
                b = np.sqrt(b2)
                a = mq / (1.0 + b2)
                Vn[iq] = a * (b + Zv[iq]) ** 2
                den = 1.0 - 2.0 * A * a
                lnM[iq] = A * b2 * a / den - 0.5 * np.log(den)

            if ie.size:
                pe = psi[ie]
                me = m[ie]
                p = (pe - 1.0) / (pe + 1.0)
                beta = (1.0 - p) / me
                U = rng.random(ie.size)
                big = U > p
                ratio = np.where(big, (1.0 - p) / (1.0 - U), 1.0)
                Vn[ie] = np.where(big, np.log(ratio) / beta, 0.0)
                lnM[ie] = np.log(p + beta * (1.0 - p) / (beta - A))

            # martingale-corrected log-asset step:
            # K0* + K1 V = -lnM - (K1 + K3/2) V + K1 V = -lnM - K3/2 V
            var_term = K3 * V + K4 * Vn
            X += -lnM - 0.5 * K3 * V + K2 * Vn + np.sqrt(np.maximum(var_term, 0.0)) * Z1
            V, Vn = Vn, V

        X_all[start:start + n] = X
        V_all[start:start + n] = V

    eX = np.exp(X_all)

    functionals = {}
    for S0, key in ((75.0, "price_S75"), (100.0, "price_S100"), (125.0, "price_S125")):
        ST = S0 * eX
        functionals[key] = _cv_price(ST, S0, K_strike)

    S100 = 100.0 * eX
    terminal = np.column_stack((S100, V_all))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in terminal.mean(axis=0)],
        "empirical_variance": [float(v) for v in terminal.var(axis=0, ddof=1)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=200000, dt=0.002, T=1, seed=42)
    print(out["functionals"], out["empirical_mean"], out["empirical_variance"])
