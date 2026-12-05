import numpy as np


def _erfc(z):
    z = np.asarray(z, dtype=np.float64)
    a = np.abs(z)
    t = 1.0 / (1.0 + 0.5 * a)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
            t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(-a * a + poly)
    return np.where(z >= 0.0, ans, 2.0 - ans)


def _ncdf(x):
    return 0.5 * _erfc(-x / np.sqrt(2.0))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = int(num_paths)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # parameters
    kappa, theta, sigma, V0 = 0.5, 0.04, 1.0, 0.04
    a_r, th_r, sig_r, R0 = 0.08, 0.10, 0.09, 0.10
    rho = -0.9
    K = 100.0
    spots = [75.0, 100.0, 125.0]

    # ---- Variance: Andersen QE scheme, trapezoidal time integral ----
    ek = np.exp(-kappa * dt)
    c1 = sigma ** 2 * ek * (1.0 - ek) / kappa
    c2 = theta * sigma ** 2 * (1.0 - ek) ** 2 / (2.0 * kappa)
    psi_c = 1.5

    V = np.full(n, V0, dtype=np.float64)
    IV = np.zeros(n, dtype=np.float64)
    for _ in range(Nt):
        m = theta + (V - theta) * ek
        s2 = V * c1 + c2
        psi = s2 / (m * m)
        Z = rng.standard_normal(n)
        U = rng.random(n)

        # quadratic branch
        pq = np.minimum(psi, psi_c)
        inv = 2.0 / pq
        b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(inv - 1.0)
        aq = m / (1.0 + b2)
        Vq = aq * (np.sqrt(b2) + Z) ** 2

        # exponential branch
        pe = np.maximum(psi, 1.0 + 1e-10)
        p = (pe - 1.0) / (pe + 1.0)
        beta = (1.0 - p) / m
        Uc = np.minimum(U, 1.0 - 1e-16)
        Ve = np.where(Uc <= p, 0.0,
                      np.log(np.maximum((1.0 - p) / (1.0 - Uc), 1.0)) / beta)

        Vn = np.where(psi <= psi_c, Vq, Ve)
        IV += 0.5 * dt * (V + Vn)
        V = Vn

    VT = V
    # integral sqrt(V) dW2 recovered from the variance dynamics
    X = (VT - V0 - kappa * theta * T + kappa * IV) / sigma

    # ---- Rate: exact joint Gaussian sampling of (R_T, int R dt) ----
    eaT = np.exp(-a_r * T)
    mR = th_r + (R0 - th_r) * eaT
    mI = th_r * T + (R0 - th_r) * (1.0 - eaT) / a_r
    varR = sig_r ** 2 * (1.0 - eaT ** 2) / (2.0 * a_r)
    varI = (sig_r ** 2 / a_r ** 2) * (T - 2.0 * (1.0 - eaT) / a_r
                                      + (1.0 - eaT ** 2) / (2.0 * a_r))
    covRI = sig_r ** 2 / (2.0 * a_r ** 2) * (1.0 - eaT) ** 2
    sR = np.sqrt(varR)
    corrRI = covRI / (sR * np.sqrt(varI))
    Z1 = rng.standard_normal(n)
    Z2 = rng.standard_normal(n)
    RT = mR + sR * Z1
    IR = mI + np.sqrt(varI) * (corrRI * Z1 + np.sqrt(max(1.0 - corrRI ** 2, 0.0)) * Z2)
    D = np.exp(-IR)

    # ---- Conditional (mixing) Monte Carlo for the asset ----
    Sig2 = (1.0 - rho ** 2) * IV
    Sig = np.sqrt(np.maximum(Sig2, 1e-24))
    drift_fac = np.exp(rho * X - 0.5 * rho ** 2 * IV)
    KD = K * D

    functionals = {}
    for S0 in spots:
        Seff = S0 * drift_fac
        d1 = (np.log(Seff / KD) + 0.5 * Sig2) / Sig
        d2 = d1 - Sig
        cond = Seff * _ncdf(d1) - KD * _ncdf(d2)
        functionals["price_S%d" % int(S0)] = float(np.mean(cond))

    # terminal S for S0=100, sampled from the conditional law
    Z3 = rng.standard_normal(n)
    lnST = np.log(100.0 * drift_fac) + IR - 0.5 * Sig2 + Sig * Z3
    ST = np.exp(lnST)

    paths = np.column_stack([ST, VT, RT])
    return {
        "terminal_paths": paths,
        "empirical_mean": [float(v) for v in paths.mean(axis=0)],
        "empirical_variance": [float(v) for v in paths.var(axis=0, ddof=1)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.004, T=10, seed=42)
    print(out["functionals"], out["empirical_mean"])
