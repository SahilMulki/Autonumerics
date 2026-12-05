import math
import numpy as np


def _norm_cdf(x):
    # Phi(x) = 0.5*erfc(-x/sqrt(2)); erfc via Numerical Recipes Chebyshev fit (rel err < 1.2e-7)
    z = -x / math.sqrt(2.0)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.5 * az)
    poly = (-az * az - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
            t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(poly)
    erfc = np.where(z >= 0.0, ans, 2.0 - ans)
    return 0.5 * erfc


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = int(num_paths)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Parameters
    kappa, theta, sigma, V0 = 0.5, 0.04, 1.0, 0.04
    a_r, th_r, sig_r, R0 = 0.08, 0.10, 0.09, 0.10
    rho = -0.9
    K = 100.0
    spots = (75.0, 100.0, 125.0)

    # ---- Short rate: exact joint Gaussian sampling of (R_T, I = int_0^T R dt) ----
    eaT = math.exp(-a_r * T)
    mR = th_r + (R0 - th_r) * eaT
    mI = th_r * T + (R0 - th_r) * (1.0 - eaT) / a_r
    vR = sig_r ** 2 / (2.0 * a_r) * (1.0 - eaT ** 2)
    vI = sig_r ** 2 / a_r ** 2 * (T - 2.0 * (1.0 - eaT) / a_r + (1.0 - eaT ** 2) / (2.0 * a_r))
    cRI = sig_r ** 2 / (2.0 * a_r ** 2) * (1.0 - eaT) ** 2
    g1 = rng.standard_normal(n)
    g2 = rng.standard_normal(n)
    sR = math.sqrt(vR)
    c = cRI / sR
    res = max(vI - c * c, 0.0)
    R_T = mR + sR * g1
    I = mI + c * g1 + math.sqrt(res) * g2

    # ---- Variance: Andersen QE scheme, trapezoidal integral of V ----
    e = math.exp(-kappa * dt)
    c1 = sigma ** 2 * e * (1.0 - e) / kappa
    c2 = theta * sigma ** 2 * (1.0 - e) ** 2 / (2.0 * kappa)
    V = np.full(n, V0)
    intV = np.zeros(n)
    psi_c = 1.5
    for _ in range(Nt):
        m = theta + (V - theta) * e
        s2 = V * c1 + c2
        psi = s2 / (m * m)
        Vn = np.empty(n)
        q = psi <= psi_c
        iq = np.nonzero(q)[0]
        ie = np.nonzero(~q)[0]
        if iq.size:
            pq = psi[iq]
            inv = 2.0 / pq
            b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(inv - 1.0)
            aq = m[iq] / (1.0 + b2)
            Z = rng.standard_normal(iq.size)
            Vn[iq] = aq * (np.sqrt(b2) + Z) ** 2
        if ie.size:
            pe = psi[ie]
            p = (pe - 1.0) / (pe + 1.0)
            beta = (1.0 - p) / m[ie]
            U = rng.random(ie.size)
            out = np.zeros(ie.size)
            pos = U > p
            out[pos] = np.log((1.0 - p[pos]) / (1.0 - U[pos])) / beta[pos]
            Vn[ie] = out
        intV += 0.5 * (V + Vn) * dt
        V = Vn

    V_T = V
    # int sqrt(V) dW2 recovered from the variance SDE
    M = (V_T - V0 - kappa * theta * T + kappa * intV) / sigma

    # ---- Conditional (Black-Scholes) pricing given (V path, I) ----
    w = (1.0 - rho ** 2) * intV
    sw = np.sqrt(np.maximum(w, 1e-30))
    growth = np.exp(-0.5 * rho ** 2 * intV + rho * M)
    Kd = K * np.exp(-I)
    functionals = {}
    for S0 in spots:
        F = S0 * growth
        d1 = (np.log(F / Kd) + 0.5 * w) / sw
        d2 = d1 - sw
        pay = F * _norm_cdf(d1) - Kd * _norm_cdf(d2)
        pay = np.maximum(pay, np.maximum(F - Kd, 0.0))  # guard tiny numerical negatives
        functionals["price_S%d" % int(S0)] = float(np.mean(pay))

    # ---- Terminal states for S0 = 100 ----
    N = rng.standard_normal(n)
    logS = (math.log(100.0) + I - 0.5 * intV + rho * M
            + math.sqrt(1.0 - rho ** 2) * np.sqrt(intV) * N)
    S_T = np.exp(logS)

    terminal = np.column_stack([S_T, V_T, R_T])
    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(x) for x in terminal.mean(axis=0)],
        "empirical_variance": [float(x) for x in terminal.var(axis=0, ddof=1)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.004, T=10, seed=42)
    print(out["functionals"], out["empirical_mean"])
