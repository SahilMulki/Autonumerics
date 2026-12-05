import math
import numpy as np


def _norm_cdf(x):
    # Numerical Recipes erfc approximation (fractional error < 1.2e-7)
    z = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
            t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))))
    erfc_z = t * np.exp(poly)
    # N(x) = 0.5*erfc(-x/sqrt2)
    return np.where(x >= 0.0, 1.0 - 0.5 * erfc_z, 0.5 * erfc_z)


def _bs_call(S, K, w):
    sw = np.sqrt(w)
    d1 = (np.log(S / K) + 0.5 * w) / sw
    d2 = d1 - sw
    return S * _norm_cdf(d1) - K * _norm_cdf(d2)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa, eta, sigma, rho = 2.58, 0.043, 1.0, -0.36
    V0 = 0.164
    K = 100.0
    spots = (75.0, 100.0, 125.0)

    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)

    # Exact CIR transition: V_{t+dt} = c * chi2'(d, lambda)
    ekd = math.exp(-kappa * dt)
    c = sigma * sigma * (1.0 - ekd) / (4.0 * kappa)
    d = 4.0 * kappa * eta / (sigma * sigma)

    VT_all = np.empty(num_paths)
    IV_all = np.empty(num_paths)

    chunk = 250000
    start = 0
    while start < num_paths:
        n = min(chunk, num_paths - start)
        V = np.full(n, V0)
        IV = np.zeros(n)
        for _ in range(Nt):
            lam = V * (ekd / c)
            Vn = c * rng.noncentral_chisquare(d, lam)
            IV += 0.5 * (V + Vn) * dt
            V = Vn
        VT_all[start:start + n] = V
        IV_all[start:start + n] = IV
        start += n

    IV_all = np.maximum(IV_all, 1e-300)
    # Integral of sqrt(V) dW2 from the variance SDE (exact identity)
    I2 = (VT_all - V0 - kappa * eta * T + kappa * IV_all) / sigma
    w = (1.0 - rho * rho) * IV_all
    w = np.maximum(w, 1e-14)
    growth = np.exp(rho * I2 - 0.5 * rho * rho * IV_all)

    functionals = {}
    for S0 in spots:
        Seff = S0 * growth
        Cp = _bs_call(Seff, K, w)
        # Control variate: E[Seff] = S0 (martingale)
        xm = Seff.mean()
        ym = Cp.mean()
        dx = Seff - xm
        vx = np.dot(dx, dx)
        beta = np.dot(dx, Cp - ym) / vx if vx > 0 else 0.0
        est = ym - beta * (xm - S0)
        functionals["price_S%d" % int(S0)] = float(est)

    # Terminal states for S0 = 100 via conditional lognormal sampling
    Z = rng.standard_normal(num_paths)
    ST = 100.0 * np.exp(rho * I2 - 0.5 * IV_all + np.sqrt(w) * Z)
    terminal = np.column_stack([ST, VT_all])

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in terminal.mean(axis=0)],
        "empirical_variance": [float(v) for v in terminal.var(axis=0, ddof=1)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=200000, dt=0.002, T=1, seed=42)
    print(out["functionals"], out["empirical_mean"], out["empirical_variance"])
