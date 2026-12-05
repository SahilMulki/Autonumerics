import math
import numpy as np


def _erfc(x):
    # Numerical Recipes erfcc: fractional error < 1.2e-7 everywhere
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
            t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(-z * z + poly)
    return np.where(x >= 0.0, ans, 2.0 - ans)


def _norm_cdf(x):
    return 0.5 * _erfc(-x / math.sqrt(2.0))


def _bs_call(F, K, v):
    sv = np.sqrt(np.maximum(v, 1e-300))
    d1 = (np.log(F / K) + 0.5 * v) / sv
    d2 = d1 - sv
    return F * _norm_cdf(d1) - K * _norm_cdf(d2)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    kappa, eta, sigma, rho, V0 = 2.58, 0.043, 1.0, -0.36, 0.164
    K = 100.0
    n = int(num_paths)

    # Exact transition of the CIR variance (noncentral chi-square)
    ekd = math.exp(-kappa * dt)
    c = sigma * sigma * (1.0 - ekd) / (4.0 * kappa)
    df = 4.0 * kappa * eta / (sigma * sigma)

    V = np.full(n, V0, dtype=np.float64)
    I = np.zeros(n, dtype=np.float64)
    for _ in range(Nt):
        lam = V * (ekd / c)
        Vn = c * rng.noncentral_chisquare(df, lam)
        I += 0.5 * (V + Vn) * dt
        V = Vn

    # int sqrt(V) dW2 recovered from the variance dynamics
    W2int = (V - V0 - kappa * eta * T + kappa * I) / sigma
    lnxi = -0.5 * rho * rho * I + rho * W2int
    xi = np.exp(lnxi)
    v = (1.0 - rho * rho) * I

    functionals = {}
    for S0, name in ((75.0, "price_S75"), (100.0, "price_S100"), (125.0, "price_S125")):
        F = S0 * xi
        Y = _bs_call(F, K, v)
        X = F - S0  # known mean zero (martingale)
        Xc = X - X.mean()
        varX = float(np.dot(Xc, Xc))
        beta = float(np.dot(Xc, Y - Y.mean())) / varX if varX > 0 else 0.0
        functionals[name] = float(Y.mean() - beta * X.mean())

    # Terminal states for S0 = 100: sample from the conditional lognormal
    Z = rng.standard_normal(n)
    S_T = 100.0 * xi * np.exp(-0.5 * v + np.sqrt(np.maximum(v, 0.0)) * Z)

    terminal = np.column_stack((S_T, V))
    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(terminal[:, 0].mean()), float(terminal[:, 1].mean())],
        "empirical_variance": [float(terminal[:, 0].var(ddof=1)),
                               float(terminal[:, 1].var(ddof=1))],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=200000, dt=0.002, T=1, seed=42)
    print(out["functionals"], out["empirical_mean"])
