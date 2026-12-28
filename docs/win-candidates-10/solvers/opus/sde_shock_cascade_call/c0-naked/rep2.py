import math

import numpy as np


def _norm_cdf(x):
    """Vectorised standard normal CDF via a Chebyshev erfc fit (rel. err < 1.2e-7)."""
    x = np.asarray(x, dtype=float)
    y = -x / math.sqrt(2.0)  # Phi(x) = 0.5 * erfc(-x/sqrt2)
    z = np.abs(y)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (
        -0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (
            -0.82215223 + t * 0.17087277))))))))
    ans = t * np.exp(-z * z + poly)
    erfc = np.where(y >= 0.0, ans, 2.0 - ans)
    return 0.5 * erfc


def _bs_call_undiscounted(F, K, sig):
    """E[(F exp(sig W - sig^2/2) - K)^+] with W ~ N(0,1)."""
    d1 = (np.log(F / K) + 0.5 * sig * sig) / sig
    d2 = d1 - sig
    return F * _norm_cdf(d1) - K * _norm_cdf(d2)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = int(num_paths)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    mu = 0.03
    sigma = 0.20
    K = 1.15
    cstar = 1.20

    a1, a2, a3, a4, a5 = 0.25, 0.50, 2.40, 1.05, 0.49
    lam = 2.6

    # ---- shock laws and normalisations ----
    j = np.arange(24)
    w = 3.0 + ((j * j * j) % 29).astype(float)
    p1 = w / w.sum()
    m1 = float(np.sum(p1 * np.exp(a1 * j)))
    logm1 = math.log(m1)
    logm2 = lam * (math.exp(a2) - 1.0)
    logm3 = 3.0 * math.log((math.exp(a3) - 1.0) / a3)
    logm4 = 0.5 * a4 * a4
    logm5 = math.log((math.exp(a5) - 1.0) / a5)

    # ---- draw shocks once per path ----
    Z1 = rng.choice(24, size=n, p=p1)
    Z2 = rng.poisson(lam, size=n)
    Z3 = rng.random((n, 3)).sum(axis=1)
    Z4 = rng.standard_normal(n)
    Z5 = rng.random(n)

    L = [
        a1 * Z1 - logm1,
        a2 * Z2 - logm2,
        a3 * Z3 - logm3,
        a4 * Z4 - logm4,
        a5 * Z5 - logm5,
    ]
    shock_times = [0.2, 0.4, 0.6, 0.8, 1.0]
    shock_steps = {}
    for k, tk in enumerate(shock_times):
        if tk <= T + 1e-12:
            s = int(round(tk / dt))
            s = min(max(s, 1), Nt)
            shock_steps.setdefault(s, []).append(k)

    # ---- simulate log X (exact GBM log-increments) and cascade level C ----
    logX = np.zeros(n)
    C = np.zeros(n)
    drift = (mu - 0.5 * sigma * sigma) * dt
    vol = sigma * math.sqrt(dt)
    for step in range(1, Nt + 1):
        logX += drift + vol * rng.standard_normal(n)
        if step in shock_steps:
            for k in shock_steps[step]:
                logX += L[k]
                C += L[k]

    terminal = np.column_stack([logX, C])
    emp_mean = [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))]
    emp_var = [float(np.var(terminal[:, 0], ddof=1)), float(np.var(terminal[:, 1], ddof=1))]

    # ---- hinge: conditional on C the payoff is a Black call; Z1 summed exactly ----
    # X(1) = exp((mu - s^2/2) T + s W_T) * exp(C)  =>  E[X(1)|C] = exp(mu T + C)
    sigT = sigma * math.sqrt(T)
    C_rest = C - L[0]
    l1_vals = a1 * j - logm1
    acc = np.zeros(n)
    for jj in range(24):
        Cj = C_rest + l1_vals[jj]
        mask = Cj >= cstar
        if not np.any(mask):
            continue
        F = np.exp(mu * T + Cj[mask])
        acc[mask] += p1[jj] * _bs_call_undiscounted(F, K, sigT)
    hinge = float(np.mean(acc))

    return {
        "terminal_paths": terminal,
        "empirical_mean": emp_mean,
        "empirical_variance": emp_var,
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=200000, dt=0.01, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
