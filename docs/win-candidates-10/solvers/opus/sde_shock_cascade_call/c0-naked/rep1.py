import math

import numpy as np


def _erfc(z):
    """Vectorised complementary error function (Numerical Recipes erfcc, rel. err < 1.2e-7)."""
    z = np.asarray(z, dtype=float)
    a = np.abs(z)
    t = 1.0 / (1.0 + 0.5 * a)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
            t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(-a * a + poly)
    return np.where(z >= 0.0, ans, 2.0 - ans)


def _ncdf(x):
    return 0.5 * _erfc(-np.asarray(x, dtype=float) / math.sqrt(2.0))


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

    # --- log-normalisers log E[exp(a_k Z_k)] ---
    j = np.arange(24)
    w = 3.0 + ((j * j * j) % 29).astype(float)
    p1 = w / w.sum()
    log_m1 = math.log(float(np.sum(p1 * np.exp(a1 * j))))
    log_m2 = lam * (math.exp(a2) - 1.0)
    log_m3 = 3.0 * math.log((math.exp(a3) - 1.0) / a3)
    log_m4 = 0.5 * a4 * a4
    log_m5 = math.log((math.exp(a5) - 1.0) / a5)

    # --- shock draws, once per path before the path starts ---
    Z1 = rng.choice(24, size=n, p=p1).astype(float)
    Z2 = rng.poisson(lam, size=n).astype(float)
    Z3 = rng.random(n) + rng.random(n) + rng.random(n)
    Z4 = rng.standard_normal(n)
    Z5 = rng.random(n)

    logY = [
        a1 * Z1 - log_m1,
        a2 * Z2 - log_m2,
        a3 * Z3 - log_m3,
        a4 * Z4 - log_m4,
        a5 * Z5 - log_m5,
    ]
    del Z1, Z2, Z3, Z4, Z5

    # shock dates -> step index after which the shock lands
    shock_times = [0.2, 0.4, 0.6, 0.8, 1.0 * T]
    shock_steps = [min(Nt, max(1, int(round(tk / dt)))) for tk in shock_times]

    # --- time stepping: exact log-GBM step (constant coefficients) ---
    logS = np.zeros(n)
    C = np.zeros(n)
    drift = (mu - 0.5 * sigma * sigma) * dt
    vol = sigma * math.sqrt(dt)
    for step in range(1, Nt + 1):
        logS += drift + vol * rng.standard_normal(n)
        for k in range(5):
            if shock_steps[k] == step:
                C += logY[k]

    logX = logS + C

    terminal = np.empty((n, 2))
    terminal[:, 0] = logX
    terminal[:, 1] = C

    emp_mean = [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))]
    emp_var = [float(np.var(terminal[:, 0], ddof=1)), float(np.var(terminal[:, 1], ddof=1))]

    # --- hinge: condition on the simulated cascade level C(1) ---
    # Given C, X(1) = e^C * S(1) with S(1) lognormal, E[S(1)] = e^{mu T};
    # E[(X-K)^+ | C] is a Black-Scholes call (undiscounted) on forward e^{mu T + C}.
    trig = C >= cstar
    hinge_terms = np.zeros(n)
    if np.any(trig):
        Ct = C[trig]
        fwd = np.exp(mu * T + Ct)
        sT = sigma * math.sqrt(T)
        d1 = (np.log(fwd / K) + 0.5 * sT * sT) / sT
        d2 = d1 - sT
        hinge_terms[trig] = fwd * _ncdf(d1) - K * _ncdf(d2)
    hinge = float(np.mean(hinge_terms))

    return {
        "terminal_paths": terminal,
        "empirical_mean": emp_mean,
        "empirical_variance": emp_var,
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=250000, dt=0.01, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
