import math
import numpy as np


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)).astype(float))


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

    # Exact normalising constants: log E[exp(a_k Z_k)]
    j = np.arange(24)
    w = 3.0 + ((j * j * j) % 29)
    p1 = w / w.sum()
    logM1 = math.log(float(np.sum(p1 * np.exp(a1 * j))))
    logM2 = lam * (math.exp(a2) - 1.0)
    logM3 = 3.0 * math.log((math.exp(a3) - 1.0) / a3)
    logM4 = 0.5 * a4 * a4
    logM5 = math.log((math.exp(a5) - 1.0) / a5)

    # Draw all shocks once per path before the path starts
    Z1 = rng.choice(24, size=n, p=p1).astype(float)
    Z2 = rng.poisson(lam, size=n).astype(float)
    Z3 = rng.random((n, 3)).sum(axis=1)
    Z4 = rng.standard_normal(n)
    Z5 = rng.random(n)

    logY = [
        a1 * Z1 - logM1,
        a2 * Z2 - logM2,
        a3 * Z3 - logM3,
        a4 * Z4 - logM4,
        a5 * Z5 - logM5,
    ]
    del Z1, Z2, Z3, Z4, Z5

    shock_times = [0.2, 0.4, 0.6, 0.8, 1.0]
    shock_steps = [min(Nt, max(1, int(round(t / dt)))) for t in shock_times]

    # Simulate the path in log space (exact for GBM with constant coefficients)
    logX = np.zeros(n)
    C = np.zeros(n)
    drift = (mu - 0.5 * sigma * sigma) * dt
    sdt = sigma * math.sqrt(dt)
    for step in range(1, Nt + 1):
        logX += drift + sdt * rng.standard_normal(n)
        for k, s in enumerate(shock_steps):
            if s == step:
                logX += logY[k]
                C += logY[k]

    # Hinge via conditional Monte Carlo: given C, the GBM part is independent,
    # so E[(X(1)-K)^+ | C] is a Black-Scholes call with forward exp(mu T + C).
    trig = C >= cstar
    Ct = C[trig]
    s_tot = sigma * math.sqrt(T)
    Fc = np.exp(mu * T + Ct)
    d1 = (np.log(Fc / K) + 0.5 * s_tot * s_tot) / s_tot
    d2 = d1 - s_tot
    call = Fc * _norm_cdf(d1) - K * _norm_cdf(d2)
    vals = np.zeros(n)
    vals[trig] = call
    hinge = float(np.mean(vals))

    terminal = np.column_stack((logX, C))
    emp_mean = [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))]
    emp_var = [float(np.var(terminal[:, 0], ddof=1)), float(np.var(terminal[:, 1], ddof=1))]

    return {
        "terminal_paths": terminal,
        "empirical_mean": emp_mean,
        "empirical_variance": emp_var,
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=1000000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
