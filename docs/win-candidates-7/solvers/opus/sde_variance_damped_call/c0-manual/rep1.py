import math

import numpy as np

MU = 0.03
K_STRIKE = 1.45
A0 = 0.05
X0 = 1.0


def _theta_from_uniform(u):
    # F(theta) = 1 - (1 - theta^2)^5  =>  theta = sqrt(1 - (1 - u)^(1/5))
    u = np.clip(u, 0.0, 1.0)
    return np.sqrt(np.clip(1.0 - (1.0 - u) ** 0.2, 0.0, 1.0))


_erfc_vec = np.frompyfunc(math.erfc, 1, 1)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * _erfc_vec(-x / math.sqrt(2.0)).astype(float)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    n = int(num_paths)

    # --- volatility draws: Latin-hypercube stratified uniforms per quarter ---
    # (each marginal is exactly uniform; stratification removes the additive
    #  part of the variance of the conditional estimator)
    theta = np.empty((n, 4))
    for k in range(4):
        perm = rng.permutation(n)
        u = (perm + rng.random(n)) / n
        theta[:, k] = _theta_from_uniform(u)
    sig = 0.10 + 0.50 * theta  # (n, 4)

    # quarter index of each step (by midpoint), quarter boundaries at T/4 multiples
    t_mid = (np.arange(Nt) + 0.5) * dt
    q_idx = np.minimum((4.0 * t_mid / T).astype(int), 3)

    logX = np.full(n, math.log(X0))
    V = np.zeros(n)
    A = np.zeros(n)
    sqdt = math.sqrt(dt)
    half = 0.5 * T

    for step in range(Nt):
        s = sig[:, q_idx[step]]
        s2 = s * s
        z = rng.standard_normal(n)
        # exact log-normal step (sigma constant over the step)
        logX += (MU - 0.5 * s2) * dt + s * sqdt * z
        V += s2 * dt
        if t_mid[step] < half:
            A += s2 * dt

    X = np.exp(logX)

    # --- hinge by conditional Monte Carlo ---
    # Given the volatility draws, X(T) is lognormal with total log-variance V,
    # so E[(X-K)^+ | theta] is a Black-Scholes (undiscounted) formula.
    sqV = np.sqrt(np.maximum(V, 1e-300))
    fwd = X0 * math.exp(MU * T)
    d1 = (math.log(fwd / K_STRIKE) + 0.5 * V) / sqV
    d2 = d1 - sqV
    call_cond = fwd * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)
    integrand = np.exp(-A / A0) * call_cond
    hinge = float(np.mean(integrand))
    hinge_se = float(np.std(integrand, ddof=1) / math.sqrt(n)) if n > 1 else 0.0

    paths = np.column_stack([X, V])
    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": n,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print("mean", r["empirical_mean"])
    print("var ", r["empirical_variance"])
    print("hinge", r["functionals"]["hinge"], "+/-", r["functional_se"]["hinge"])
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print("hinge(100k)", r2["functionals"]["hinge"], "+/-", r2["functional_se"]["hinge"])
