import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    S0 = 0.5
    sig0 = 0.5
    nu = 0.4
    K = [0.434061722697, 0.5, 0.575954955084]

    n = int(num_paths)

    # Exact GBM for sigma on the grid; trapezoidal integrated variance.
    log_sig = np.full(n, np.log(sig0))
    sig2_old = np.full(n, sig0 * sig0)
    V = np.zeros(n)
    sqdt = np.sqrt(dt)
    drift = -0.5 * nu * nu * dt
    for _ in range(Nt):
        log_sig += drift + nu * sqdt * rng.standard_normal(n)
        sig2_new = np.exp(2.0 * log_sig)
        V += 0.5 * (sig2_old + sig2_new) * dt
        sig2_old = sig2_new
    sigma_T = np.exp(log_sig)

    # Conditional on sigma path (rho = 0): S(T) = X(V), dX = sqrt(X) dW.
    # Y = 4X is BESQ(0): Y_V = V * chi'^2_0(Y0 / V), Y0 = 4 S0.
    # chi'^2_0(lam) = chi^2(2N), N ~ Poisson(lam/2); N = 0 -> absorbed at 0.
    V = np.maximum(V, 1e-300)
    pois_mean = 2.0 * S0 / V
    N = rng.poisson(pois_mean)
    pos = N > 0
    Y = np.zeros(n)
    if np.any(pos):
        Y[pos] = V[pos] * 2.0 * rng.gamma(N[pos].astype(np.float64), 1.0)
    S_T = 0.25 * Y

    # Control variate: E[S_T] = S0 exactly under this (conditionally exact) scheme.
    dS = S_T - S0
    varS = np.var(S_T, ddof=1)
    functionals = {}
    for i, k in enumerate(K):
        pay = np.maximum(S_T - k, 0.0)
        if varS > 0:
            beta = np.mean((pay - pay.mean()) * (S_T - S_T.mean())) / varS
        else:
            beta = 0.0
        price = float(np.mean(pay) - beta * np.mean(dS))
        functionals["price_K%d" % (i + 1)] = price

    terminal = np.column_stack([S_T, sigma_T])
    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(S_T)), float(np.mean(sigma_T))],
        "empirical_variance": [float(np.var(S_T, ddof=1)), float(np.var(sigma_T, ddof=1))],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=200000, dt=0.005, T=2, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
