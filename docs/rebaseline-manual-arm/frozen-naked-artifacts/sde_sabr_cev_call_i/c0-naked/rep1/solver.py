import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    """
    SABR with beta = 1/2, rho = 0, alpha (vol-of-vol) = 0.4.

    Since rho = 0, conditional on the sigma path, S is a time-changed
    squared Bessel process of dimension 0:
        Z = 4 S,  dZ = 2 sqrt(Z) dB_tau,  tau(t) = int_0^t sigma^2 ds.
    BESQ(0) has the exact transition (absorbing at 0):
        N ~ Poisson(z0 / (2 tau)),  Z_tau = 2 tau * Gamma(N, 1)  (= 0 if N = 0).
    Hence S(T) = V * Gamma(N) / 2 with N ~ Poisson(2 S0 / V), V = int_0^T sigma^2.
    sigma is simulated exactly (geometric BM) on the dt grid, V by trapezoid rule.
    """
    S0 = 0.5
    sig0 = 0.5
    nu = 0.4
    strikes = (0.434061722697, 0.5, 0.575954955084)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    sqdt = np.sqrt(dt)
    drift = -0.5 * nu * nu * dt

    rng = np.random.default_rng(seed)

    S_T = np.empty(num_paths)
    sig_T = np.empty(num_paths)

    chunk = 1_000_000
    start = 0
    while start < num_paths:
        n = min(chunk, num_paths - start)
        sig = np.full(n, sig0)
        s2_prev = sig * sig
        V = np.zeros(n)
        for _ in range(Nt):
            z = rng.standard_normal(n)
            sig = sig * np.exp(drift + nu * sqdt * z)
            s2 = sig * sig
            V += 0.5 * dt * (s2_prev + s2)
            s2_prev = s2
        V = np.maximum(V, 1e-300)
        lam = 2.0 * S0 / V
        N = rng.poisson(lam)
        pos = N > 0
        g = np.zeros(n)
        if np.any(pos):
            g[pos] = rng.standard_gamma(N[pos].astype(np.float64))
        S_T[start:start + n] = 0.5 * V * g
        sig_T[start:start + n] = sig
        start += n

    terminal = np.column_stack([S_T, sig_T])

    functionals = {}
    for i, K in enumerate(strikes, start=1):
        functionals[f"price_K{i}"] = float(np.mean(np.maximum(S_T - K, 0.0)))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(S_T)), float(np.mean(sig_T))],
        "empirical_variance": [float(np.var(S_T, ddof=1)), float(np.var(sig_T, ddof=1))],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=200000, dt=0.005, T=2, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
