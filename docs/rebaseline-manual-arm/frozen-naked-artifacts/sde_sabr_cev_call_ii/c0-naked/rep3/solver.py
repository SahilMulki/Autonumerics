import numpy as np


def _simulate(rng, n, Nt, dt, S0, sig0, alpha, rho):
    S = np.full(n, S0, dtype=np.float64)
    sig = np.full(n, sig0, dtype=np.float64)
    sqdt = np.sqrt(dt)
    drift_ls = -0.5 * alpha * alpha * dt
    one_m_rho2 = 1.0 - rho * rho
    for _ in range(Nt):
        z2 = rng.standard_normal(n)
        sig_new = sig * np.exp(drift_ls + alpha * sqdt * z2)
        alive = np.nonzero(S > 0.0)[0]
        if alive.size > 0:
            Sa = S[alive]
            s0 = sig[alive]
            s1 = sig_new[alive]
            # exact int sigma dW_sigma over the step
            dI = (s1 - s0) / alpha
            x = Sa + rho * np.sqrt(Sa) * dI
            x = np.maximum(x, 0.0)
            # independent part: time-changed BESQ(0), exact transition (absorbing at 0)
            tau = 0.25 * one_m_rho2 * dt * 0.5 * (s0 * s0 + s1 * s1)
            tau = np.maximum(tau, 1e-300)
            lam = x / (2.0 * tau)
            Xn = np.empty_like(x)
            big = lam > 1e6
            small = ~big
            if np.any(big):
                xb = x[big]
                tb = tau[big]
                zb = rng.standard_normal(xb.size)
                Xn[big] = np.maximum(xb + 2.0 * np.sqrt(xb * tb) * zb, 0.0)
            if np.any(small):
                ls = lam[small]
                ts = tau[small]
                N = rng.poisson(ls)
                pos = N > 0
                G = np.zeros(ls.size)
                if np.any(pos):
                    G[pos] = rng.standard_gamma(N[pos].astype(np.float64)) * 2.0 * ts[pos]
                Xn[small] = G
            S[alive] = Xn
        sig = sig_new
    return S, sig


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    S0 = 0.07
    sig0 = 0.4
    alpha = 0.8
    rho = -0.6
    Ks = [0.051022538988, 0.07, 0.096035989138]

    Nt = max(1, round(T / dt))
    dt = T / Nt

    rng = np.random.default_rng(seed)
    chunk = 250000
    S_all = np.empty(num_paths)
    sig_all = np.empty(num_paths)
    start = 0
    while start < num_paths:
        m = min(chunk, num_paths - start)
        S, sg = _simulate(rng, m, Nt, dt, S0, sig0, alpha, rho)
        S_all[start:start + m] = S
        sig_all[start:start + m] = sg
        start += m

    terminal = np.column_stack([S_all, sig_all])
    functionals = {}
    for i, K in enumerate(Ks, start=1):
        functionals["price_K%d" % i] = float(np.mean(np.maximum(S_all - K, 0.0)))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(S_all)), float(np.mean(sig_all))],
        "empirical_variance": [float(np.var(S_all, ddof=1)), float(np.var(sig_all, ddof=1))],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=20000, dt=0.004, T=10, seed=42)
    print(out["empirical_mean"], out["functionals"])
