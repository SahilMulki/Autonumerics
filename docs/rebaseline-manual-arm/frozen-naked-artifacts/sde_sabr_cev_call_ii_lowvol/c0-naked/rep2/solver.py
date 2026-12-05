import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    S0 = 0.07
    sig0 = 0.34
    alpha = 0.8
    rho = -0.6
    k = rho / alpha            # coefficient of the sigma-increment shift
    c_perp = 1.0 - rho * rho   # orthogonal variance fraction

    strikes = (0.051022538988, 0.07, 0.096035989138)

    n = int(num_paths)
    S = np.full(n, S0, dtype=np.float64)
    sig = np.full(n, sig0, dtype=np.float64)

    sq_dt = np.sqrt(dt)
    lv_drift = -0.5 * alpha * alpha * dt
    lv_vol = alpha * sq_dt
    LAM_SWITCH = 100.0

    for _ in range(Nt):
        # Exact lognormal step for sigma
        zs = rng.standard_normal(n)
        sig_new = sig * np.exp(lv_vol * zs + lv_drift)

        idx = np.flatnonzero(S > 0.0)
        if idx.size > 0:
            s_a = S[idx]
            so = sig[idx]
            sn = sig_new[idx]

            # Correlated part: dS = (rho/alpha) sqrt(S) dsigma, sqrt(S) frozen
            Sp = s_a + k * np.sqrt(s_a) * (sn - so)
            np.maximum(Sp, 0.0, out=Sp)

            # Orthogonal part: time-changed BESQ(0) step (exact, absorbing at 0)
            tau = c_perp * 0.5 * (so * so + sn * sn) * dt
            lam = 2.0 * Sp / tau

            out = np.empty_like(Sp)
            big = lam > LAM_SWITCH
            nb = int(np.count_nonzero(big))
            if nb > 0:
                Spb = Sp[big]
                vb = Spb + np.sqrt(tau[big] * Spb) * rng.standard_normal(nb)
                np.maximum(vb, 0.0, out=vb)
                out[big] = vb
            small = ~big
            ns = int(np.count_nonzero(small))
            if ns > 0:
                lam_s = lam[small]
                tau_s = tau[small]
                N = rng.poisson(lam_s)
                G = np.zeros(ns, dtype=np.float64)
                pos = N > 0
                if np.any(pos):
                    G[pos] = rng.standard_gamma(N[pos].astype(np.float64))
                out[small] = 0.5 * tau_s * G

            S[idx] = out

        sig = sig_new

    terminal = np.column_stack((S, sig))

    functionals = {}
    for name, K in zip(("price_K1", "price_K2", "price_K3"), strikes):
        functionals[name] = float(np.mean(np.maximum(S - K, 0.0)))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(S)), float(np.mean(sig))],
        "empirical_variance": [float(np.var(S, ddof=1)), float(np.var(sig, ddof=1))],
        "functionals": functionals,
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=100000, dt=0.004, T=10, seed=42)
    print(res["empirical_mean"], res["functionals"])
