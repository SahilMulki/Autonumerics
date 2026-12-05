import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    S0, sig0 = 0.07, 0.4
    a = 0.8
    rho = -0.6
    rhobar2 = 1.0 - rho * rho
    sqdt = np.sqrt(dt)
    drift_sig = -0.5 * a * a * dt

    S_T = np.zeros(num_paths)
    sig_T = np.empty(num_paths)
    # bookkeeping for paths absorbed at zero
    dead_sig = np.empty(num_paths)
    dead_t = np.empty(num_paths)
    dead_idx_list = []
    dead_sig_list = []
    dead_t_list = []

    idx = np.arange(num_paths)
    S = np.full(num_paths, S0)
    sig = np.full(num_paths, sig0)

    for n in range(Nt):
        na = S.size
        if na == 0:
            break
        # exact lognormal step for sigma
        Z = rng.standard_normal(na)
        sig_new = sig * np.exp(drift_sig + a * sqdt * Z)
        # integrated variance over the step (trapezoid)
        V = 0.5 * (sig * sig + sig_new * sig_new) * dt
        tau = rhobar2 * V
        # correlated part: rho * int sigma sqrt(S) dW_sig ~ rho sqrt(S_n) (dsigma)/a
        X0 = S + rho * np.sqrt(S) * (sig_new - sig) / a

        S_new = np.zeros(na)
        pos = X0 > 0.0
        if np.any(pos):
            X0p = X0[pos]
            taup = tau[pos]
            lam = 2.0 * X0p / taup  # noncentrality/... for BESQ(0): absorption prob exp(-lam)
            Sp = np.zeros(X0p.size)

            big = lam > 100.0
            if np.any(big):
                Xb = X0p[big]
                psi = taup[big] / Xb
                inv = 2.0 / psi
                b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(inv - 1.0)
                acoef = Xb / (1.0 + b2)
                Zq = rng.standard_normal(Xb.size)
                Sp[big] = acoef * (np.sqrt(b2) + Zq) ** 2

            small = ~big
            if np.any(small):
                lam_s = lam[small]
                Nn = rng.poisson(lam_s)  # Poisson(lambda/2) with lambda = 4X0/tau
                Gs = np.zeros(lam_s.size)
                nz = Nn > 0
                if np.any(nz):
                    Gs[nz] = rng.standard_gamma(Nn[nz].astype(np.float64))
                Sp[small] = 0.5 * taup[small] * Gs

            S_new[pos] = Sp

        alive = S_new > 0.0
        if not np.all(alive):
            died = ~alive
            dead_idx_list.append(idx[died])
            dead_sig_list.append(sig_new[died])
            dead_t_list.append(np.full(int(died.sum()), (n + 1) * dt))
            idx = idx[alive]
            S = S_new[alive]
            sig = sig_new[alive]
        else:
            S = S_new
            sig = sig_new

    # surviving paths
    S_T[idx] = S
    sig_T[idx] = sig

    # absorbed paths: S = 0, sigma propagated exactly to T
    if dead_idx_list:
        didx = np.concatenate(dead_idx_list)
        dsig = np.concatenate(dead_sig_list)
        dtm = np.concatenate(dead_t_list)
        rem = np.maximum(T - dtm, 0.0)
        Zd = rng.standard_normal(didx.size)
        sig_T[didx] = dsig * np.exp(-0.5 * a * a * rem + a * np.sqrt(rem) * Zd)
        S_T[didx] = 0.0

    K1 = 0.051022538988
    K2 = 0.07
    K3 = 0.096035989138
    p1 = float(np.mean(np.maximum(S_T - K1, 0.0)))
    p2 = float(np.mean(np.maximum(S_T - K2, 0.0)))
    p3 = float(np.mean(np.maximum(S_T - K3, 0.0)))

    terminal = np.column_stack([S_T, sig_T])
    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(S_T)), float(np.mean(sig_T))],
        "empirical_variance": [float(np.var(S_T, ddof=1)), float(np.var(sig_T, ddof=1))],
        "functionals": {"price_K1": p1, "price_K2": p2, "price_K3": p3},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.004, T=10, seed=42)
    print(out["empirical_mean"], out["functionals"])
