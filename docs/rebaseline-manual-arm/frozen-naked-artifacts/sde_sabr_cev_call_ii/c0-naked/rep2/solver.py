import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    S0 = 0.07
    sig0 = 0.4
    alpha = 0.8
    rho = -0.6
    rhob2 = 1.0 - rho * rho
    strikes = [0.051022538988, 0.07, 0.096035989138]

    n = int(num_paths)
    S_T = np.zeros(n)
    sig_T = np.zeros(n)

    idx = np.arange(n)
    s = np.full(n, S0)
    v = np.full(n, sig0)

    dead_idx = []
    dead_sig = []
    dead_t = []

    sq_dt = np.sqrt(dt)
    drift_v = -0.5 * alpha * alpha * dt
    compact_every = 10

    for k in range(Nt):
        m = s.size
        if m == 0:
            break
        z = rng.standard_normal(m)
        v_new = v * np.exp(alpha * sq_dt * z + drift_v)

        # correlated part (Euler, frozen sqrt(S)), using int sigma dZ = dsigma/alpha exactly
        shift = s + rho * np.sqrt(s) * (v_new - v) / alpha
        s0 = np.maximum(shift, 0.0)

        # independent part: exact BESQ(0) step with time change tau = rhob^2 * int sigma^2 dt / 4
        tau = rhob2 * dt * (v * v + v_new * v_new) / 8.0
        tau = np.maximum(tau, 1e-300)
        lam = s0 / (2.0 * tau)

        s_new = np.zeros(m)
        big = lam > 1e12
        small = ~big
        if np.any(small):
            Np = rng.poisson(lam[small])
            g = np.zeros(Np.size)
            pos = Np > 0
            if np.any(pos):
                g[pos] = rng.standard_gamma(Np[pos].astype(np.float64))
            s_new[small] = 2.0 * tau[small] * g
        if np.any(big):
            zb = rng.standard_normal(int(big.sum()))
            sb = s0[big]
            s_new[big] = np.maximum(sb + 2.0 * np.sqrt(sb * tau[big]) * zb, 0.0)

        s = s_new
        v = v_new

        if ((k + 1) % compact_every == 0) or (k == Nt - 1):
            alive = s > 0.0
            if not np.all(alive):
                dmask = ~alive
                dead_idx.append(idx[dmask])
                dead_sig.append(v[dmask])
                dead_t.append(np.full(int(dmask.sum()), (k + 1) * dt))
                idx = idx[alive]
                s = s[alive]
                v = v[alive]

    # alive paths at T
    S_T[idx] = s
    sig_T[idx] = v

    # dead paths: S stays 0, sigma evolved exactly from death time to T
    if dead_idx:
        di = np.concatenate(dead_idx)
        ds = np.concatenate(dead_sig)
        dtm = np.concatenate(dead_t)
        rem = np.maximum(T - dtm, 0.0)
        zz = rng.standard_normal(di.size)
        sig_T[di] = ds * np.exp(alpha * np.sqrt(rem) * zz - 0.5 * alpha * alpha * rem)
        S_T[di] = 0.0

    paths = np.column_stack([S_T, sig_T])

    prices = [float(np.mean(np.maximum(S_T - K, 0.0))) for K in strikes]

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(paths[:, 0])), float(np.mean(paths[:, 1]))],
        "empirical_variance": [float(np.var(paths[:, 0], ddof=1)),
                               float(np.var(paths[:, 1], ddof=1))],
        "functionals": {
            "price_K1": prices[0],
            "price_K2": prices[1],
            "price_K3": prices[2],
        },
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=100000, dt=0.004, T=10, seed=42)
    print(res["functionals"], res["empirical_mean"])
