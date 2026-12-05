import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    S0 = 0.07
    sig0 = 0.34
    alpha = 0.8
    rho = -0.6
    rhob2 = 1.0 - rho * rho
    strikes = {
        "price_K1": 0.051022538988,
        "price_K2": 0.07,
        "price_K3": 0.096035989138,
    }

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    N = int(num_paths)

    # Active (possibly alive) paths
    idx = np.arange(N)
    S = np.full(N, S0, dtype=np.float64)
    sig = np.full(N, sig0, dtype=np.float64)

    S_T = np.zeros(N, dtype=np.float64)
    sig_T = np.empty(N, dtype=np.float64)

    dead_groups = []  # (indices, sigma at removal, time of removal)

    drift_l = -0.5 * alpha * alpha * dt
    vol_l = alpha * np.sqrt(dt)
    c_rho = rho / alpha
    tiny = 1e-300

    for n in range(Nt):
        M = S.shape[0]
        if M == 0:
            break
        Z2 = rng.standard_normal(M)
        Zs = rng.standard_normal(M)
        U = rng.random(M)

        # Exact lognormal step for sigma
        sig_new = sig * np.exp(drift_l + vol_l * Z2)

        # Correlated part (frozen sqrt(S) over the step): int sigma dW_sig = dsigma/alpha
        m = S + c_rho * np.sqrt(S) * (sig_new - sig)
        # Time change for the orthogonal part
        v = rhob2 * 0.5 * (sig * sig + sig_new * sig_new) * dt

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            mpos = np.maximum(m, tiny)
            psi = v / mpos  # Var/m^2 for zero-drift BESQ in S units: Var = m*v
            # Quadratic branch
            ip = 2.0 / np.maximum(psi, tiny)
            b2 = ip - 1.0 + np.sqrt(ip) * np.sqrt(np.maximum(ip - 1.0, 0.0))
            a = mpos / (1.0 + b2)
            Sq = a * (np.sqrt(b2) + Zs) ** 2
            # Exponential branch (with point mass at zero = absorption)
            onemp = 2.0 / (psi + 1.0)  # 1 - p
            oneU = 1.0 - U
            Se = np.where(oneU < onemp,
                          (mpos / onemp) * np.log(onemp / oneU),
                          0.0)
            S_new = np.where(psi <= 1.5, Sq, Se)
        S_new = np.where((m > 0.0) & (S > 0.0), S_new, 0.0)
        S_new = np.where(np.isfinite(S_new), S_new, 0.0)

        S = S_new
        sig = sig_new

        # Compaction of absorbed paths
        alive = S > 0.0
        ndead = M - int(np.count_nonzero(alive))
        if ndead > 0 and (ndead > 0.05 * M or n == Nt - 1):
            dmask = ~alive
            t_now = (n + 1) * dt
            dead_groups.append((idx[dmask], sig[dmask].copy(), t_now))
            idx = idx[alive]
            S = S[alive]
            sig = sig[alive]

    # Surviving / remaining paths
    S_T[idx] = S
    sig_T[idx] = sig

    # Absorbed paths: S stays 0; finish sigma exactly in distribution
    for di, ds, t_rem in dead_groups:
        tau = T - t_rem
        S_T[di] = 0.0
        if tau > 1e-15:
            z = rng.standard_normal(di.shape[0])
            sig_T[di] = ds * np.exp(-0.5 * alpha * alpha * tau + alpha * np.sqrt(tau) * z)
        else:
            sig_T[di] = ds

    terminal = np.column_stack([S_T, sig_T])

    # Prices with martingale control variate E[S_T] = S0
    mean_S = float(np.mean(S_T))
    dS = S_T - mean_S
    var_S = float(np.mean(dS * dS))
    functionals = {}
    for name, K in strikes.items():
        P = np.maximum(S_T - K, 0.0)
        mP = float(np.mean(P))
        if var_S > 0:
            b = float(np.mean((P - mP) * dS)) / var_S
        else:
            b = 0.0
        functionals[name] = float(mP - b * (mean_S - S0))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))],
        "empirical_variance": [float(np.var(terminal[:, 0], ddof=1)),
                               float(np.var(terminal[:, 1], ddof=1))],
        "functionals": functionals,
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=100000, dt=0.004, T=10, seed=42)
    print(res["functionals"], res["empirical_mean"])
