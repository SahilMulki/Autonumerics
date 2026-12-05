import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    S0 = 0.07
    sig0 = 0.34
    a = 0.8
    rho = -0.6
    rb2 = 1.0 - rho * rho
    c = rho / a
    sq = np.sqrt(dt)
    lam_thr = 200.0

    n = int(num_paths)
    S = np.full(n, S0, dtype=np.float64)
    sig = np.full(n, sig0, dtype=np.float64)

    drift_log = -0.5 * a * a * dt
    vol_log = a * sq

    for _ in range(Nt):
        z2 = rng.standard_normal(n)
        zp = rng.standard_normal(n)

        # exact lognormal step for sigma
        sig_new = sig * np.exp(drift_log + vol_log * z2)

        # correlated part: rho*sigma*sqrt(S) dW_sigma = (rho/a) sqrt(S) dsigma
        Sp = S + c * np.sqrt(S) * (sig_new - sig)
        np.maximum(Sp, 0.0, out=Sp)

        # independent part: CEV(1/2) over clock u = (1-rho^2) * int sigma^2 dt
        u = rb2 * 0.5 * (sig * sig + sig_new * sig_new) * dt
        np.maximum(u, 1e-300, out=u)

        # Gaussian (Euler) step where absorption is negligible
        Sn = Sp + np.sqrt(u * Sp) * zp

        # exact absorbing BESQ(0) transition where it matters
        lam = 2.0 * Sp / u
        idx = np.nonzero((Sp > 0.0) & (lam < lam_thr))[0]
        if idx.size:
            N = rng.poisson(lam[idx])
            G = rng.gamma(N.astype(np.float64))
            Sn[idx] = 0.5 * u[idx] * G

        np.maximum(Sn, 0.0, out=Sn)
        S = Sn
        sig = sig_new

    K1 = 0.051022538988
    K2 = 0.07
    K3 = 0.096035989138

    p1 = float(np.mean(np.maximum(S - K1, 0.0)))
    p2 = float(np.mean(np.maximum(S - K2, 0.0)))
    p3 = float(np.mean(np.maximum(S - K3, 0.0)))

    terminal = np.column_stack((S, sig))
    ddof = 1 if n > 1 else 0

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(S)), float(np.mean(sig))],
        "empirical_variance": [float(np.var(S, ddof=ddof)), float(np.var(sig, ddof=ddof))],
        "functionals": {
            "price_K1": p1,
            "price_K2": p2,
            "price_K3": p3,
        },
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.004, T=10, seed=42)
    print(out["empirical_mean"], out["functionals"])
