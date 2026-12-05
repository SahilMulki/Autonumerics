import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    sqdt = np.sqrt(dt)

    kappa_v, theta_v, sigma_v, v0 = 0.5, 0.04, 1.0, 0.04
    kappa_r, theta_r, sigma_r, r0 = 0.08, 0.10, 0.09, 0.10
    K = 100.0
    spots = (75.0, 100.0, 125.0)

    C = np.array([[1.0, -0.9, 0.6],
                  [-0.9, 1.0, -0.7],
                  [0.6, -0.7, 1.0]])
    L = np.linalg.cholesky(C)

    # Exact OU coefficients for R
    er = np.exp(-kappa_r * dt)
    r_sd = sigma_r * np.sqrt((1.0 - np.exp(-2.0 * kappa_r * dt)) / (2.0 * kappa_r))

    terminal = np.empty((num_paths, 3))
    pay_sums = {s: 0.0 for s in spots}

    chunk = 50000
    start = 0
    while start < num_paths:
        n = min(chunk, num_paths - start)
        X = np.zeros(n)          # log(S/S0)
        V = np.full(n, v0)
        R = np.full(n, r0)
        IR = np.zeros(n)         # integral of R
        for _ in range(Nt):
            Z = L @ rng.standard_normal((3, n))
            Vp = np.maximum(V, 0.0)
            sV = np.sqrt(Vp)
            # asset (log-Euler, full truncation)
            X += (R - 0.5 * Vp) * dt + sV * sqdt * Z[0]
            # variance (full truncation Euler)
            V = V + kappa_v * (theta_v - Vp) * dt + sigma_v * sV * sqdt * Z[1]
            # rate (exact OU driven by correlated normal)
            Rn = theta_r + (R - theta_r) * er + r_sd * Z[2]
            IR += 0.5 * (R + Rn) * dt
            R = Rn
        D = np.exp(-IR)
        eX = np.exp(X)
        for s in spots:
            pay_sums[s] += float(np.sum(D * np.maximum(s * eX - K, 0.0)))
        terminal[start:start + n, 0] = 100.0 * eX
        terminal[start:start + n, 1] = np.maximum(V, 0.0)
        terminal[start:start + n, 2] = R
        start += n

    functionals = {
        "price_S75": pay_sums[75.0] / num_paths,
        "price_S100": pay_sums[100.0] / num_paths,
        "price_S125": pay_sums[125.0] / num_paths,
    }

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(x) for x in terminal.mean(axis=0)],
        "empirical_variance": [float(x) for x in terminal.var(axis=0, ddof=1)],
        "functionals": {k: float(v) for k, v in functionals.items()},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.004, T=10, seed=42)
    print(out["functionals"], out["empirical_mean"])
