import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    sqdt = np.sqrt(dt)

    kappa_v, theta_v, sigma_v, v0 = 0.5, 0.04, 1.0, 0.04
    a_r, b_r, sigma_r, r0 = 0.08, 0.10, 0.09, 0.10
    K = 100.0
    spots = (75.0, 100.0, 125.0)

    C = np.array([[1.0, -0.9, 0.6],
                  [-0.9, 1.0, -0.7],
                  [0.6, -0.7, 1.0]])
    L = np.linalg.cholesky(C)
    l10, l11 = L[1, 0], L[1, 1]
    l20, l21, l22 = L[2, 0], L[2, 1], L[2, 2]

    X_all = np.empty(num_paths)   # log(S_T / S0)
    V_all = np.empty(num_paths)
    R_all = np.empty(num_paths)
    I_all = np.empty(num_paths)   # integral of R (left-point, consistent with S drift)

    chunk = 200000
    start = 0
    while start < num_paths:
        m = min(chunk, num_paths - start)
        X = np.zeros(m)
        V = np.full(m, v0)
        R = np.full(m, r0)
        I = np.zeros(m)
        Vp = np.empty(m)
        sv = np.empty(m)
        dW1 = np.empty(m)
        dW2 = np.empty(m)
        dW3 = np.empty(m)
        tmp = np.empty(m)
        for _ in range(Nt):
            Z = rng.standard_normal((3, m))
            np.multiply(Z[0], sqdt, out=dW1)
            np.multiply(Z[0], l10 * sqdt, out=dW2)
            dW2 += (l11 * sqdt) * Z[1]
            np.multiply(Z[0], l20 * sqdt, out=dW3)
            dW3 += (l21 * sqdt) * Z[1]
            dW3 += (l22 * sqdt) * Z[2]

            np.maximum(V, 0.0, out=Vp)
            np.sqrt(Vp, out=sv)

            # log S (log-Euler, full truncation)
            np.multiply(Vp, -0.5, out=tmp)
            tmp += R
            tmp *= dt
            X += tmp
            np.multiply(sv, dW1, out=tmp)
            X += tmp

            # discount integral (left point, makes D*S an exact discrete martingale)
            I += R * dt

            # variance (full truncation Euler)
            np.subtract(theta_v, Vp, out=tmp)
            tmp *= kappa_v * dt
            V += tmp
            np.multiply(sv, dW2, out=tmp)
            tmp *= sigma_v
            V += tmp

            # short rate (Euler, OU)
            np.subtract(b_r, R, out=tmp)
            tmp *= a_r * dt
            R += tmp
            R += sigma_r * dW3

        X_all[start:start + m] = X
        V_all[start:start + m] = np.maximum(V, 0.0)
        R_all[start:start + m] = R
        I_all[start:start + m] = I
        start += m

    D = np.exp(-I_all)
    eX = np.exp(X_all)

    functionals = {}
    for S0 in spots:
        ST = S0 * eX
        Y = D * np.maximum(ST - K, 0.0)
        Xc = D * ST  # control variate, E = S0 exactly
        if num_paths > 1:
            cov = np.cov(Y, Xc, ddof=1)
            beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
        else:
            beta = 0.0
        price = float(np.mean(Y) - beta * (np.mean(Xc) - S0))
        functionals["price_S%d" % int(S0)] = price

    S100 = 100.0 * eX
    terminal = np.column_stack([S100, V_all, R_all])
    ddof = 1 if num_paths > 1 else 0
    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(x) for x in terminal.mean(axis=0)],
        "empirical_variance": [float(x) for x in terminal.var(axis=0, ddof=ddof)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=20000, dt=0.004, T=10, seed=42)
    print(out["functionals"], out["empirical_mean"])
