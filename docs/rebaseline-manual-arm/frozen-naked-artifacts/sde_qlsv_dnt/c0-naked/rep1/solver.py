import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    sdt = np.sqrt(dt)

    kappa, eta, sigma, rho = 2.58, 0.043, 1.0, -0.36
    V0 = 0.114
    rhoc = np.sqrt(1.0 - rho * rho)

    # Transformed variable u = 100/S:  du = (V/u) dt - sqrt(V) dW1  (Bessel-3 type)
    # Corridor S in (50,150)  <=>  u in (2/3, 2)
    L = 100.0 / 150.0
    U = 100.0 / 50.0
    spots = [75.0, 100.0, 125.0]
    n = num_paths

    u = [np.full(n, 100.0 / s) for s in spots]
    w = [np.ones(n) for _ in spots]  # survival weights (bridge-corrected)

    V = np.full(n, V0)

    for _ in range(Nt):
        z2 = rng.standard_normal(n)
        z1 = rho * z2 + rhoc * rng.standard_normal(n)
        dW1 = z1 * sdt
        dW2 = z2 * sdt

        Vp = np.maximum(V, 0.0)
        sV = np.sqrt(Vp)
        Vdt = Vp * dt
        denom = np.where(Vdt > 0.0, Vdt, np.inf)

        for k in range(3):
            u0 = u[k]
            a = u0 - sV * dW1
            # drift-implicit step: u1 = a + Vdt/u1  -> positive root
            u1 = 0.5 * (a + np.sqrt(a * a + 4.0 * Vdt))
            inside = (u1 > L) & (u1 < U)
            wk = w[k] * inside
            # Brownian-bridge crossing probabilities (diffusion coeff sqrt(V) over step)
            dl0 = u0 - L
            dl1 = u1 - L
            du0 = U - u0
            du1 = U - u1
            pL = np.exp(-2.0 * np.maximum(dl0, 0.0) * np.maximum(dl1, 0.0) / denom)
            pU = np.exp(-2.0 * np.maximum(du0, 0.0) * np.maximum(du1, 0.0) / denom)
            pL = np.where(Vdt > 0.0, pL, 0.0)
            pU = np.where(Vdt > 0.0, pU, 0.0)
            wk = wk * (1.0 - pL) * (1.0 - pU)
            w[k] = wk
            u[k] = u1

        # full-truncation Euler for variance
        V = V + kappa * (eta - Vp) * dt + sigma * sV * dW2

    probs = [float(np.mean(wk)) for wk in w]

    S100 = 100.0 / u[1]
    VT = np.maximum(V, 0.0)
    terminal = np.column_stack([S100, VT])

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))],
        "empirical_variance": [float(np.var(terminal[:, 0], ddof=1)),
                               float(np.var(terminal[:, 1], ddof=1))],
        "functionals": {
            "no_touch_S75": probs[0],
            "no_touch_S100": probs[1],
            "no_touch_S125": probs[2],
        },
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=100000, dt=0.002, T=1, seed=42)
    print(res["functionals"], res["empirical_mean"])
