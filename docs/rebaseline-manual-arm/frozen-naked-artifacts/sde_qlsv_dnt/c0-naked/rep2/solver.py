import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    n = int(num_paths)

    kappa = 2.58
    eta = 0.043
    sig = 1.0
    rho = -0.36
    V0 = 0.114
    srho = np.sqrt(1.0 - rho * rho)

    # Exact CIR transition parameters
    ekt = np.exp(-kappa * dt)
    cfac = sig * sig * (1.0 - ekt) / (4.0 * kappa)
    df = 4.0 * kappa * eta / (sig * sig)

    # Transformed variable X = 1/(0.01*S) = 100/S : dX = V/X dt - sqrt(V) dW1
    # i.e. a time-changed Bessel(3) process; simulate as |3D Brownian motion|.
    lo = 100.0 / 150.0  # S = 150
    hi = 100.0 / 50.0   # S = 50

    spots = [75.0, 100.0, 125.0]
    X = [np.full(n, 100.0 / s) for s in spots]
    W = [np.ones(n) for _ in spots]

    V = np.full(n, V0)

    for _ in range(Nt):
        lam = V * (ekt / cfac)
        Vn = cfac * rng.noncentral_chisquare(df, lam)
        IV = 0.5 * (V + Vn) * dt
        IW2 = (Vn - V - kappa * eta * dt + kappa * IV) / sig
        Z = rng.standard_normal((3, n))
        sIV = np.sqrt(IV)
        dB1 = -(rho * IW2 + srho * sIV * Z[0])
        dB2sq = (sIV * Z[1]) ** 2 + (sIV * Z[2]) ** 2
        a = np.maximum(IV, 1e-300)

        for k in range(len(spots)):
            x0 = X[k]
            y = x0 + dB1
            x1 = np.sqrt(y * y + dB2sq)
            inside = (x1 > lo) & (x1 < hi)
            dlo0 = np.maximum(x0 - lo, 0.0)
            dlo1 = np.maximum(x1 - lo, 0.0)
            dhi0 = np.maximum(hi - x0, 0.0)
            dhi1 = np.maximum(hi - x1, 0.0)
            plo = np.exp(-2.0 * dlo0 * dlo1 / a)
            phi = np.exp(-2.0 * dhi0 * dhi1 / a)
            W[k] *= np.where(inside, (1.0 - plo) * (1.0 - phi), 0.0)
            X[k] = x1

        V = Vn

    S100 = 100.0 / X[1]
    terminal = np.column_stack([S100, V])

    functionals = {
        "no_touch_S75": float(np.mean(W[0])),
        "no_touch_S100": float(np.mean(W[1])),
        "no_touch_S125": float(np.mean(W[2])),
    }

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in np.mean(terminal, axis=0)],
        "empirical_variance": [float(v) for v in np.var(terminal, axis=0, ddof=1)],
        "functionals": functionals,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=20000, dt=0.002, T=1, seed=42)
    print(out["functionals"], out["empirical_mean"])
