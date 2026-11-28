import numpy as np

OMEGA, GAMMA, BETA = 4.0, 1.0, 1.0
Q0, P0 = 1.0, 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Explicit Euler-Maruyama for underdamped Langevin in a harmonic well."""
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    sig = np.sqrt(2.0 * GAMMA / BETA)
    q = np.full(num_paths, Q0, dtype=float)
    p = np.full(num_paths, P0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = np.stack([q, p], axis=1) if obs else None
        q_new = q + p * dt
        p_new = p + (-OMEGA**2 * q - GAMMA * p) * dt + sig * dW[:, n]
        q, p = q_new, p_new
        if obs:
            X = np.stack([q, p], axis=1)
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    X = np.stack([q, p], axis=1)
    out = {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in np.mean(X, axis=0)],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if obs:
        out["path_integrals"] = acc
    return out


def _exact(T):
    om, g, b = OMEGA, GAMMA, BETA
    nu = np.sqrt(om**2 - g**2 / 4)
    e = np.exp(-g * T)
    c, s = np.cos(nu * T), np.sin(nu * T)
    mq = np.exp(-g * T / 2) * ((c + g / (2 * nu) * s) * Q0 + s / nu * P0)
    mp = np.exp(-g * T / 2) * (-om**2 * s / nu * Q0 + (c - g / (2 * nu) * s) * P0)
    vq = (1 - e * (c + g / (2 * nu) * s) ** 2) / (b * om**2) - e * s**2 / (b * nu**2)
    vp = (1 - e * (c - g / (2 * nu) * s) ** 2) / b - om**2 * e * s**2 / (b * nu**2)
    return [mq, mp], [vq, vp]


if __name__ == "__main__":
    r = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    em, ev = _exact(1.0)
    print("Empirical mean:    ", r["empirical_mean"], "exact", em)
    print("Empirical variance:", r["empirical_variance"], "exact", ev)
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook:", solve_sde(1000, 0.04, 1.0, dW=dWt)["dt"])
    print("obs hook:", solve_sde(1000, 0.04, 1.0,
                                 observables={"qp": lambda X: X[:, 0] * X[:, 1]}
                                 )["path_integrals"]["qp"].shape)
    for d in (0.02, 0.01):
        rr = solve_sde(100000, d, 1.0, seed=42)
        print(f"dt={d}: mean", rr["empirical_mean"], "var", rr["empirical_variance"])
