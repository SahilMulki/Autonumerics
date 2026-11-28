import numpy as np

OMEGA, GAMMA, BETA, Q0, P0 = 4.0, 1.0, 1.0, 1.0, 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """BAOAB Langevin splitting; O-step consumes the supplied increment."""
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    h = dt
    c1 = np.exp(-GAMMA * h)
    c2 = np.sqrt((1.0 - np.exp(-2.0 * GAMMA * h)) / BETA)
    sq = np.sqrt(h)

    q = np.full(num_paths, Q0, dtype=float)
    p = np.full(num_paths, P0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    def state(q, p):
        return np.stack([q, p], axis=1)

    if obs:
        prev_vals = {k: phi(state(q, p)) for k, phi in obs.items()}

    for n in range(Nt):
        p = p - 0.5 * h * OMEGA**2 * q            # B
        q = q + 0.5 * h * p                       # A
        p = c1 * p + c2 * (dW[:, n] / sq)         # O
        q = q + 0.5 * h * p                       # A
        p = p - 0.5 * h * OMEGA**2 * q            # B
        if obs:
            X = state(q, p)
            for k, phi in obs.items():
                cur = phi(X)
                acc[k] += 0.5 * (prev_vals[k] + cur) * h
                prev_vals[k] = cur

    X = state(q, p)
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


if __name__ == "__main__":
    r = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", r["empirical_mean"])
    print("Empirical variance:", r["empirical_variance"])
    omega, gamma, beta, T = OMEGA, GAMMA, BETA, 1.0
    nu = np.sqrt(omega**2 - gamma**2 / 4)
    e = np.exp(-gamma * T)
    s, c = np.sin(nu * T), np.cos(nu * T)
    mq = np.exp(-gamma * T / 2) * ((c + gamma / (2 * nu) * s) * Q0 + s / nu * P0)
    mp = np.exp(-gamma * T / 2) * (-omega**2 * s / nu * Q0 + (c - gamma / (2 * nu) * s) * P0)
    vq = (1 - e * (c + gamma / (2 * nu) * s)**2) / (beta * omega**2) - e * s**2 / (beta * nu**2)
    vp = (1 - e * (c - gamma / (2 * nu) * s)**2) / beta - omega**2 * e * s**2 / (beta * nu**2)
    print("Exact mean:        ", [float(mq), float(mp)])
    print("Exact variance:    ", [float(vq), float(vp)])
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    po = solve_sde(1000, 0.04, 1.0,
                   observables={"qp": lambda X: X[:, 0] * X[:, 1]})["path_integrals"]["qp"]
    print("obs hook shape:", po.shape)
