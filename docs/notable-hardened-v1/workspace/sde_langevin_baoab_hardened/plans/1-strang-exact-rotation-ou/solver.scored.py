"""Strang splitting R(dt/2) O(dt) R(dt/2) for underdamped Langevin in a harmonic well.

    dq = p dt
    dp = (-omega^2 q - gamma p) dt + sqrt(2 gamma / beta) dW,   (q, p)(0) = (1, 0)

R: exact flow of  dq = p dt, dp = -omega^2 q dt  (rotation).
O: exact flow of  dp = -gamma p dt + sqrt(2 gamma/beta) dW  with q frozen.
Every step consumes the supplied Brownian increment, so the scheme converges pathwise.
"""
import numpy as np

OMEGA = 7.25
GAMMA = 1.0
BETA = 1.0
Q0 = 1.0
P0 = 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))  # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
    if dW.ndim == 3:  # (num_paths, Nt, 1) tolerated
        dW = dW[:, :, 0]

    h = dt
    c = np.cos(OMEGA * h / 2.0)
    s = np.sin(OMEGA * h / 2.0)
    s_over_w = s / OMEGA
    w_s = OMEGA * s
    e = np.exp(-GAMMA * h)
    noise = np.sqrt((1.0 - np.exp(-2.0 * GAMMA * h)) / BETA)
    inv_sqrt_h = 1.0 / np.sqrt(h)

    q = np.full(num_paths, Q0, dtype=float)
    p = np.full(num_paths, P0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    def phi_vals(qv, pv):
        X = np.stack([qv, pv], axis=1)
        return {k: np.asarray(phi(X), dtype=float) for k, phi in obs.items()}

    prev_vals = phi_vals(q, p) if obs else None

    for n in range(Nt):
        xi = dW[:, n] * inv_sqrt_h
        # R(h/2): old q and p on both lines
        q1 = c * q + s_over_w * p
        p1 = -w_s * q + c * p
        # O(h): exact OU sub-flow on p
        p1 = e * p1 + noise * xi
        # R(h/2)
        q = c * q1 + s_over_w * p1
        p = -w_s * q1 + c * p1

        if obs:
            vals = phi_vals(q, p)
            for k in obs:
                acc[k] += 0.5 * (prev_vals[k] + vals[k]) * h
            prev_vals = vals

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


if __name__ == "__main__":
    res = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", res["empirical_mean"])
    print("Empirical variance:", res["empirical_variance"])
    print("Exact mean:         [0.387124, -3.584260]")
    print("Exact variance:     [0.0115239, 0.653869]")
    print("dt used:", res["dt"])
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    o = solve_sde(1000, 0.04, 1.0, observables={"q": lambda a: a[:, 0]})
    print("obs hook:", o["path_integrals"]["q"].shape)
