"""BAOAB splitting (Leimkuhler-Matthews) for the underdamped Langevin harmonic oscillator.

    dq = p dt
    dp = (-omega^2 q - gamma p) dt + sqrt(2 gamma / beta) dW,   (q, p)(0) = (1, 0)

Per step (h = dt, xi = dW[:, n] / sqrt(h)):
    B(h/2): p -= (h/2) omega^2 q
    A(h/2): q += (h/2) p
    O(h)  : p  = exp(-gamma h) p + sqrt((1 - exp(-2 gamma h)) / beta) xi
    A(h/2): q += (h/2) p
    B(h/2): p -= (h/2) omega^2 q

Every step consumes the supplied Brownian increment; nothing is sampled from the
terminal law and no exact-transition shortcut is taken.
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
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    h = dt
    half = 0.5 * h
    w2 = OMEGA ** 2
    c1 = np.exp(-GAMMA * h)
    c2 = np.sqrt((1.0 - np.exp(-2.0 * GAMMA * h)) / BETA)
    inv_sqrt_h = 1.0 / np.sqrt(h)

    q = np.full(num_paths, Q0, dtype=float)
    p = np.full(num_paths, P0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    X = np.stack([q, p], axis=1)

    for n in range(Nt):
        X_prev = X
        xi = dW[:, n] * inv_sqrt_h
        p = p - half * w2 * q            # B
        q = q + half * p                 # A
        p = c1 * p + c2 * xi             # O
        q = q + half * p                 # A
        p = p - half * w2 * q            # B
        X = np.stack([q, p], axis=1)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * h

    out = {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in np.mean(X, axis=0)],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print("dt used:            ", res["dt"])
    print("Empirical mean:     ", res["empirical_mean"])
    print("Empirical variance: ", res["empirical_variance"])
    print("Exact mean:          [0.387124, -3.584260]")
    print("Exact variance:      [0.0115239, 0.653869]")
    Y = res["terminal_paths"]
    print("Cov[q,p]:           ", float(np.cov(Y[:, 0], Y[:, 1])[0, 1]), "(exact 0.00464994)")

    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    r = solve_sde(1000, 0.04, 1.0, dW=dW)
    print("dW hook: dt =", r["dt"], "shape", r["terminal_paths"].shape)
    r2 = solve_sde(1000, 0.04, 1.0, observables={"q": lambda a: a[:, 0]})
    print("obs hook:", r2["path_integrals"]["q"].shape)
