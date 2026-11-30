"""Strang splitting with exact Hamiltonian flow (H-O-H) for the underdamped
harmonic oscillator.  Formerly BAOAB (Verlet B/A half-steps around the O step).

    dq = p dt
    dp = (-omega**2 q - gamma p) dt + sqrt(2 gamma / beta) dW

State is (q, p) in columns (0, 1).  One step of size h:

    H(h/2): exact flow of dq = p, dp = -omega**2 q   (a rotation, no Verlet phase error)
    O     : p = a p + sqrt((1 - a**2)/beta) * dW_n / sqrt(h),   a = exp(-gamma h)
    H(h/2): as above

The O sub-step consumes the supplied Brownian increment dW[:, n]; no other
randomness is drawn, so the common-random-number order study is meaningful.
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
    a = np.exp(-GAMMA * h)
    c = np.sqrt((1.0 - a * a) / BETA) / np.sqrt(h)    # multiplies the supplied increment
    cs = np.cos(0.5 * h * OMEGA)
    sn = np.sin(0.5 * h * OMEGA)
    hq = sn / OMEGA          # H half-flow:  q' = cs q + hq p
    hp = OMEGA * sn          #               p' = cs p - hp q

    q = np.full(num_paths, Q0, dtype=float)
    p = np.full(num_paths, P0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    X = np.stack([q, p], axis=1)

    for n in range(Nt):
        X_prev = X
        # H(h/2): exact harmonic flow
        q, p = cs * q + hq * p, cs * p - hp * q
        # O (consumes the supplied increment)
        p = a * p + c * dW[:, n]
        # H(h/2)
        q, p = cs * q + hq * p, cs * p - hp * q
        X = np.stack([q, p], axis=1)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * h

    out = {
        "terminal_paths": X,
        "empirical_mean": [float(m) for m in np.mean(X, axis=0)],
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
    Z = res["terminal_paths"]
    print("Empirical cov(q,p): ", float(np.cov(Z[:, 0], Z[:, 1])[0, 1]))
    print("Exact mean:         ", [0.3871244628215, -3.584260097576])
    print("Exact variance:     ", [0.01152385009605, 0.6538688106293])
    print("Exact cov(q,p):      0.004649936354081")
    # hooks
    dWt = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dWt)["dt"])
    r = solve_sde(1000, 0.04, 1.0, observables={"q": lambda Z: Z[:, 0]})
    print("obs hook shape:", r["path_integrals"]["q"].shape)
