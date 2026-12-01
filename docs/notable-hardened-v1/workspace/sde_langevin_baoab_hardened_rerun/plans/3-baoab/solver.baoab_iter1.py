"""BAOAB (Leimkuhler-Matthews) splitting for underdamped Langevin dynamics in a
harmonic well.

    dq = p dt
    dp = (-omega^2 q - gamma p) dt + sqrt(2 gamma / beta) dW

One step of size h:  B (half kick) - A (half drift) - O (exact OU in p, driven by the
supplied Brownian increment) - A - B.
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
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        dW = np.asarray(dW)
        if dW.ndim == 3:
            dW = dW[:, :, 0]
        num_paths = dW.shape[0]
        Nt = dW.shape[1]
        dt = T / Nt

    h = dt
    w2 = OMEGA ** 2
    c = np.exp(-GAMMA * h)
    sig_O = np.sqrt((1.0 - c * c) / BETA)
    inv_sqrt_h = 1.0 / np.sqrt(h)

    q = np.full(num_paths, Q0, dtype=float)
    p = np.full(num_paths, P0, dtype=float)

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    Z = np.empty((num_paths, 2))
    if obs:
        Z[:, 0] = q
        Z[:, 1] = p
        phi_prev = {k: np.asarray(phi(Z), dtype=float) for k, phi in obs.items()}

    for n in range(Nt):
        # B
        p = p - w2 * q * (0.5 * h)
        # A
        q = q + p * (0.5 * h)
        # O: exact friction + noise, consuming the supplied increment
        p = c * p + sig_O * (dW[:, n] * inv_sqrt_h)
        # A
        q = q + p * (0.5 * h)
        # B
        p = p - w2 * q * (0.5 * h)
        if obs:
            Z = np.empty((num_paths, 2))
            Z[:, 0] = q
            Z[:, 1] = p
            for k, phi in obs.items():
                cur = np.asarray(phi(Z), dtype=float)
                acc[k] += 0.5 * (phi_prev[k] + cur) * dt
                phi_prev[k] = cur

    X = np.empty((num_paths, 2))
    X[:, 0] = q
    X[:, 1] = p
    out = {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in np.mean(X, axis=0)],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", res["empirical_mean"])
    print("Empirical variance:", res["empirical_variance"])
    print("Exact mean:         [0.38712446282155, -3.58426009757559]")
    print("Exact variance:     [0.011523850096, 0.6538688106293]")
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    r = solve_sde(1000, 0.04, 1.0, observables={"q": lambda Z: Z[:, 0]})
    print("obs hook shape:", r["path_integrals"]["q"].shape)
