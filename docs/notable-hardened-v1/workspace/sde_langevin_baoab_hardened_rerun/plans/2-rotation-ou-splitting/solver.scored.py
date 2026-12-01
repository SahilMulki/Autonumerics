"""Strang splitting R(h/2) O(h) R(h/2) for the underdamped Langevin harmonic oscillator.

    dq = p dt
    dp = (-omega^2 q - gamma p) dt + sqrt(2 gamma / beta) dW

R: exact flow of the undamped oscillator (a rotation in phase space).
O: friction + noise sub-flow, an OU step in p driven by the supplied increment.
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
        dW = np.asarray(dW, dtype=float)
        if dW.ndim == 3:
            dW = dW[:, :, 0]
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    h = dt
    cR = np.cos(0.5 * OMEGA * h)
    sR = np.sin(0.5 * OMEGA * h)
    c = np.exp(-GAMMA * h)
    sig_O = np.sqrt((1.0 - c * c) / BETA)
    sqh = np.sqrt(h)

    q = np.full(num_paths, Q0, dtype=float)
    p = np.full(num_paths, P0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    def _state(q_, p_):
        return np.stack([q_, p_], axis=1)

    for n in range(Nt):
        if obs:
            Z_prev = _state(q, p)
        # R(h/2)
        q, p = cR * q + (sR / OMEGA) * p, -OMEGA * sR * q + cR * p
        # O(h): consume the supplied increment, standardised
        p = c * p + sig_O * (dW[:, n] / sqh)
        # R(h/2)
        q, p = cR * q + (sR / OMEGA) * p, -OMEGA * sR * q + cR * p
        if obs:
            Z = _state(q, p)
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(Z_prev) + phi(Z)) * dt

    Z = _state(q, p)
    out = {
        "terminal_paths": Z,
        "empirical_mean": [float(v) for v in np.mean(Z, axis=0)],
        "empirical_variance": [float(v) for v in np.var(Z, axis=0, ddof=1)],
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
    print("Exact mean:         [0.38712446282155, -3.58426009757559]")
    print("Exact variance:     [0.011523850096, 0.6538688106293]")
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    r = solve_sde(1000, 0.04, 1.0, observables={"x": lambda a: a[:, 0]})
    print("obs hook:", r["path_integrals"]["x"].shape)
