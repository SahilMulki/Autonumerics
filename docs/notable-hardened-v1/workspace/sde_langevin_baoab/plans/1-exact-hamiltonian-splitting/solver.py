"""Strang splitting R(h/2) O(h) R(h/2) for underdamped Langevin in a harmonic well.

    dq = p dt
    dp = (-omega^2 q - gamma p) dt + sqrt(2 gamma / beta) dW

R(t): exact flow of the Hamiltonian part (rotation in phase space).
O(h): exact Ornstein-Uhlenbeck step of the friction/noise part, driven by the
      supplied Brownian increment of the step.
State columns: (q, p).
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
    if dW.ndim == 3:            # (num_paths, Nt, 1): single noise channel
        dW = dW[:, :, 0]

    # Precomputed constants of the step.
    ch = np.cos(OMEGA * dt / 2.0)
    sh = np.sin(OMEGA * dt / 2.0)
    a = np.exp(-GAMMA * dt)
    noise_scale = np.sqrt((1.0 - a * a) / BETA) / np.sqrt(dt)   # multiplies dW_n

    q = np.full(num_paths, Q0, dtype=float)
    p = np.full(num_paths, P0, dtype=float)
    X = np.empty((num_paths, 2))
    X[:, 0] = q
    X[:, 1] = p

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        q, p = X[:, 0], X[:, 1]
        # R(h/2)
        q1 = ch * q + (sh / OMEGA) * p
        p1 = -OMEGA * sh * q + ch * p
        # O(h), consuming the supplied increment
        p2 = a * p1 + noise_scale * dW[:, n]
        # R(h/2)
        q3 = ch * q1 + (sh / OMEGA) * p2
        p3 = -OMEGA * sh * q1 + ch * p2
        X = np.empty((num_paths, 2))
        X[:, 0] = q3
        X[:, 1] = p3
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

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
    print(f"dt used:            {res['dt']}")
    print(f"Empirical mean:     {res['empirical_mean']}")
    print(f"Empirical variance: {res['empirical_variance']}")
    print("Exact mean:         [0.3871244628215, -3.584260097576]")
    print("Exact variance:     [0.01152385009605, 0.6538688106293]")
    cov = float(np.cov(res["terminal_paths"].T)[0, 1])
    print(f"Empirical cov(q,p): {cov}  (exact 0.004649936354081)")
    # hooks
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dWt)["dt"])
    r = solve_sde(1000, 0.04, 1.0, observables={"q": lambda z: z[:, 0]})
    print("obs hook shape:", r["path_integrals"]["q"].shape)
