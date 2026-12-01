"""Stochastic RK4 (Wong-Zakai) for the underdamped Langevin oscillator.

    dq = p dt
    dp = (-omega^2 q - gamma p) dt + sqrt(2 gamma / beta) dW,   (q, p)(0) = (1, 0)

Within each step the Brownian increment enters as a constant forcing rate
eta = Bvec * dW_n / h, and one classical RK4 step is taken on the full drift.
The same eta is used in all four stages.  No operator splitting.
"""
import numpy as np

OMEGA = 7.25
GAMMA = 1.0
BETA = 1.0
Q0 = 1.0
P0 = 0.0
SIGMA = np.sqrt(2.0 * GAMMA / BETA)


def _f(X):
    """Deterministic drift, X has shape (M, 2) with columns (q, p)."""
    out = np.empty_like(X)
    out[:, 0] = X[:, 1]
    out[:, 1] = -OMEGA ** 2 * X[:, 0] - GAMMA * X[:, 1]
    return out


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
        if dW.ndim == 3:          # (M, Nt, 1) -> (M, Nt)
            dW = dW[:, :, 0]
        num_paths = dW.shape[0]
        Nt = dW.shape[1]
        dt = T / Nt
    h = dt

    X = np.empty((num_paths, 2))
    X[:, 0] = Q0
    X[:, 1] = P0
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    eta = np.zeros((num_paths, 2))          # q column stays zero
    for n in range(Nt):
        X_prev = X
        eta[:, 1] = SIGMA * dW[:, n] / h    # a rate: its integral over the step is SIGMA * dW
        k1 = _f(X) + eta
        k2 = _f(X + 0.5 * h * k1) + eta
        k3 = _f(X + 0.5 * h * k2) + eta
        k4 = _f(X + h * k3) + eta
        X = X + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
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
    print("Empirical mean:     ", res["empirical_mean"])
    print("Empirical variance: ", res["empirical_variance"])
    print("Empirical cov(q,p): ", float(np.cov(res["terminal_paths"].T)[0, 1]))
    print("dt used:", res["dt"])
    print("Exact mean:     [0.387124, -3.584260]")
    print("Exact variance: [0.0115239, 0.653869]")
    # hook checks
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    r = solve_sde(1000, 0.04, 1.0, dW=dWt)
    print("dW hook: dt =", r["dt"], "Nt-implied")
    r2 = solve_sde(1000, 0.04, 1.0,
                   observables={"q": lambda X: X[:, 0],
                                "tanh": lambda X: np.tanh(X[:, 0] + 0.25 * X[:, 1])})
    print("obs hook:", {k: v.shape for k, v in r2["path_integrals"].items()})
