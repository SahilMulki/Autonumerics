"""Euler-Maruyama for the Clark-Cameron system (control plan, no Levy area).

    dS = mu dt + dW2,   dU = S dW1,   state columns (S, U), channels (W1, W2).
"""
import numpy as np

MU = 1.0
S_0 = 1.0
U_0 = 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None,
              dW_sub: np.ndarray | None = None) -> dict:
    # dW_sub is accepted and deliberately unused: plain EM drops the Levy area.
    rng = np.random.default_rng(seed)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, 2))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    X = np.empty((num_paths, 2))
    X[:, 0] = S_0
    X[:, 1] = U_0
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        S = X_prev[:, 0]
        U = X_prev[:, 1]
        X = np.empty_like(X_prev)
        X[:, 1] = U + S * dW[:, n, 0]            # U first, with S at the left endpoint
        X[:, 0] = S + MU * dt + dW[:, n, 1]      # then S (exact for additive noise)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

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
    res = solve_sde(num_paths=12000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:     ", res["empirical_mean"])
    print("Empirical variance: ", res["empirical_variance"])
    print("Exact mean:          [2.0, 0.0]; exact variance: [1.0, 2.8333]")
    dt0 = 0.04
    dW = np.sqrt(dt0) * np.random.default_rng(0).standard_normal((1000, 25, 2))
    print("dW hook dt:", solve_sde(1000, dt0, 1.0, dW=dW)["dt"])
    print("obs hook shape:", solve_sde(
        1000, dt0, 1.0, observables={"u2": lambda a: a[:, 1] ** 2}
    )["path_integrals"]["u2"].shape)
