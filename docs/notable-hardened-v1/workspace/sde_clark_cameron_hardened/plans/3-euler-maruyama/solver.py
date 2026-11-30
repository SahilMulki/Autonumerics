"""Euler-Maruyama with conditional-mean corrections for the Clark-Cameron system.

    dS = mu dt + dW2,   dU = S dW1,   state columns (S, U), channels (W1, W2).

The U step is Euler-Maruyama (S at the left endpoint) plus the conditional means,
given the step's dW, of the two integrals EM drops from S's motion inside the step:

    I_(2,1) = int (W2(s)-W2(t_k)) dW1(s)   ->  E[. | dW1, dW2] = 0.5 * dW1 * dW2
    mu * I_(0,1) = mu * int (s-t_k) dW1(s) ->  E[. | dW1]      = 0.5 * mu * dt * dW1

Both are built from dW alone: dW_sub is NOT used, so the Levy area stays dropped and
the strong order stays 0.5. What the two terms buy is the weak (distributional) bias
in Var U: the left Riemann sum of E[S^2] loses dt^2/2 + mu*E[S]*dt^2 per step under
plain EM; the conditional means restore the mu cross term exactly and half of dt^2/2.
"""
import numpy as np

MU = 1.0
S_0 = 1.0
U_0 = 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None,
              dW_sub: np.ndarray | None = None) -> dict:
    # dW_sub is accepted and deliberately unused: the Levy area stays dropped.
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
        dW1 = dW[:, n, 0]
        dW2 = dW[:, n, 1]
        # U first, with S at the left endpoint, plus the conditional-mean corrections
        X[:, 1] = U + (S + 0.5 * MU * dt) * dW1 + 0.5 * dW1 * dW2
        X[:, 0] = S + MU * dt + dW2             # then S (exact for additive noise)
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
