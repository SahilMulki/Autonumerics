"""Milstein scheme for the Clark-Cameron system with the iterated integral I_(2,1)
assembled from the supplied sub-increments.

    dS = mu dt + dW2,   dU = S dW1,   state (S, U), channels (W1, W2) independent.

U_{k+1} = U_k + S_k dW1_k + I_(2,1) + mu*(dt/2)*dW1_k,
    I_(2,1) = int (W2(s) - W2(t_k)) dW1(s),
(the last term is the conditional mean E[ mu*int (s-t_k) dW1 | dW1 ]; it comes from the step
increment dW1 alone, not from dW_sub, and removes the O(dt) bias of the left-point S_k in Var U)
S_{k+1} = S_k + mu dt + dW2_k  (additive noise: Euler == Milstein == exact).
The state advances once per step of dW; dW_sub only supplies I_(2,1).
"""
import numpy as np

MU = 1.0
S_0 = 1.0
U_0 = 0.0


def _levy_I21(dW_sub_k, dW1, dW2):
    """I_(2,1) on one step from the left-point (Ito) sum over sub-increments."""
    if dW_sub_k is None:
        # conditional mean of the iterated integral given the step increments
        return 0.5 * dW1 * dW2
    w1 = dW_sub_k[:, :, 0]
    w2 = dW_sub_k[:, :, 1]
    w2_left = np.cumsum(w2, axis=1) - w2          # exclusive partial sums
    return np.einsum("ij,ij->i", w2_left, w1)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None,
              dW_sub: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, 2))
        dW_sub = None            # no sub-increments consistent with a self-drawn dW
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    S = np.full(num_paths, S_0, dtype=float)
    U = np.full(num_paths, U_0, dtype=float)
    X = np.stack([S, U], axis=1)

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        S_k, U_k = X_prev[:, 0], X_prev[:, 1]
        dW1 = dW[:, n, 0]
        dW2 = dW[:, n, 1]
        sub_k = None if dW_sub is None else dW_sub[:, n]
        I21 = _levy_I21(sub_k, dW1, dW2)
        # S_k is the LEFT endpoint; MU*0.5*dt*dW1 is the conditional mean of the dropped
        # drift-coupling term MU*int (s-t_k) dW1 given dW1 (uses the step increment only)
        U_new = U_k + (S_k + 0.5 * MU * dt) * dW1 + I21
        S_new = S_k + MU * dt + dW2
        X = np.stack([S_new, U_new], axis=1)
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
    M, dt, T = 12000, 0.04, 1.0
    Nt = round(T / dt)
    rng = np.random.default_rng(42)
    K = 256
    # explicit sub-increments, aggregated to dW, in chunks of the contract's shape
    sub = np.sqrt(dt / K) * rng.standard_normal((2000, Nt, K, 2))
    res = solve_sde(2000, dt, T, seed=42, dW=sub.sum(axis=2), dW_sub=sub)
    print("sub-increment run (2000 paths) mean:", res["empirical_mean"],
          "var:", res["empirical_variance"])
    del sub

    res = solve_sde(num_paths=M, dt=dt, T=T, seed=42)
    print("Empirical mean:    ", res["empirical_mean"])
    print("Empirical variance:", res["empirical_variance"])
    print("(exact: mean [2, 0], variance [1, 2.8333])")

    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25, 2))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dWt)["dt"])
    po = solve_sde(1000, 0.04, 1.0,
                   observables={"u2": lambda a: a[:, 1] ** 2})["path_integrals"]["u2"]
    print("obs hook shape:", po.shape)
