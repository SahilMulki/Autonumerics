"""Non-commutative Milstein for the Clark-Cameron-type system

    dS = mu dt + dW2,   dU = S dW1,   state (S, U), independent W1 (drives U), W2 (drives S).

Per step k (left-point S_k):
    U <- U + (S_k + 0.5*mu*dt) * dW1 + I21
    S <- S + mu*dt + dW2
with I21 = int (W2(s)-W2(t_k)) dW1(s) assembled from the sub-increments dW_sub
(left-point sum). When dW_sub is withheld (legal under the contract: the kernel
drops it when it would not fit its memory cap) the code does NOT fail: it falls
back to the conditional mean 0.5*dW1*dW2 and emits a RuntimeWarning. That
fallback is only order 0.5 on U (Euler-Maruyama plus the drift projection).
The drift-coupling integral I_(0,1) is deliberately replaced by its conditional
mean (dt/2)*dW1, computed from dW alone, so the scheme still discretises at dt.
"""
import warnings

import numpy as np

MU = 1.0
S_0 = 1.0
U_0 = 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              dW_sub: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, 2))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    S = np.full(num_paths, S_0, dtype=float)
    U = np.full(num_paths, U_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    def _state(S_, U_):
        return np.stack([S_, U_], axis=1)

    if dW_sub is None:
        warnings.warn(
            "dW_sub not supplied: using the conditional-mean Levy area 0.5*dW1*dW2 "
            "(strong order 0.5 on U, not the plan's order 1.0)",
            RuntimeWarning, stacklevel=2)

    for n in range(Nt):
        X_prev = _state(S, U) if obs else None
        dW1 = dW[:, n, 0]
        dW2 = dW[:, n, 1]
        if dW_sub is not None:
            w1 = dW_sub[:, n, :, 0]
            w2 = dW_sub[:, n, :, 1]
            W2_left = np.cumsum(w2, axis=1) - w2      # exclusive partial sums (Ito left point)
            I21 = np.sum(W2_left * w1, axis=1)
        else:
            I21 = 0.5 * dW1 * dW2                     # conditional-mean Levy area
        U = U + (S + 0.5 * MU * dt) * dW1 + I21       # uses S at the left endpoint
        S = S + MU * dt + dW2
        if obs:
            X = _state(S, U)
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    X = _state(S, U)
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
    T, dt0 = 1.0, 0.04
    Nt, K = 25, 256
    dt = T / Nt

    # Plan run: 12000 paths, real sub-increments, generated in chunks to bound memory.
    chunks, M, CH = [], 12000, 2000
    for i in range(M // CH):
        r = np.random.default_rng(42 + i)
        fine = np.sqrt(dt / K) * r.standard_normal((CH, Nt, K, 2))
        res = solve_sde(CH, dt0, T, seed=42, dW=fine.sum(axis=2), dW_sub=fine)
        chunks.append(res["terminal_paths"])
        del fine
    X = np.concatenate(chunks)
    print(f"Empirical mean:     {np.mean(X, axis=0)}   (exact [2, 0])")
    print(f"Empirical variance: {np.var(X, axis=0, ddof=1)}   (exact [1, 2.8333])")

    # Pathwise strong error vs a fine-grid reference on the same Brownian path (graded setup).
    r = np.random.default_rng(42)
    fine = np.sqrt(dt / K) * r.standard_normal((1000, Nt, K, 2))
    dWc = fine.sum(axis=2)
    num = solve_sde(1000, dt0, T, dW=dWc, dW_sub=fine)["terminal_paths"]
    ref = solve_sde(1000, T / (Nt * K), T, dW=fine.reshape(1000, Nt * K, 2))["terminal_paths"]
    rel = np.sqrt(np.mean((num - ref) ** 2, axis=0)) / np.sqrt(np.mean(ref ** 2, axis=0))
    print(f"strong rel err per component (S, U): {rel}   (gate < 0.02)")
    del fine

    # Hook checks.
    dWt = np.sqrt(dt) * np.random.default_rng(0).standard_normal((500, Nt, 2))
    print("dW hook dt:", solve_sde(500, dt0, T, dW=dWt)["dt"])
    po = solve_sde(500, dt0, T, observables={"U2": lambda a: a[:, 1] ** 2})
    print("obs hook:", po["path_integrals"]["U2"].shape)
