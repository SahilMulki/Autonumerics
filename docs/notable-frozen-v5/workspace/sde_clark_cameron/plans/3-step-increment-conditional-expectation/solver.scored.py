import numpy as np

S_0, U_0, MU = 1.0, 0.0, 1.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              dW_sub: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Clark-Cameron control: uses only the step increments dW (dW_sub is not read).

    Channel convention: dW[..., 0] = W1 (drives U), dW[..., 1] = W2 (drives S).
    """
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, 2))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    S = np.full(num_paths, S_0, dtype=float)
    U = np.full(num_paths, U_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    if obs:
        X = np.stack([S, U], axis=1)

    for n in range(Nt):
        dW1 = dW[:, n, 0]
        dW2 = dW[:, n, 1]
        S_new = S + MU * dt + dW2
        # conditional means of the iterated integrals given dW:
        # S_n dW1 + 0.5 dW1 dW2 + 0.5 mu dt dW1 = 0.5 (S_n + S_{n+1}) dW1
        U_new = U + S * dW1 + 0.5 * dW1 * dW2 + 0.5 * MU * dt * dW1
        if obs:
            X_prev = X
            X = np.stack([S_new, U_new], axis=1)
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt
        S, U = S_new, U_new

    X = np.stack([S, U], axis=1)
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
    r = solve_sde(num_paths=10400, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", r["empirical_mean"])
    print("Empirical variance:", r["empirical_variance"])
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25, 2))
    print("dW hook:", solve_sde(1000, 0.04, 1.0, dW=dWt)["dt"])
    print("obs hook:", solve_sde(1000, 0.04, 1.0,
          observables={"u2": lambda a: a[:, 1] ** 2})["path_integrals"]["u2"].shape)
