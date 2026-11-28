import numpy as np

S_0, U_0, MU = 1.0, 0.0, 1.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              dW_sub: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Two-noise Milstein for dS = mu dt + dW2, dU = S dW1.
    Channel 0 = W1 (drives U), channel 1 = W2 (drives S)."""
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        k = 64
        rng = np.random.default_rng(seed)
        dW_sub = np.sqrt(dt / k) * rng.standard_normal((num_paths, Nt, k, 2))
        dW = dW_sub.sum(axis=2)
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    X = np.empty((num_paths, 2))
    X[:, 0] = S_0
    X[:, 1] = U_0
    obs = observables or {}
    acc = {name: np.zeros(num_paths) for name in obs}

    for n in range(Nt):
        X_prev = X
        S, U = X_prev[:, 0], X_prev[:, 1]
        dW1, dW2 = dW[:, n, 0], dW[:, n, 1]
        if dW_sub is not None:
            sub = dW_sub[:, n]                      # (num_paths, k, 2)
            a = sub[:, :, 0]
            b = sub[:, :, 1]
            W2_left = np.cumsum(b, axis=1) - b      # exclusive (left-point)
            I21 = np.einsum("ij,ij->i", W2_left, a)
        else:
            I21 = 0.5 * dW1 * dW2
        X = np.empty((num_paths, 2))
        X[:, 0] = S + MU * dt + dW2
        # step-level conditional mean of mu*int (s-t_n) dW1 given dW1: 0.5*mu*dt*dW1
        X[:, 1] = U + S * dW1 + I21 + 0.5 * MU * dt * dW1
        for name, phi in obs.items():
            acc[name] += 0.5 * (phi(X_prev) + phi(X)) * dt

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
    r = solve_sde(num_paths=10400, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", r["empirical_mean"])
    print("Empirical variance:", r["empirical_variance"])
    print("exact: mean [2, 0], var [1, 2.8333]")
    rng = np.random.default_rng(0)
    dW = np.sqrt(0.04) * rng.standard_normal((1000, 25, 2))
    print("dW hook (no sub):", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    sub = np.sqrt(0.04 / 16) * rng.standard_normal((1000, 25, 16, 2))
    print("dW+sub hook:", solve_sde(1000, 0.04, 1.0, dW=sub.sum(axis=2), dW_sub=sub)["dt"])
    print("obs hook:", solve_sde(1000, 0.04, 1.0,
          observables={"u2": lambda x: x[:, 1] ** 2})["path_integrals"]["u2"].shape)
