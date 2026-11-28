import numpy as np

A, SIGMA, X0, Y0 = 1.0, 1.0, 1.0, 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Stratonovich midpoint (Cayley) rotation scheme for the Kubo oscillator."""
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    X = np.empty((num_paths, 2))
    X[:, 0] = X0
    X[:, 1] = Y0
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        x1, x2 = X_prev[:, 0], X_prev[:, 1]
        # Stratonovich midpoint (Cayley) rotation: the drift and noise rotate the state
        # through the angle h = a*dt + sigma*dW; (I - hJ/2)^-1 (I + hJ/2) in closed form.
        h = A * dt + SIGMA * dW[:, n]
        q = 0.25 * h * h
        den = 1.0 + q
        c = (1.0 - q) / den
        s_ = h / den
        Xn = np.empty_like(X_prev)
        Xn[:, 0] = c * x1 - s_ * x2
        Xn[:, 1] = s_ * x1 + c * x2
        X = Xn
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
    r = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print("Empirical mean:    ", r["empirical_mean"])
    print("Empirical variance:", r["empirical_variance"])
    print("E|X_T|^2:", float(np.mean(np.sum(r["terminal_paths"] ** 2, axis=1))))
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook dt:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    print("obs hook:", solve_sde(1000, 0.04, 1.0,
          observables={"x": lambda a: a[:, 0]})["path_integrals"]["x"].shape)
