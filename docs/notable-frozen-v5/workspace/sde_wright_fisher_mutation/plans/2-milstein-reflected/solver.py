import numpy as np

X_0, A, B, SIGMA = 0.05, 0.25, 0.25, 1.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Milstein (bounded product form) with reflection into [0,1] at every step."""
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        num_paths, Nt = dW.shape[0], dW.shape[1]
        dt = T / Nt

    X = np.full(num_paths, X_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        dWn = dW[:, n]
        g = SIGMA * np.sqrt(np.maximum(X_prev * (1.0 - X_prev), 0.0))
        Xt = (X_prev + (A * (1.0 - X_prev) - B * X_prev) * dt + g * dWn
              + 0.25 * SIGMA**2 * (1.0 - 2.0 * X_prev) * (dWn**2 - dt))
        # reflection at each boundary (declared boundary treatment)
        Xt = np.where(Xt < 0.0, -Xt, Xt)
        Xt = np.where(Xt > 1.0, 2.0 - Xt, Xt)
        X = np.clip(Xt, 0.0, 1.0)  # only absorbs a double overshoot
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    r = solve_sde(num_paths=200000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {r['empirical_mean']:.6f}  (exact 0.227061)")
    print(f"Empirical variance: {r['empirical_variance']:.6f}  (exact 0.060993)")
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    print("obs hook:", solve_sde(1000, 0.04, 1.0,
                                 observables={"x": lambda a: a})["path_integrals"]["x"].shape)
