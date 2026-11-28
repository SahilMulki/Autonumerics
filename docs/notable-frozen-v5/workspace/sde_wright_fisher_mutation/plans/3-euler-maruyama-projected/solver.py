import numpy as np

X_0, A, B, SIGMA = 0.05, 0.25, 0.25, 1.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Euler-Maruyama with per-step projection onto [0, 1]."""
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        num_paths, Nt = dW.shape[0], dW.shape[1]
        dt = T / Nt

    X = np.full(num_paths, X_0, dtype=float)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}

    for n in range(Nt):
        X_prev = X
        g = SIGMA * np.sqrt(np.maximum(X_prev * (1.0 - X_prev), 0.0))
        X = X_prev + (A * (1.0 - X_prev) - B * X_prev) * dt + g * dW[:, n]
        X = np.clip(X, 0.0, 1.0)  # projection: the scheme's boundary treatment
        for k, phi in (observables or {}).items():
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
