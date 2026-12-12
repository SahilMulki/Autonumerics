"""Scalar Milstein for the stochastic Verhulst (logistic) SDE.

    dX = (a X - b X^2) dt + sigma X dW,   X(0) = X_0

Update (X_n on the right-hand side throughout, one step per supplied increment):

    X_{n+1} = X_n + (a X_n - b X_n^2) h + sigma X_n d + 0.5 sigma^2 X_n (d^2 - h)
"""
import numpy as np

X_0 = 0.1
A = 2.0
B = 1.0
SIGMA = 1.5


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))  # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    X = np.full(num_paths, X_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        d = dW[:, n]
        # Euler-Maruyama part
        X = X_prev + (A * X_prev - B * X_prev**2) * dt + SIGMA * X_prev * d
        # Milstein correction: 0.5 g g' (dW^2 - dt), g = sigma X, g' = sigma, evaluated at X_n
        X = X + 0.5 * SIGMA**2 * X_prev * (d**2 - dt)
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
    res = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    X = res["terminal_paths"]
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"finite: {bool(np.all(np.isfinite(X)))}  min: {X.min():.3e}  "
          f"non-positive: {int(np.sum(X <= 0))}")

    # dW hook: supplied increments must be used exactly, Nt taken from the array
    Nt = 25
    dW = np.sqrt(1.0 / Nt) * np.random.default_rng(0).standard_normal((20000, Nt))
    r = solve_sde(20000, 0.04, 1.0, dW=dW)
    r2 = solve_sde(20000, 0.5, 1.0, seed=999, dW=dW)   # dt and seed must be ignored
    print("dW hook: dt =", r["dt"], " reproducible:",
          bool(np.array_equal(r["terminal_paths"], r2["terminal_paths"])),
          " mean =", round(r["empirical_mean"], 5))

    # observables hook
    ro = solve_sde(1000, 0.04, 1.0, observables={"x": lambda a: a})
    print("obs hook:", ro["path_integrals"]["x"].shape)
