import numpy as np

# Stochastic Gompertz:  dX = X (a - b ln X) dt + sigma X dW,  X(0) = X_0.
# Lamperti/log transform Y = ln X:  dY = (a - sigma^2/2 - b Y) dt + sigma dW  (OU, additive noise).
X_0 = 0.5
A = 1.0
B = 50.0
SIGMA = 1.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    theta = (A - 0.5 * SIGMA ** 2) / B
    E = np.exp(-B * dt)
    c = -np.expm1(-B * dt) / (B * dt)          # (1 - e^{-b dt}) / (b dt), conditional-expectation weight

    Y = np.full(num_paths, np.log(X_0), dtype=float)
    X = np.exp(Y)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        Y = theta + (Y - theta) * E + SIGMA * c * dW[:, n]
        X = np.exp(Y)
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
    res = solve_sde(num_paths=50000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    dt0 = 0.04
    dW = np.sqrt(dt0) * np.random.default_rng(0).standard_normal((20000, 25))
    r2 = solve_sde(20000, dt0, 1.0, dW=dW)
    print("dW hook: dt =", r2["dt"], "mean =", r2["empirical_mean"], "var =", r2["empirical_variance"])
    r3 = solve_sde(1000, dt0, 1.0, observables={"x": lambda a: a})
    print("obs hook:", r3["path_integrals"]["x"].shape)
