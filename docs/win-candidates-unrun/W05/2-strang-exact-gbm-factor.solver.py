import numpy as np

# dX = (a + mu X) dt + sigma X dW,  X(0) = X_0
A = 1.0
MU = 1.0
SIGMA = 1.2
X0 = 1.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Strang splitting of the additive drift a around the exact GBM flow.

    Per step (h = dt, d = dW[:, n]):
        P = exp((mu - sigma^2/2) h + sigma d)
        X <- P * (X + a h/2) + a h/2
    """
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))  # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    obs = observables or {}
    X = np.full(num_paths, X0, dtype=float)
    acc = {k: np.zeros(num_paths) for k in obs}

    drift_log = (MU - 0.5 * SIGMA ** 2) * dt
    half = 0.5 * A * dt

    for n in range(Nt):
        X_prev = X
        P = np.exp(drift_log + SIGMA * dW[:, n])      # exact GBM factor, consumes supplied increment
        X = P * (X_prev + half) + half                # Strang: half drift, GBM flow, half drift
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
    print(f"Empirical mean:     {res['empirical_mean']:.6f}   (exact 4.436564)")
    print(f"Empirical variance: {res['empirical_variance']:.6f}   (exact 40.623265; heavy-tailed)")
    print(f"min terminal: {res['terminal_paths'].min():.4g}, finite: {np.isfinite(res['terminal_paths']).all()}")

    Nt = 25
    dW = np.sqrt(1.0 / Nt) * np.random.default_rng(0).standard_normal((1000, Nt))
    print("dW hook: dt =", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    r = solve_sde(1000, 0.04, 1.0, observables={"x": lambda x: x})
    print("obs hook:", r["path_integrals"]["x"].shape)

    # quick pathwise check against a 16x-finer run on the same Brownian path
    M, Nf = 20000, 400
    dWf = np.sqrt(1.0 / Nf) * np.random.default_rng(1).standard_normal((M, Nf))
    ref = solve_sde(M, 1.0 / Nf, 1.0, dW=dWf)["terminal_paths"]
    for agg in (16, 8, 4):
        dWc = dWf.reshape(M, -1, agg).sum(axis=2)
        Xc = solve_sde(M, 1.0, 1.0, dW=dWc)["terminal_paths"]
        err = np.sqrt(np.mean((Xc - ref) ** 2)) / np.sqrt(np.mean(ref ** 2))
        print(f"Nt={Nf // agg:4d}  rel strong err vs Nt=400 ref: {err:.4%}")
