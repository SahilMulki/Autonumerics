import numpy as np

# Stochastic Verhulst: dX = (a X - b X^2) dt + sigma X dW,  X(0) = X_0
X_0, A, B, SIGMA = 0.1, 2.0, 1.0, 1.5
K_NODES = 8  # Gauss-Legendre nodes per graded step for the bridge-mean quadrature


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Pathwise-representation scheme.

    X_t = X_0 Y_t / (1 + b X_0 int_0^t Y_s ds),  Y_t = exp((a - sigma^2/2) t + sigma W_t).
    Y is exact at every grid point from the supplied increments; the step integral
    of Y is the Brownian-bridge conditional mean (deterministic quadrature, no fresh
    randomness).
    """
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
    num_paths = dW.shape[0]
    h = dt
    mu = A - 0.5 * SIGMA ** 2

    # Gauss-Legendre nodes/weights mapped to [0, h]
    xg, wg = np.polynomial.legendre.leggauss(K_NODES)
    u = 0.5 * h * (xg + 1.0)
    w = 0.5 * h * wg
    # E[Y_{t+u}/Y_t | d] = exp(c0_k + c1_k * d)
    c0 = mu * u + 0.5 * SIGMA ** 2 * u * (h - u) / h
    c1 = SIGMA * u / h
    wexp0 = w * np.exp(c0)  # (K,)

    Y = np.ones(num_paths)
    S = np.zeros(num_paths)
    X = np.full(num_paths, X_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        d = dW[:, n]
        # integral of the bridge conditional mean of Y over the step
        I = Y * (np.exp(np.outer(d, c1)) @ wexp0)
        S = S + I
        Y = Y * np.exp(mu * h + SIGMA * d)
        X = X_0 * Y / (1.0 + B * X_0 * S)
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
    res = solve_sde(num_paths=20000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"min terminal: {res['terminal_paths'].min():.3e}, finite: "
          f"{bool(np.all(np.isfinite(res['terminal_paths'])))}")
    res = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print(f"[100000 paths] mean {res['empirical_mean']:.6f}  var {res['empirical_variance']:.6f}")
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook:", solve_sde(1000, 0.04, 1.0, dW=dWt)["dt"])
    print("obs hook:", solve_sde(1000, 0.04, 1.0,
                                 observables={"x": lambda a: a})["path_integrals"]["x"].shape)
    # self-check against a 400x finer path on the same Brownian motion
    f = 16
    dWf = np.sqrt(0.04 / f) * np.random.default_rng(1).standard_normal((20000, 25 * f))
    dWc = dWf.reshape(20000, 25, f).sum(axis=2)
    xc = solve_sde(20000, 0.04, 1.0, dW=dWc)["terminal_paths"]
    xf = solve_sde(20000, 0.04 / f, 1.0, dW=dWf)["terminal_paths"]
    print("strong rel err vs 16x finer:",
          float(np.sqrt(np.mean((xc - xf) ** 2)) / np.sqrt(np.mean(xf ** 2))))
