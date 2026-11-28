import numpy as np

X_0, N_POP, BETA, MU, GAMMA, SIGMA = 90.0, 100.0, 0.5, 20.0, 25.0, 0.03
A = BETA * N_POP - MU - GAMMA  # 5

LAST_EXIT_COUNT = 0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Strang split: exact logistic half-flow, Heun noise step in logit coordinate, exact half-flow."""
    global LAST_EXIT_COUNT
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    E = np.exp(-A * dt / 2.0)

    def half_flow(I):
        return A * I / (BETA * I + (A - BETA * I) * E)

    X = np.full(num_paths, X_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    exits = 0  # logit coordinate cannot leave (0, N); kept for the reporting contract
    sN = SIGMA * N_POP

    for n in range(Nt):
        X_prev = X
        w = dW[:, n]
        I = half_flow(X)
        Y = np.log(I / (N_POP - I))
        c0 = 0.5 * sN**2 * np.tanh(Y / 2.0)
        Y1 = Y + c0 * dt + sN * w
        Y = Y + 0.5 * (c0 + 0.5 * sN**2 * np.tanh(Y1 / 2.0)) * dt + sN * w
        Inew = N_POP / (1.0 + np.exp(-Y))
        X = half_flow(Inew)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    LAST_EXIT_COUNT = exits
    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "domain_exits": exits,
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    r = solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)
    print(f"Empirical mean:     {r['empirical_mean']:.6f}")
    print(f"Empirical variance: {r['empirical_variance']:.6f}")
    print(f"Domain exits (fallback used): {r['domain_exits']}")
    print(f"min/max: {r['terminal_paths'].min():.4g} {r['terminal_paths'].max():.4g}")
    dW = np.sqrt(0.5 / 50) * np.random.default_rng(0).standard_normal((1000, 50))
    print("dW hook dt:", solve_sde(1000, 0.02, 0.5, dW=dW)["dt"])
    print("obs hook:", solve_sde(1000, 0.02, 0.5,
          observables={"x": lambda a: a})["path_integrals"]["x"].shape)
