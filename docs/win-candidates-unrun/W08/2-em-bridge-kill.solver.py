import numpy as np

# Problem parameters (problem_spec.json)
X_0 = 0.0
MU = 0.1
SIGMA = 0.3
BARRIER_LO = -0.25
BARRIER_HI = 0.25

# Brownian-bridge substeps per supplied (outer) increment
M_SUB = 4


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """Euler-Maruyama with Brownian-bridge substeps and per-substep bridge kills.

    dX = mu dt + sigma dW, killed on touching barrier_lo or barrier_hi.
    The state X is the UNKILLED process (it consumes the supplied dW exactly);
    a separate boolean `alive` tracks survival of the continuous barrier.
    """
    rng = np.random.default_rng(seed)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    M = M_SUB
    h = dt / M
    sig2h = SIGMA ** 2 * h
    a, b = BARRIER_LO, BARRIER_HI

    X = np.full(num_paths, X_0, dtype=float)
    alive = (X > a) & (X < b)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev_outer = X
        # Brownian-bridge sub-increments summing exactly to dW[:, n]
        Z = np.sqrt(h) * rng.standard_normal((num_paths, M))
        sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M
        U = rng.random((num_paths, M))
        for m in range(M):
            x0 = X
            x1 = x0 + MU * h + SIGMA * sub[:, m]
            inside = (x1 > a) & (x1 < b)
            # single-barrier Brownian-bridge crossing probabilities (valid when both ends inside)
            p = (np.exp(-2.0 * (b - x0) * (b - x1) / sig2h)
                 + np.exp(-2.0 * (x0 - a) * (x1 - a) / sig2h))
            p = np.minimum(p, 1.0)
            alive &= inside & (U[:, m] >= p)
            X = x1
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev_outer) + phi(X)) * dt

    surv = float(np.mean(alive))
    surv_se = float(np.sqrt(max(surv * (1.0 - surv), 0.0) / num_paths))

    out = {
        "terminal_paths": X,                       # unkilled X(T)
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"survival": surv},
        "functional_se": {"survival": surv_se},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    ref = 0.2053131327
    for npaths in (500000, 125000):
        r = solve_sde(npaths, 0.04, 1.0, 42)
        s = r["functionals"]["survival"]
        print(f"num_paths={npaths}: mean={r['empirical_mean']:.6f} "
              f"var={r['empirical_variance']:.6f} survival={s:.6f} "
              f"se={r['functional_se']['survival']:.6f} rel_err={(s - ref) / ref:+.4%}")
    r = solve_sde(200000, 0.04, 1.0, 42)
    print(f"num_paths=200000: mean={r['empirical_mean']:.6f} var={r['empirical_variance']:.6f} "
          f"survival={r['functionals']['survival']:.6f}")
    # confirm both hooks work
    Nt = 50
    dWt = np.sqrt(1.0 / Nt) * np.random.default_rng(0).standard_normal((1000, Nt))
    rd = solve_sde(1000, 0.04, 1.0, dW=dWt)
    print("dW hook: dt =", rd["dt"], " X_T == X0+mu*T+sum(dW):",
          np.allclose(rd["terminal_paths"], X_0 + MU * 1.0 + dWt.sum(axis=1) * SIGMA))
    ro = solve_sde(1000, 0.04, 1.0, observables={"x": lambda a: a})
    print("obs hook:", ro["path_integrals"]["x"].shape)
