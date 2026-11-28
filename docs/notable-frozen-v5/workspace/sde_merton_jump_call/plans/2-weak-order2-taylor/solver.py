import numpy as np

X_0 = 100.0
R = 0.05
SIGMA = 0.15
LAM = 0.1
M_J = -0.90
DELTA = 0.45
K_STRIKE = 100.0
KAPPA = float(np.exp(M_J + DELTA**2 / 2) - 1.0)
MU_C = R - LAM * KAPPA


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    rng_w, rng_j = rng.spawn(2)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng_w.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    # Jumps drawn independently of dt: identical jump path at every CRN level.
    Njump = rng_j.poisson(LAM * T, num_paths)
    tot = int(Njump.sum())
    times = rng_j.uniform(0.0, T, tot)
    Z = rng_j.normal(M_J, DELTA, tot)
    pid = np.repeat(np.arange(num_paths), Njump)
    step = np.minimum((times / dt).astype(np.int64), Nt - 1)
    order = np.argsort(step, kind="stable")
    pid, step, Y = pid[order], step[order], np.exp(Z[order])
    bounds = np.searchsorted(step, np.arange(Nt + 1))

    X = np.full(num_paths, X_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    s2 = SIGMA**2
    for n in range(Nt):
        X_prev = X
        w = dW[:, n]
        A = (1.0 + MU_C * dt + SIGMA * w + 0.5 * s2 * (w * w - dt)
             + MU_C * SIGMA * w * dt + 0.5 * MU_C**2 * dt**2)
        X = X_prev * A
        lo, hi = bounds[n], bounds[n + 1]
        if hi > lo:
            np.multiply.at(X, pid[lo:hi], Y[lo:hi])
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    payoff = np.exp(-R * T) * np.maximum(X - K_STRIKE, 0.0)
    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"call_price": float(np.mean(payoff))},
        "functional_se": {"call_price": float(np.std(payoff, ddof=1) / np.sqrt(num_paths))},
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    for M in (400000, 100000):
        r = solve_sde(M, 0.01, 0.25, seed=42)
        print(f"M={M} mean={r['empirical_mean']:.6f} var={r['empirical_variance']:.6f} "
              f"call={r['functionals']['call_price']:.6f} se={r['functional_se']['call_price']:.6f}")
    print("exact mean 101.257845 var 147.946718 call 4.391246")
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook:", solve_sde(1000, 0.01, 0.25, dW=dW)["dt"])
    print("obs hook:", solve_sde(1000, 0.01, 0.25,
                                 observables={"x": lambda a: a})["path_integrals"]["x"].shape)
