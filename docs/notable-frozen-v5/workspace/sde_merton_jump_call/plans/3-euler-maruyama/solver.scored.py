import numpy as np

# Merton jump diffusion parameters (problem_spec.json)
X_0 = 100.0
R = 0.05
SIGMA = 0.15
LAM = 0.1
M_J = -0.90
DELTA = 0.45
K = 100.0
KAPPA = float(np.exp(M_J + DELTA ** 2 / 2) - 1.0)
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
        dW = np.asarray(dW, dtype=float)
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    # Jumps: independent of dt, from the separate jump stream.
    N = rng_j.poisson(LAM * T, num_paths)
    tot = int(N.sum())
    times = rng_j.uniform(0.0, T, tot)
    Z = rng_j.normal(M_J, DELTA, tot)
    pid = np.repeat(np.arange(num_paths), N)
    kstep = np.minimum((times / dt).astype(int), Nt - 1)
    order = np.argsort(kstep, kind="stable")
    kstep, pid, Y = kstep[order], pid[order], np.exp(Z[order])
    bounds = np.searchsorted(kstep, np.arange(Nt + 1))

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    X = np.full(num_paths, X_0, dtype=float)

    for n in range(Nt):
        X_prev = X
        X = X_prev * (1.0 + MU_C * dt + SIGMA * dW[:, n])     # EM, diffusion part
        lo, hi = bounds[n], bounds[n + 1]
        if hi > lo:
            np.multiply.at(X, pid[lo:hi], Y[lo:hi])           # jumps at end of step
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    n_neg = int(np.sum(X <= 0))
    if n_neg:
        print(f"WARNING: {n_neg} non-positive terminal states")

    payoff = np.exp(-R * T) * np.maximum(X - K, 0.0)
    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
        "functionals": {"call_price": float(np.mean(payoff))},
        "functional_se": {"call_price": float(np.std(payoff, ddof=1) / np.sqrt(num_paths))},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    for M in (400000, 100000):
        res = solve_sde(num_paths=M, dt=0.01, T=0.25, seed=42)
        print(f"M={M}: mean={res['empirical_mean']:.6f} var={res['empirical_variance']:.6f} "
              f"call={res['functionals']['call_price']:.6f} +- {res['functional_se']['call_price']:.6f} "
              f"min X={res['terminal_paths'].min():.4f}")
    print("exact: mean=101.257845 var=147.946718 call(ref)=4.391246")
    dWt = np.sqrt(0.25 / 50) * np.random.default_rng(0).standard_normal((1000, 50))
    print("dW hook dt:", solve_sde(1000, 0.01, 0.25, dW=dWt)["dt"])
    print("obs hook:", solve_sde(1000, 0.01, 0.25,
                                 observables={"x": lambda a: a})["path_integrals"]["x"].shape)
