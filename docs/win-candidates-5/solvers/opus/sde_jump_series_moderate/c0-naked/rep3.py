import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu = 0.03
    sigma = 0.20
    lam = 0.30
    K = 2.2

    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    sqdt = np.sqrt(dt)

    # Continuous part: exact GBM log-increments per step.
    logX = np.zeros(num_paths)
    njumps = np.zeros(num_paths, dtype=np.int64)
    drift = (mu - 0.5 * sigma * sigma) * dt
    for _ in range(Nt):
        dW = rng.standard_normal(num_paths) * sqdt
        logX += drift + sigma * dW
        njumps += rng.poisson(lam * dt, size=num_paths)

    # Jump sizes: J = 0.15 + 0.65 * Beta(2,5); accumulate log-jumps per path.
    total = int(njumps.sum())
    A = np.zeros(num_paths)
    if total > 0:
        J = 0.15 + 0.65 * rng.beta(2.0, 5.0, size=total)
        idx = np.repeat(np.arange(num_paths), njumps)
        A = np.bincount(idx, weights=J, minlength=num_paths).astype(float)

    X = np.exp(logX + A)

    paths = np.column_stack([X, A])
    mean = paths.mean(axis=0)
    var = paths.var(axis=0, ddof=1)
    hinge = float(np.mean(np.maximum(X - K, 0.0)))

    return {
        "terminal_paths": paths,
        "empirical_mean": [float(m) for m in mean],
        "empirical_variance": [float(v) for v in var],
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    r = solve_sde(400000, 0.04, 1, 42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
