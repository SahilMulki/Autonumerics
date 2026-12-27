import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    mu = 0.03
    sigma = 0.20
    lam = 0.30
    K = 2.2

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    num_paths = int(num_paths)

    # Continuous part: exact log-GBM stepping (exact in distribution)
    logX = np.zeros(num_paths)
    sqdt = np.sqrt(dt)
    drift = (mu - 0.5 * sigma * sigma) * dt
    A = np.zeros(num_paths)
    for _ in range(Nt):
        dW = rng.standard_normal(num_paths) * sqdt
        logX += drift + sigma * dW
        # jumps in this step: Poisson count, sum of i.i.d. log-jumps
        n = rng.poisson(lam * dt, num_paths)
        tot = int(n.sum())
        if tot > 0:
            B = rng.beta(2.0, 5.0, tot)
            J = 0.15 + 0.65 * B
            idx = np.repeat(np.arange(num_paths), n)
            A += np.bincount(idx, weights=J, minlength=num_paths)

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
    r = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
