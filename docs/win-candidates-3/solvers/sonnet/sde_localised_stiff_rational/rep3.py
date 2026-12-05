import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L = 10.0
    c = 5.0
    eps = 0.2
    sigma = 0.3

    rng = np.random.default_rng(seed)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Each macro step of size dt is subdivided; the local-linearisation
    # (Ozaki / exponential) update below is exact for linear drift, so the
    # sub-steps only have to resolve the nonlinearity of the drift.
    nsub = 10
    h = dt / nsub

    x = np.zeros(num_paths, dtype=np.float64)

    for _ in range(Nt):
        for _ in range(nsub):
            ax = np.abs(x)
            denom = eps + ax
            f = c - L * x / denom
            a = -L * eps / (denom * denom)  # f'(x), always negative
            ah = a * h
            mean_incr = f / a * np.expm1(ah)
            var_incr = sigma * sigma * np.expm1(2.0 * ah) / (2.0 * a)
            z = rng.standard_normal(num_paths)
            x = x + mean_incr + np.sqrt(var_incr) * z

    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(res["empirical_mean"], res["empirical_variance"])
