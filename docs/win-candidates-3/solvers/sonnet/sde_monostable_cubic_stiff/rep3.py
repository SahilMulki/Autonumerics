import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L = 12.5
    K = 2.0
    sigma = 1.0

    rng = np.random.default_rng(seed)

    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Each outer step of size dt is advanced with SUB local-linearisation
    # (Ozaki) substeps. The scheme is exact for the linearised dynamics, so it
    # stays stable for any step. The substeps keep the weak error of the
    # variance well below the 3% tolerance.
    SUB = 20
    h = dt / SUB

    x = np.zeros(num_paths, dtype=np.float64)
    s2 = sigma * sigma

    for _ in range(Nt):
        for _ in range(SUB):
            x2 = x * x
            f = -L * (x2 * x + x - K)
            a = -L * (3.0 * x2 + 1.0)  # f'(x) <= -L < 0
            em1 = np.expm1(a * h)
            e2m1 = np.expm1(2.0 * a * h)
            mean = x + f * em1 / a
            std = np.sqrt(s2 * e2m1 / (2.0 * a))
            x = mean + std * rng.standard_normal(num_paths)

    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    res = solve_sde(num_paths=20000, dt=0.04, T=1, seed=42)
    print(res["empirical_mean"], res["empirical_variance"])
