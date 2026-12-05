import numpy as np

L_PARAM = 10.0
C_PARAM = 5.0
EPS = 0.2
SIGMA = 0.3


def _drift(x):
    return C_PARAM - L_PARAM * x / (EPS + np.abs(x))


def _drift_prime(x):
    d = EPS + np.abs(x)
    return -L_PARAM * EPS / (d * d)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    sqdt = np.sqrt(dt)
    half = 0.5 * dt
    bound = half * (L_PARAM + C_PARAM) + 1e-12

    x = np.zeros(num_paths, dtype=np.float64)

    for _ in range(Nt):
        z = rng.standard_normal(num_paths)
        # explicit half of the trapezoid rule plus the noise increment
        r = x + half * _drift(x) + SIGMA * sqdt * z
        # solve y - half*f(y) = r  (monotone in y, unique root, Newton)
        y = r.copy()
        lo = r - bound
        hi = r + bound
        for _it in range(15):
            h = y - half * _drift(y) - r
            hp = 1.0 - half * _drift_prime(y)
            step = h / hp
            y_new = np.clip(y - step, lo, hi)
            delta = np.max(np.abs(y_new - y))
            y = y_new
            if delta < 1e-14:
                break
        x = y

    mean = float(np.mean(x))
    var = float(np.var(x, ddof=1)) if num_paths > 1 else 0.0
    return {
        "terminal_paths": x,
        "empirical_mean": mean,
        "empirical_variance": var,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
