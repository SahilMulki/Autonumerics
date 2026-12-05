import numpy as np

L = 10.0
C = 5.0
EPS = 0.2
SIGMA = 0.3


def _f(x):
    return C - L * x / (EPS + np.abs(x))


def _lam(x):
    # lambda = -f'(x) = L*eps/(eps+|x|)^2 > 0 everywhere
    return L * EPS / (EPS + np.abs(x)) ** 2


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    h = T / Nt

    x = np.zeros(num_paths, dtype=np.float64)

    for _ in range(Nt):
        # Stage 1: deterministic exponential half-step to a midpoint linearisation state
        f0 = _f(x)
        l0 = np.maximum(_lam(x), 1e-12)
        phi_half = -np.expm1(-l0 * 0.5 * h) / l0
        xm = x + f0 * phi_half

        # Stage 2: exact solution of the SDE linearised about xm:
        #   dX = [f(xm) - lam(xm) (X - xm)] dt + sigma dW
        fm = _f(xm)
        lm = np.maximum(_lam(xm), 1e-12)
        decay = np.exp(-lm * h)
        om = -np.expm1(-lm * h)  # 1 - exp(-lm h)
        std = SIGMA * np.sqrt(-np.expm1(-2.0 * lm * h) / (2.0 * lm))

        z = rng.standard_normal(num_paths)
        x = xm + (x - xm) * decay + fm * om / lm + std * z

    mean = float(np.mean(x))
    var = float(np.var(x, ddof=1))
    return {
        "terminal_paths": x,
        "empirical_mean": mean,
        "empirical_variance": var,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
