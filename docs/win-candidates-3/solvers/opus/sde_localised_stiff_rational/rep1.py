import numpy as np

L = 10.0
C = 5.0
EPS = 0.2
SIGMA = 0.3


def _drift(x):
    return C - L * x / (EPS + np.abs(x))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # The drift's stiffness near equilibrium is |f'| ~ L*eps/(eps+x*)^2 = 12.5,
    # so a single Euler step of 0.04 biases the variance by ~30%.
    # Each outer step dt is split into substeps, and each substep uses
    # stochastic Heun (weak order 2 for additive noise).
    M = 25
    h = dt / M
    sqh = np.sqrt(h)

    x = np.zeros(num_paths, dtype=np.float64)
    for _ in range(Nt):
        for _ in range(M):
            dW = rng.standard_normal(num_paths) * sqh
            f0 = _drift(x)
            noise = SIGMA * dW
            xp = x + f0 * h + noise
            x = x + 0.5 * (f0 + _drift(xp)) * h + noise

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
