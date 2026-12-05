import numpy as np


def _coeffs(x, kappa, w, gamma, c):
    # q = 1/(1+exp(x/w)) computed stably
    q = 0.5 * (1.0 - np.tanh(x / (2.0 * w)))
    D = 1.0 + kappa * q
    dD = -kappa * q * (1.0 - q) / w
    # Flux form -> Ito SDE: drift = c - gamma x + D'/2, diffusion sqrt(D)
    drift = c - gamma * x + 0.5 * dD
    sig = np.sqrt(D)
    return drift, sig


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    kappa, w, gamma, c = 4.0, 0.45, 1.0, 0.8
    x0 = 1.2
    rng = np.random.default_rng(seed)

    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Internal substepping for weak accuracy (sharp D' near x=0)
    M = 25
    h = dt / M
    sqh = np.sqrt(h)

    x = np.full(num_paths, x0, dtype=np.float64)
    for _ in range(Nt):
        for _ in range(M):
            drift, sig = _coeffs(x, kappa, w, gamma, c)
            dW = rng.standard_normal(num_paths) * sqh
            x = x + drift * h + sig * dW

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
