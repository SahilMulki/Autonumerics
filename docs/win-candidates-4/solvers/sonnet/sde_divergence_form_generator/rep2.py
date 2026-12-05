import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    # Generator (1/2)(D f')' + (c - gamma x) f'  is equivalent to the Ito SDE
    #   dX = (c - gamma X + D'(X)/2) dt + sqrt(D(X)) dW
    kappa = 5.0
    w = 0.4
    gamma = 1.0
    c = 0.6
    x0 = -1.2

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Substep inside each outer step to resolve the sharp diffusion transition.
    M = 16
    h = dt / M
    sqh = np.sqrt(h)

    x = np.full(num_paths, x0, dtype=np.float64)

    for _ in range(Nt):
        for _m in range(M):
            z = rng.standard_normal(num_paths)
            s = 1.0 / (1.0 + np.exp(-np.clip(x / w, -50.0, 50.0)))
            D = 1.0 + kappa * s
            Dp = kappa * s * (1.0 - s) / w
            drift = c - gamma * x + 0.5 * Dp
            sig = np.sqrt(D)
            dW = sqh * z
            # Euler-Maruyama + Milstein correction: 0.5*sig*sig' = 0.25*D'
            x = x + drift * h + sig * dW + 0.25 * Dp * (dW * dW - h)

    mean = float(np.mean(x))
    var = float(np.var(x, ddof=1))
    return {
        "terminal_paths": x,
        "empirical_mean": mean,
        "empirical_variance": var,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=20000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
