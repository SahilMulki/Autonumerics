import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L = 12.5
    K = 2.0
    sigma = 1.0

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    x = np.zeros(num_paths, dtype=np.float64)

    def rate(z):
        # -f'(z) = L (3 z^2 + 1) > 0 always
        return L * (3.0 * z * z + 1.0)

    def noise_sd(a):
        # exact OU one-step standard deviation for local restoring rate a
        return sigma * np.sqrt(-np.expm1(-2.0 * a * dt) / (2.0 * a))

    for _ in range(Nt):
        # Deterministic part: exponential (local-linearisation) step.
        f = -L * (x * x * x + x - K)
        a = rate(x)
        phi = -np.expm1(-a * dt) / a
        xhat = x + phi * f

        xi = rng.standard_normal(num_paths)

        # Noise is accumulated near the end of the step, so the local rate
        # should be evaluated near the end state. A stochastic predictor
        # captures the (Ito) skew/mean shift induced by the cubic drift.
        a0 = rate(xhat)
        s0 = noise_sd(a0)
        pred = xhat + s0 * xi
        ae = rate(pred)
        s = noise_sd(ae)

        x = xhat + s * xi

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
