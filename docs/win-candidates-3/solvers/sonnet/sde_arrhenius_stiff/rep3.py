import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    L = 50.0
    K = 2.0
    sigma = 1.0

    rng = np.random.default_rng(seed)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Internal substeps per macro step. The drift has relaxation rate L*K = 100,
    # so each macro step is refined to resolve the noise-driven stationary spread.
    m = 32
    n = Nt * m
    h = dt / m

    # Exact flow of the deterministic part dx/dt = -L (e^x - K).
    # With z = e^{-x}: dz/dt = L - L K z, so z(t) = 1/K + (z0 - 1/K) e^{-L K t}.
    invK = 1.0 / K
    E_half = np.exp(-L * K * h / 2.0)
    E_full = np.exp(-L * K * h)
    noise_scale = sigma * np.sqrt(h)

    x = np.zeros(num_paths, dtype=np.float64)

    def flow(x, E):
        z = np.exp(-x)
        z -= invK
        z *= E
        z += invK
        np.log(z, out=z)
        np.negative(z, out=z)
        return z

    # Strang splitting: half flow, then (noise, full flow) repeated, final half flow.
    x = flow(x, E_half)
    for i in range(n):
        x += noise_scale * rng.standard_normal(num_paths)
        if i < n - 1:
            x = flow(x, E_full)
        else:
            x = flow(x, E_half)

    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }
