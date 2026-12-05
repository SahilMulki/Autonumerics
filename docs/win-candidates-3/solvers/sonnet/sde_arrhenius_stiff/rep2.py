import numpy as np

L = 50.0
K = 2.0
SIGMA = 1.0
X0 = 0.0


def _flow(x, h):
    """Exact flow of the deterministic ODE dX/dt = -L (exp(X) - K) over time h.

    With u = exp(X): du/dt = L*K*u - L*u^2 (logistic), so
        u(h) = K / (1 + (K/u0 - 1) * exp(-L*K*h)).
    """
    E = np.exp(-L * K * h)
    u = np.exp(x)
    return np.log(K / (1.0 + (K / u - 1.0) * E))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Each outer step of size dt is refined internally into M Strang-splitting
    # substeps: exact drift flow (half step), additive noise, exact drift flow.
    M = 25
    h = dt / M
    sq = SIGMA * np.sqrt(h)

    x = np.full(num_paths, X0, dtype=np.float64)

    total = Nt * M
    x = _flow(x, 0.5 * h)
    for k in range(total):
        x += sq * rng.standard_normal(num_paths)
        if k < total - 1:
            x = _flow(x, h)
        else:
            x = _flow(x, 0.5 * h)

    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
