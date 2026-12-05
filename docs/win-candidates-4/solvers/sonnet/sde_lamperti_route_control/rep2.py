import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    s0 = 1.0
    gamma = 2.0
    c = 1.2

    rng = np.random.default_rng(seed)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Lamperti transform: Y = asinh(X / s0) / s0, giving additive unit noise:
    # dY = [ c/(s0*cosh(s0 Y)) - (gamma/s0... ) ] handled generally below.
    # With X = sinh(s0*Y)/s0 * s0 ... for s0 = 1:
    #   dY = [ c / cosh(Y) - (gamma + s0^2/2) * tanh(Y) ] dt + s0 dW
    # General s0: Y = asinh(X)/s0, X = sinh(s0*Y)
    #   dY = [ (c - gamma X - 0.5 s0^2 X) / (s0 sqrt(1+X^2)) ] dt + dW
    M = 10  # internal substeps for accuracy (outer step is still dt)
    h = dt / M
    sq = np.sqrt(h)

    y = np.zeros(num_paths, dtype=np.float64)  # X(0)=0 -> Y(0)=0
    k = gamma + 0.5 * s0 * s0

    for _ in range(Nt):
        for _ in range(M):
            x = np.sinh(s0 * y)
            cs = np.cosh(s0 * y)
            drift = (c - k * x) / (s0 * cs)
            y = y + drift * h + sq * rng.standard_normal(num_paths)

    x_T = np.sinh(s0 * y)

    return {
        "terminal_paths": x_T,
        "empirical_mean": float(np.mean(x_T)),
        "empirical_variance": float(np.var(x_T, ddof=1)),
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
