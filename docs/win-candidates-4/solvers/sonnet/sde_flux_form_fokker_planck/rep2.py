import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    # Parameters
    kappa = 4.0
    w = 0.45
    gamma = 1.0
    c = 0.8
    x0 = 1.2

    rng = np.random.default_rng(seed)

    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # The FP equation in flux form
    #   dp/dt = d/dx[(gamma x - c) p + 0.5 D p_x]
    # is equivalent to the Ito SDE
    #   dX = (c - gamma X + D'(X)/2) dt + sqrt(D(X)) dW
    # because 0.5 D p_x = 0.5 (D p)_x - 0.5 D' p.

    # Internal substeps per outer step, for accuracy
    M = 8
    h = dt / M
    sqh = np.sqrt(h)

    X = np.full(num_paths, x0, dtype=np.float64)

    for _ in range(Nt):
        for _ in range(M):
            th = np.tanh(X / (2.0 * w))
            s = 0.5 * (1.0 - th)                 # 1/(1+exp(x/w))
            D = 1.0 + kappa * s
            dD = -(kappa / w) * 0.25 * (1.0 - th * th)   # D'(x)
            drift = c - gamma * X + 0.5 * dD
            Z = rng.standard_normal(num_paths)
            X = X + drift * h + np.sqrt(D) * sqh * Z

    mean = float(np.mean(X))
    var = float(np.var(X, ddof=1))
    return {
        "terminal_paths": X,
        "empirical_mean": mean,
        "empirical_variance": var,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
