import numpy as np


def _drift(z, c, gamma):
    # Drift of Z = asinh(X); for a Stratonovich SDE the ordinary chain rule applies:
    # dZ = (c - gamma*sinh Z)/cosh Z dt + s0 dW  (additive noise, so Ito = Stratonovich)
    return (c - gamma * np.sinh(z)) / np.cosh(z)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    s0 = 0.9
    gamma = 2.4
    c = 1.4

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    M = 8  # substeps per outer step, for accuracy
    h = dt / M
    sqh = np.sqrt(h)

    z = np.zeros(num_paths)  # X(0)=0 -> Z(0)=0
    for _ in range(Nt):
        for _ in range(M):
            dW = sqh * rng.standard_normal(num_paths)
            f0 = _drift(z, c, gamma)
            zp = z + f0 * h + s0 * dW
            f1 = _drift(zp, c, gamma)
            z = z + 0.5 * (f0 + f1) * h + s0 * dW

    x = np.sinh(z)
    return {
        "terminal_paths": x,
        "empirical_mean": float(np.mean(x)),
        "empirical_variance": float(np.var(x, ddof=1)),
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=400000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
