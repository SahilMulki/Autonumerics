"""Underdamped Langevin dynamics in a harmonic well.

Scheme (declared): a symmetric Strang splitting  O(h/2) . H(h) . O(h/2)  per step.
  * O = the Ornstein-Uhlenbeck part of the momentum, dp = -gamma p dt + sqrt(2 gamma/beta) dW.
    Each half step applies it exactly:
    p <- c p + sqrt((1 - c^2)/beta) xi, with c = exp(-gamma h/2) and xi ~ N(0, 1).
  * H = the Hamiltonian flow  dq = p dt, dp = -omega^2 q dt.
    It is advanced by a 4th-order Yoshida composition of velocity-Verlet (BAB) substeps.
    This cuts the Verlet phase error, which matters at omega*h = 0.29.
The state is advanced step by step at the given dt. The terminal law is not sampled directly.
"""
import numpy as np


def _verlet(q, p, h, w2):
    p = p - 0.5 * h * w2 * q
    q = q + h * p
    p = p - 0.5 * h * w2 * q
    return q, p


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    omega = 7.25
    gamma = 1.0
    beta = 1.0
    w2 = omega * omega

    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    # Yoshida 4th-order coefficients
    cbrt2 = 2.0 ** (1.0 / 3.0)
    y1 = 1.0 / (2.0 - cbrt2)
    y0 = -cbrt2 / (2.0 - cbrt2)
    subs = (y1 * dt, y0 * dt, y1 * dt)

    c = np.exp(-gamma * dt / 2.0)
    s = np.sqrt((1.0 - c * c) / beta)

    q = np.full(num_paths, 1.0)
    p = np.zeros(num_paths)

    for _ in range(Nt):
        xi = rng.standard_normal((2, num_paths))
        p = c * p + s * xi[0]
        for h in subs:
            q, p = _verlet(q, p, h, w2)
        p = c * p + s * xi[1]

    X = np.column_stack([q, p])
    mean = X.mean(axis=0)
    var = X.var(axis=0, ddof=1)
    return {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in mean],
        "empirical_variance": [float(v) for v in var],
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
