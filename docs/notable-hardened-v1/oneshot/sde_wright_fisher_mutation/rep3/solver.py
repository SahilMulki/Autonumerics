"""Solver for the three-allele Wright-Fisher diffusion with mutation
(theta_1 = theta_2 = theta_3 = 1/2).

Scheme: projected Euler-Maruyama on the unit sphere, in the square-root
coordinates y_i = sqrt(x_i).

With x_i = y_i^2 and sigma = diag(y) (I - y y^T), we get sigma sigma^T = diag(x) - x x^T.
That is the full 3x3 Wright-Fisher diffusion matrix. Its restriction to
(x1, x2) is the a_ij given in the problem. Ito's formula gives

    dy_i = dx_i / (2 y_i) - a_ii / (8 y_i^3) dt.

When theta_i = 1/2, the singular 1/y_i terms cancel. What is left is

    dy = -(1/4) y dt + (1/2) (I - y y^T) dW,     |y| = 1,

which is Brownian motion on S^2 (time-scaled) and has no boundary at all.

Each step at the given dt is a tangential Gaussian increment followed by
renormalisation to the sphere: y <- (y + 0.5 P dW) / |y + 0.5 P dW|. The
renormalisation produces the Ito drift -(1/4) y dt to leading order, so the
scheme has weak order 1. The frequencies x_i = y_i^2 are non-negative and sum
to 1 by construction, so the scheme never leaves the simplex.
"""

import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt
    sqdt = np.sqrt(dt)

    x0 = np.array([0.05, 0.15, 0.80])
    y = np.tile(np.sqrt(x0), (num_paths, 1))

    for _ in range(Nt):
        dW = rng.standard_normal((num_paths, 3)) * sqdt
        # tangential projection: P dW = dW - y (y . dW)
        proj = np.sum(y * dW, axis=1, keepdims=True)
        v = 0.5 * (dW - y * proj)
        y = y + v
        nrm = np.sqrt(np.sum(y * y, axis=1, keepdims=True))
        y = y / nrm

    x = y * y
    x1 = x[:, 0]
    x2 = x[:, 1]
    # guard against floating round-off
    x1 = np.clip(x1, 0.0, 1.0)
    x2 = np.clip(x2, 0.0, 1.0)
    s = x1 + x2
    over = s > 1.0
    if np.any(over):
        x1[over] = x1[over] / s[over]
        x2[over] = x2[over] / s[over]

    terminal = np.column_stack([x1, x2])
    mean = terminal.mean(axis=0)
    var = terminal.var(axis=0, ddof=1)
    cov = float(np.cov(x1, x2, ddof=1)[0, 1])

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(m) for m in mean],
        "empirical_variance": [float(v) for v in var],
        "functionals": {"allele_covariance": cov},
        "scheme": "projected Euler-Maruyama for sqrt-frequency spherical Brownian motion",
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=200000, dt=0.025, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
