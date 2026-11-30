"""
Wright-Fisher diffusion with mutation, three alleles, simulated with a
moment-matched Dirichlet step (a weak-order-1 time-stepping scheme).

The scheme
----------
Over each step of length dt, starting from x = (x1, x2, x3) on the simplex:

    m_i  = theta_i/theta + (x_i - theta_i/theta) * exp(-theta*dt/2)   (conditional mean)
    x'   ~ Dirichlet(c * m),   with  c + 1 = 1/dt

The Dirichlet(c m) law has mean m and covariance m_i (delta_ij - m_j)/(c+1)
= a_ij(m) dt = a_ij(x) dt + O(dt^2). So each increment matches the drift and
the diffusion matrix a(x) to first order in dt, which makes this a weak
first-order discretisation of the SDE. Every state it produces lies in the
simplex, with no clipping or projection. The step is driven by three Gamma
variates per path per step and runs at the dt it is given.
"""
import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    th = np.array([0.5, 0.5, 0.5])
    theta = th.sum()
    pi = th / theta
    decay = np.exp(-theta * dt / 2.0)

    # Dirichlet concentration: covariance m(delta - m)/(c+1) = a(m) dt
    c = 1.0 / dt - 1.0
    if c <= 0:
        c = 1e-8  # degenerate large-dt guard

    x = np.empty((num_paths, 3))
    x[:, 0] = 0.05
    x[:, 1] = 0.15
    x[:, 2] = 1.0 - 0.05 - 0.15

    tiny = 1e-300
    for _ in range(Nt):
        m = pi[None, :] + (x - pi[None, :]) * decay
        alpha = np.maximum(c * m, tiny)
        g = rng.standard_gamma(alpha)
        s = g.sum(axis=1)
        bad = ~(s > 0)
        if np.any(bad):
            # all Gammas underflowed (essentially impossible); keep the mean
            g[bad] = m[bad]
            s[bad] = g[bad].sum(axis=1)
        x = g / s[:, None]

    term = np.ascontiguousarray(x[:, :2])
    term = np.clip(term, 0.0, 1.0)
    over = term.sum(axis=1) > 1.0
    if np.any(over):
        term[over] /= term[over].sum(axis=1, keepdims=True)

    mean = term.mean(axis=0)
    var = term.var(axis=0, ddof=1)
    cov = float(np.cov(term[:, 0], term[:, 1], ddof=1)[0, 1])

    return {
        "terminal_paths": term,
        "empirical_mean": [float(v) for v in mean],
        "empirical_variance": [float(v) for v in var],
        "functionals": {"allele_covariance": cov},
        "scheme": "moment-matched Dirichlet step (weak order 1), simplex-preserving",
    }


if __name__ == "__main__":
    r = solve_sde(200000, 0.025, 1, 42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
