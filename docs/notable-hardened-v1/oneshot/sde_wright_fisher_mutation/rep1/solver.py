"""
Wright-Fisher diffusion with mutation, three alleles, simulated on the simplex.

Scheme: a drift-implicit Euler-Maruyama step on the full 3-component state
(x1, x2, x3), with a projection back onto the simplex after every step.

Noise factorisation: a(x) = sum over pairs k<l of x_k x_l (e_k - e_l)(e_k - e_l)^T.
On the diagonal this gives x_i * sum_{l!=i} x_l = x_i(1 - x_i), and off the
diagonal it gives -x_i x_j, which is the required matrix. So each pair (k, l) has
its own Brownian channel W_kl, which moves sqrt(x_k x_l) dW_kl of frequency from
allele l to allele k. Three channels in total. The noise increments sum to zero,
so x1 + x2 + x3 = 1 is kept exactly.

Drift: x_i <- (x_i + theta_i/2 dt + noise_i) / (1 + theta/2 dt), which also keeps
the sum equal to 1 because sum_i theta_i = theta.

Boundary: square roots use max(x, 0). After each step, negative components are
clipped to 0 and the state is renormalised to sum to 1, so every state stays in
the simplex.
"""
import numpy as np


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    th = np.array([0.5, 0.5, 0.5])
    theta = th.sum()

    x = np.empty((num_paths, 3))
    x[:, 0] = 0.05
    x[:, 1] = 0.15
    x[:, 2] = 1.0 - 0.05 - 0.15

    sdt = np.sqrt(dt)
    denom = 1.0 + 0.5 * theta * dt
    drift_add = 0.5 * th * dt

    for _ in range(Nt):
        xp = np.maximum(x, 0.0)
        Z = rng.standard_normal((num_paths, 3)) * sdt
        g12 = np.sqrt(xp[:, 0] * xp[:, 1]) * Z[:, 0]
        g13 = np.sqrt(xp[:, 0] * xp[:, 2]) * Z[:, 1]
        g23 = np.sqrt(xp[:, 1] * xp[:, 2]) * Z[:, 2]
        noise = np.empty_like(x)
        noise[:, 0] = g12 + g13
        noise[:, 1] = -g12 + g23
        noise[:, 2] = -g13 - g23

        x = (x + drift_add + noise) / denom

        # projection onto simplex
        np.maximum(x, 0.0, out=x)
        s = x.sum(axis=1, keepdims=True)
        x /= s

    X = np.ascontiguousarray(x[:, :2])
    # guard against floating-point roundoff
    X = np.clip(X, 0.0, 1.0)
    tot = X.sum(axis=1)
    over = tot > 1.0
    if np.any(over):
        X[over] /= tot[over][:, None]

    mean = X.mean(axis=0)
    var = X.var(axis=0, ddof=1)
    cov = np.cov(X[:, 0], X[:, 1], ddof=1)[0, 1]

    return {
        "terminal_paths": X,
        "empirical_mean": [float(mean[0]), float(mean[1])],
        "empirical_variance": [float(var[0]), float(var[1])],
        "functionals": {"allele_covariance": float(cov)},
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=200000, dt=0.025, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"])
