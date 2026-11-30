"""Three-allele Wright-Fisher diffusion with mutation.

Euler-Maruyama in the problem's own coordinates, with coefficient truncation
sqrt(max(x, 0)) and a symmetrised-Euler reflection x_k -> |x_k| after each step,
followed by renormalisation onto the simplex.

State carried internally: x = (x1, x2, x3), x3 = 1 - x1 - x2.
Noise: 3 independent channels, G_ik = sqrt(x_k) (delta_ik - x_i).
"""
import numpy as np

X_0 = 0.05
Y_0 = 0.15
THETA_VEC = np.array([0.5, 0.5, 0.5])
THETA = 1.5


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, 3))  # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    x = np.empty((num_paths, 3), dtype=float)
    x[:, 0] = X_0
    x[:, 1] = Y_0
    x[:, 2] = 1.0 - X_0 - Y_0

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    reflected_steps = 0       # (path, step) pairs where any component went negative
    for n in range(Nt):
        x_prev = x
        s = np.sqrt(np.maximum(x, 0.0))                              # coefficient truncation
        drift = 0.5 * (THETA_VEC - THETA * x)                        # sums to zero over k
        sdw = s * dW[:, n, :]
        noise = sdw - x * sdw.sum(axis=1, keepdims=True)             # G(x) dW, sums to zero
        x = x + drift * dt + noise
        reflected_steps += int(np.count_nonzero((x < 0.0).any(axis=1)))
        x = np.abs(x)                                                # symmetrised Euler reflection
        x = x / x.sum(axis=1, keepdims=True)                         # restore x1 + x2 + x3 = 1
        if obs:
            P_prev = x_prev[:, :2]
            P = x[:, :2]
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(P_prev) + phi(P)) * dt

    x1 = x[:, 0].copy()
    # roundoff guard: x1 + x2 <= 1 at ulp level
    x2 = np.minimum(x[:, 1], 1.0 - x1)
    X = np.column_stack([x1, x2])

    m1, m2 = x1.mean(), x2.mean()
    cov_terms = (x1 - m1) * (x2 - m2)
    cov = float(np.cov(x1, x2, ddof=1)[0, 1])
    cov_se = float(np.std(cov_terms, ddof=1) / np.sqrt(num_paths))

    out = {
        "terminal_paths": X,
        "empirical_mean": [float(v) for v in np.mean(X, axis=0)],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"allele_covariance": cov},
        "functional_se": {"allele_covariance": cov_se},
        "reflection_fraction": reflected_steps / float(num_paths * Nt),
        "roundoff_guard_fired": int(np.count_nonzero(x[:, 1] > 1.0 - x1)),
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    ref = {"mean": [0.19949614339004582, 0.2467327986641473],
           "var": [0.04920683840155012, 0.0632228803034971],
           "cov": -0.013431041141051772}
    for M in (200000, 50000):
        r = solve_sde(num_paths=M, dt=0.025, T=1.0, seed=42)
        mean, var = r["empirical_mean"], r["empirical_variance"]
        P = r["terminal_paths"]
        print(f"--- num_paths={M}, dt={r['dt']}, T={r['T']}")
        print(f"Empirical mean:     {mean}")
        print(f"Empirical variance: {var}")
        print("mean rel err:", [mean[i] / ref["mean"][i] - 1 for i in range(2)])
        print("var  rel err:", [var[i] / ref["var"][i] - 1 for i in range(2)])
        c = r["functionals"]["allele_covariance"]
        print(f"allele_covariance: {c:.6f} (se {r['functional_se']['allele_covariance']:.2e}), "
              f"rel err {c / ref['cov'] - 1:+.4f}")
        print(f"reflection fraction of steps: {r['reflection_fraction']:.4f}")
        print(f"roundoff guard fired: {r['roundoff_guard_fired']}")
        print("finite:", bool(np.all(np.isfinite(P))),
              "simplex:", bool(np.all((P[:, 0] >= 0) & (P[:, 1] >= 0) & (P[:, 0] + P[:, 1] <= 1))))
    # hooks
    Nt = 40
    dWt = np.sqrt(1.0 / Nt) * np.random.default_rng(0).standard_normal((1000, Nt, 3))
    print("dW hook dt:", solve_sde(1000, 0.025, 1.0, dW=dWt)["dt"])
    po = solve_sde(1000, 0.025, 1.0, observables={"x1sq": lambda a: a[:, 0] ** 2})["path_integrals"]["x1sq"]
    print("obs hook shape:", po.shape)
