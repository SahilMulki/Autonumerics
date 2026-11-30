"""Projected Euler-Maruyama on the unit sphere for the 3-allele Wright-Fisher system.

With theta_1 = theta_2 = theta_3 = 1/2 the substitution y_k = sqrt(x_k) turns the
system into Brownian motion on the unit sphere |y| = 1:

    dy = -(1/4) y dt + (1/2) (I - y y^T) dW,     x_k = y_k^2.

Ito check: with x_i = y_i^2 the drift is
    2 y_i (-y_i/4) + (1/4) sum_k (delta_ik - y_i y_k)^2 = -x_i/2 + (1 - x_i)/4
                                                         = (theta_i - theta x_i)/2,
and the diffusion row is y_i dW_i - x_i (y . dW), with covariance
delta_ij x_i - x_i x_j = a_ij.

Each step: Euler-Maruyama in y with the projected increment P(y) dW and the Ito
drift -(1/4) y dt, then retraction onto |y| = 1 by normalisation. The state is
returned as x = y^2, which lies in the closed simplex with no clipping.
"""
import numpy as np

X0 = 0.05
Y0 = 0.15


def _to_x(y):
    """Map unit y (M, 3) to the (M, 2) x-state (x1, x2)."""
    return y[:, :2] ** 2


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    rng = None
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
    else:
        Nt = dW.shape[1]
        dt = T / Nt
    sdt = np.sqrt(dt)

    y = np.empty((num_paths, 3))
    y[:, 0] = np.sqrt(X0)
    y[:, 1] = np.sqrt(Y0)
    y[:, 2] = np.sqrt(1.0 - X0 - Y0)

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    x = _to_x(y) if obs else None
    drift = 1.0 - dt / 4.0

    for n in range(Nt):
        if dW is not None:
            dw = dW[:, n, :]
        else:
            dw = sdt * rng.standard_normal((num_paths, 3))
        yw = np.sum(y * dw, axis=1, keepdims=True)
        ytil = drift * y + 0.5 * (dw - yw * y)       # EM step with projected increment
        y = ytil / np.linalg.norm(ytil, axis=1, keepdims=True)   # retraction onto sphere
        if obs:
            x_prev = x
            x = _to_x(y)
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(x_prev) + phi(x)) * dt

    X = _to_x(y)
    # Floating-point roundoff guard on x1 + x2 <= 1 (analytically 1 - y3^2 <= 1).
    s = X[:, 0] + X[:, 1]
    bad = s > 1.0
    n_guard = int(bad.sum())
    if n_guard:
        X[bad] = X[bad] / s[bad][:, None]

    x1, x2 = X[:, 0], X[:, 1]
    z = (x1 - x1.mean()) * (x2 - x2.mean())
    cov = float(np.cov(x1, x2, ddof=1)[0, 1])
    out = {
        "terminal_paths": X,
        "empirical_mean": [float(x1.mean()), float(x2.mean())],
        "empirical_variance": [float(np.var(x1, ddof=1)), float(np.var(x2, ddof=1))],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"allele_covariance": cov},
        "functional_se": {"allele_covariance":
                          float(np.std(z, ddof=1) / np.sqrt(num_paths))},
        "simplex_guard_rows": n_guard,
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    ref = dict(m=(0.199496143390046, 0.246732798664147),
               v=(0.0492068384015501, 0.0632228803034971),
               c=-0.0134310411410518)
    for M in (200000, 50000):
        r = solve_sde(num_paths=M, dt=0.025, T=1.0, seed=42)
        print(f"M={M} dt={r['dt']}")
        print("  Empirical mean:     ", r["empirical_mean"], "ref", ref["m"])
        print("  Empirical variance: ", r["empirical_variance"], "ref", ref["v"])
        print("  allele_covariance:  ", r["functionals"]["allele_covariance"],
              "+/-", r["functional_se"]["allele_covariance"], "ref", ref["c"])
        print("  simplex guard rows: ", r["simplex_guard_rows"])
    # hooks
    dW = np.sqrt(0.025) * np.random.default_rng(0).standard_normal((1000, 40, 3))
    print("dW hook dt:", solve_sde(1000, 0.025, 1.0, dW=dW)["dt"])
    po = solve_sde(1000, 0.025, 1.0,
                   observables={"x2sq": lambda a: a[:, 1] ** 2})["path_integrals"]["x2sq"]
    print("obs hook:", po.shape)
