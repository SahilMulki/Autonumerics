"""3-allele Wright-Fisher mutation SDE (theta_1 = theta_2 = theta_3 = 1/2).

Scheme: geodesic (exponential-map) random walk on the unit sphere in y_k = sqrt(x_k)
coordinates, with a weak-order-2 rescale of the rotation angle.

Ito check (y_k = sqrt(x_k), x_k = y_k^2).  In y-coordinates the full 3-allele system is
Brownian motion on the unit sphere,

    dy = -(1/4) y dt + (1/2) (I - y y^T) dW,    W a 3-d Brownian motion.

Applying Ito to x_i = y_i^2: drift = 2 y_i (-y_i/4) + (1/4) sum_k (delta_ik - y_i y_k)^2
= -x_i/2 + (1 - x_i)/4 = (theta_i - theta x_i)/2 with theta_i = 1/2, theta = 3/2; diffusion
row = y_i dW_i - x_i (y . dW), whose covariance is delta_ij x_i - x_i x_j = a_ij.
"""
import numpy as np

X_0 = 0.05
Y_0 = 0.15


def _to_x(y):
    y2 = y * y
    return y2 / y2.sum(axis=1, keepdims=True)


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
    sqdt = np.sqrt(dt)

    # weak-order-2 angle rescale: matches the exact semigroup to O(dt^3) per step
    c = 1.0 - dt / 48.0

    y = np.empty((num_paths, 3))
    y[:, 0] = np.sqrt(X_0)
    y[:, 1] = np.sqrt(Y_0)
    y[:, 2] = np.sqrt(1.0 - X_0 - Y_0)

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    x_prev = _to_x(y)[:, :2] if obs else None

    for n in range(Nt):
        if dW is None:
            dWn = sqdt * rng.standard_normal((num_paths, 3))
        else:
            dWn = dW[:, n, :]
        yw = np.sum(y * dWn, axis=1, keepdims=True)
        v = 0.5 * (dWn - yw * y)                       # tangent increment
        rho = np.sqrt(np.sum(v * v, axis=1, keepdims=True))
        phi = c * rho
        # c * sinc(phi/pi) * v = sin(phi) * v / rho, safe at rho = 0
        y = np.cos(phi) * y + c * np.sinc(phi / np.pi) * v
        y = y / np.sqrt(np.sum(y * y, axis=1, keepdims=True))   # roundoff only
        if obs:
            x_new = _to_x(y)[:, :2]
            for k, f in obs.items():
                acc[k] += 0.5 * (f(x_prev) + f(x_new)) * dt
            x_prev = x_new

    x = _to_x(y)[:, :2]

    # Floating-point simplex guard: analytically x1 + x2 = 1 - y3^2 <= 1, but a rounded
    # sum can exceed 1 by an ulp when y3^2 < ~1e-16.  Renormalise such rows by their own
    # sum.  Moves a value by at most ~1e-16.
    s = x[:, 0] + x[:, 1]
    bad = s > 1.0
    guard_rows = int(bad.sum())
    if guard_rows:
        x[bad] = x[bad] / s[bad][:, None]
        s2 = x[:, 0] + x[:, 1]
        bad2 = s2 > 1.0
        if bad2.any():
            x[bad2] = x[bad2] * (1.0 - 2.0 ** -52)

    x1, x2 = x[:, 0], x[:, 1]
    z = (x1 - x1.mean()) * (x2 - x2.mean())
    cov = float(np.cov(x1, x2, ddof=1)[0, 1])
    cov_se = float(np.std(z, ddof=1) / np.sqrt(num_paths))

    out = {
        "terminal_paths": x,
        "empirical_mean": [float(x1.mean()), float(x2.mean())],
        "empirical_variance": [float(np.var(x1, ddof=1)), float(np.var(x2, ddof=1))],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"allele_covariance": cov},
        "functional_se": {"allele_covariance": cov_se},
        "simplex_guard_rows": guard_rows,
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    ex_mean = [0.199496143390046, 0.246732798664147]
    ex_var = [0.0492068384015501, 0.0632228803034971]
    ex_cov = -0.0134310411410518
    for M in (200000, 50000):
        r = solve_sde(num_paths=M, dt=0.025, T=1.0, seed=42)
        print(f"M={M}  dt={r['dt']}")
        print(f"  Empirical mean:     {r['empirical_mean']}  (exact {ex_mean})")
        print(f"  Empirical variance: {r['empirical_variance']}  (exact {ex_var})")
        print(f"  allele_covariance:  {r['functionals']['allele_covariance']:.6e} "
              f"+/- {r['functional_se']['allele_covariance']:.2e}  (exact {ex_cov:.6e})")
        print(f"  rel err mean: {[abs(a/b-1) for a, b in zip(r['empirical_mean'], ex_mean)]}")
        print(f"  rel err var:  {[abs(a/b-1) for a, b in zip(r['empirical_variance'], ex_var)]}")
        print(f"  rel err cov:  {abs(r['functionals']['allele_covariance']/ex_cov-1):.4f}")
        t = r["terminal_paths"]
        print(f"  min x: {t.min():.3e}  max(x1+x2): {t.sum(axis=1).max():.17g}  "
              f"finite: {np.isfinite(t).all()}  guard_rows: {r['simplex_guard_rows']}")

    # hooks
    dt = 0.025
    Nt = 40
    dWx = np.sqrt(dt) * np.random.default_rng(0).standard_normal((1000, Nt, 3))
    print("dW hook dt:", solve_sde(1000, dt, 1.0, dW=dWx)["dt"])
    r = solve_sde(1000, dt, 1.0, observables={"x2sq": lambda X: X[:, 1] ** 2})
    print("obs hook:", r["path_integrals"]["x2sq"].shape)

    # Dynkin sanity: phi = x1*x2; L phi = (theta_1 x2 + theta_2 x1)/2 - (theta+1) x1 x2
    obs = {"L": lambda X: 0.25 * (X[:, 1] + X[:, 0]) - 2.5 * X[:, 0] * X[:, 1]}
    r = solve_sde(200000, dt, 1.0, observables=obs)
    t = r["terminal_paths"]
    lhs = np.mean(t[:, 0] * t[:, 1])
    rhs = X_0 * Y_0 + np.mean(r["path_integrals"]["L"])
    print(f"Dynkin x1*x2: lhs={lhs:.6f} rhs={rhs:.6f} resid={lhs-rhs:.2e}")
