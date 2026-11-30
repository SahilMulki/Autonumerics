"""Three-allele Wright-Fisher diffusion (theta_k = 1/2) by rotation splitting on S^2.

In y_k = sqrt(x_k) the process is Brownian motion on the unit sphere with generator
(1/8) Laplacian_S = (1/2) sum_planes (L_ij / 2)^2.  Each step composes the three exact
plane rotations with angles 0.5 * dW_k, in palindromic (alternating) order.  There is
no drift sub-step: the Ito drift is the curvature of the rotation flows.
"""
import numpy as np

THETA_K = (0.5, 0.5, 0.5)
X0 = (0.05, 0.15)
PLANES = ((0, 1), (0, 2), (1, 2))  # channel k drives plane k


def _to_x(y0, y1, y2, guard):
    """x_k = y_k^2 / |y|^2 as a (num_paths, 2) array; roundoff guard on x1 + x2 <= 1."""
    n2 = y0 * y0 + y1 * y1 + y2 * y2
    x1 = y0 * y0 / n2
    x2 = y1 * y1 / n2
    over = x1 + x2 > 1.0
    if over.any():
        guard["count"] += int(over.sum())
        guard["max_excess"] = max(guard["max_excess"], float((x1 + x2 - 1.0).max()))
        x2 = np.minimum(x2, 1.0 - x1)
    return np.stack((x1, x2), axis=1)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    # Validity condition: the singular drift term (2 theta_k - 1)/(8 y_k) vanishes only here.
    assert all(t == 0.5 for t in THETA_K), "rotation splitting needs theta_k = 1/2 exactly"

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, 3))  # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    guard = {"count": 0, "max_excess": 0.0}
    x3_0 = 1.0 - X0[0] - X0[1]
    y = [np.full(num_paths, np.sqrt(X0[0])),
         np.full(num_paths, np.sqrt(X0[1])),
         np.full(num_paths, np.sqrt(x3_0))]

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    phi_prev = None
    if obs:
        X_prev = _to_x(y[0], y[1], y[2], guard)
        phi_prev = {k: np.asarray(f(X_prev), dtype=float) for k, f in obs.items()}

    for n in range(Nt):
        order = (0, 1, 2) if n % 2 == 0 else (2, 1, 0)
        for k in order:
            i, j = PLANES[k]
            ang = 0.5 * dW[:, n, k]
            c, s = np.cos(ang), np.sin(ang)
            yi, yj = y[i], y[j]
            y[i], y[j] = c * yi - s * yj, s * yi + c * yj
        # exact isometry; renormalise once per step only against 1e-16 drift
        nrm = np.sqrt(y[0] ** 2 + y[1] ** 2 + y[2] ** 2)
        y = [yy / nrm for yy in y]
        if obs:
            X_new = _to_x(y[0], y[1], y[2], guard)
            for kname, f in obs.items():
                phi_new = np.asarray(f(X_new), dtype=float)
                acc[kname] += 0.5 * (phi_prev[kname] + phi_new) * dt
                phi_prev[kname] = phi_new

    X = _to_x(y[0], y[1], y[2], guard)
    x1, x2 = X[:, 0], X[:, 1]

    m1, m2 = float(x1.mean()), float(x2.mean())
    cov = float(np.cov(x1, x2, ddof=1)[0, 1])
    cov_se = float(np.std((x1 - m1) * (x2 - m2), ddof=1) / np.sqrt(num_paths))

    out = {
        "terminal_paths": X,
        "empirical_mean": [m1, m2],
        "empirical_variance": [float(np.var(x1, ddof=1)), float(np.var(x2, ddof=1))],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"allele_covariance": cov},
        "functional_se": {"allele_covariance": cov_se},
        "roundoff_guard": dict(guard),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    ref = {"mean": [0.19949614339004582, 0.2467327986641473],
           "var": [0.04920683840155012, 0.0632228803034971],
           "cov": -0.013431041141051772}
    for M in (200000, 50000):
        r = solve_sde(num_paths=M, dt=0.025, T=1.0, seed=42)
        print(f"num_paths={M} dt={r['dt']}")
        print(f"  Empirical mean:     {r['empirical_mean']}  (ref {ref['mean']})")
        print(f"  Empirical variance: {r['empirical_variance']}  (ref {ref['var']})")
        print(f"  allele_covariance:  {r['functionals']['allele_covariance']:.6f} "
              f"+/- {r['functional_se']['allele_covariance']:.6f}  (ref {ref['cov']})")
        print(f"  roundoff guard:     {r['roundoff_guard']}")
        X = r["terminal_paths"]
        print(f"  simplex ok: {bool(np.all((X >= 0).all(axis=1) & (X.sum(axis=1) <= 1.0)))}")

    # hook checks
    dW = np.sqrt(0.025 / 4) * np.random.default_rng(0).standard_normal((1000, 100, 3))
    print("dW hook: dt =", solve_sde(1000, 0.025, 1.0, dW=dW)["dt"])
    res = solve_sde(20000, 0.025, 1.0, observables={
        "x1sq": lambda X: X[:, 0] ** 2,
        "x1x2": lambda X: X[:, 0] * X[:, 1],
        "exp": lambda X: np.exp(X[:, 0] + 2 * X[:, 1])})
    print("obs hook:", {k: v.shape for k, v in res["path_integrals"].items()})
    # Dynkin sanity for phi = x1*x2: L phi = (th1 x2 + th2 x1)/2 - (theta+1) x1 x2
    X = res["terminal_paths"]
    lhs = float(np.mean(X[:, 0] * X[:, 1]))
    L = lambda X: 0.5 * (0.5 * X[:, 1] + 0.5 * X[:, 0]) / 1.0 - 2.5 * X[:, 0] * X[:, 1]
    # path integral of L phi via the hook
    r2 = solve_sde(20000, 0.025, 1.0, observables={"L": L})
    rhs = X0[0] * X0[1] + float(np.mean(r2["path_integrals"]["L"]))
    print(f"Dynkin x1*x2: E[phi(X_T)]={lhs:.5f}  phi0+E[int L phi]={rhs:.5f}")
