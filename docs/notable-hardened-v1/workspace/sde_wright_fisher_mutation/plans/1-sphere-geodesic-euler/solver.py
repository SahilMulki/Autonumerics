"""Three-allele Wright-Fisher diffusion via a geodesic Euler step on the unit sphere S^2.

With y_k = sqrt(x_k), k = 1..3 and theta_k = 1/2, theta = 3/2, the process is exactly
Brownian motion on S^2 with generator (1/8) Laplacian_S:

    dy = (1/2) (I - y y^T) dW - (1/4) y dt.

General drift in y (for reference):
    dy_k = [ (2 theta_k - 1)/(8 y_k) - (2 theta - 1) y_k / 8 ] dt
           + (1/2) (dW_k - y_k sum_j y_j dW_j)
The singular term (2 theta_k - 1)/(8 y_k) vanishes iff theta_k = 1/2 (asserted below).

The step is the exponential map of the tangent increment, so the Ito drift -y/4 comes from
the geodesic itself (E[cos|v| - 1] = -dt/4) and is NOT added separately.
"""
import numpy as np

X_0, Y_0 = 0.05, 0.15
THETA_K = (0.5, 0.5, 0.5)
THETA = 1.5

# Validity condition of the transform: the singular drift coefficient is exactly zero.
assert all((2.0 * tk - 1.0) == 0.0 for tk in THETA_K), "transform needs theta_k = 1/2"
assert abs(sum(THETA_K) - THETA) < 1e-15


def _x_from_y(y):
    """Simplex coordinates x_k = y_k^2 / |y|^2, shape (M, 3)."""
    y2 = y * y
    return y2 / y2.sum(axis=1, keepdims=True)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt, 3))   # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    x3_0 = 1.0 - X_0 - Y_0
    y = np.empty((num_paths, 3))
    y[:, 0] = np.sqrt(X_0)
    y[:, 1] = np.sqrt(Y_0)
    y[:, 2] = np.sqrt(x3_0)

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    if obs:
        X = _x_from_y(y)[:, :2]

    for n in range(Nt):
        w = dW[:, n, :]
        # tangent projection: v = (1/2)(w - (w.y) y)
        v = 0.5 * (w - np.sum(w * y, axis=1, keepdims=True) * y)
        a = np.sqrt(np.sum(v * v, axis=1, keepdims=True))
        safe = np.where(a > 0.0, a, 1.0)
        # sin(a)/a -> 1 as a -> 0 (use v itself when a == 0)
        sinc = np.where(a > 0.0, np.sin(a) / safe, 1.0)
        y = np.cos(a) * y + sinc * v
        y /= np.sqrt(np.sum(y * y, axis=1, keepdims=True))   # roundoff renormalisation only
        if obs:
            X_prev = X
            X = _x_from_y(y)[:, :2]
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    x = _x_from_y(y)
    x1 = x[:, 0].copy()
    x2 = x[:, 1].copy()
    # ulp-level guard: x1 + x2 = 1 - x3 can exceed 1 by one rounding error.
    over = x1 + x2 > 1.0
    n_roundoff = int(np.count_nonzero(over))
    if n_roundoff:
        x2 = np.minimum(x2, 1.0 - x1)
    Xt = np.column_stack([x1, x2])

    assert np.all(np.isfinite(Xt))
    assert np.all(Xt >= 0.0) and np.all(Xt[:, 0] + Xt[:, 1] <= 1.0), "simplex violated"

    out = {
        "terminal_paths": Xt,
        "empirical_mean": [float(m) for m in np.mean(Xt, axis=0)],
        "empirical_variance": [float(v) for v in np.var(Xt, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "roundoff_guard_count": n_roundoff,
    }
    if observables:
        out["path_integrals"] = acc

    m1, m2 = x1.mean(), x2.mean()
    prod = (x1 - m1) * (x2 - m2)
    cov = float(np.cov(x1, x2, ddof=1)[0, 1])
    out["functionals"] = {"allele_covariance": cov}
    out["functional_se"] = {
        "allele_covariance": float(np.std(prod, ddof=1) / np.sqrt(num_paths))}
    return out


if __name__ == "__main__":
    ref = {"mean": [0.19949614339004582, 0.2467327986641473],
           "var": [0.04920683840155012, 0.0632228803034971],
           "cov": -0.013431041141051772}
    for M in (200000, 50000):
        r = solve_sde(num_paths=M, dt=0.025, T=1.0, seed=42)
        print(f"num_paths={M}  dt={r['dt']}")
        print(f"  Empirical mean:     {r['empirical_mean']}  (exact {ref['mean']})")
        print(f"  Empirical variance: {r['empirical_variance']}  (exact {ref['var']})")
        print(f"  allele_covariance:  {r['functionals']['allele_covariance']:.6f} "
              f"+/- {r['functional_se']['allele_covariance']:.2e}  (exact {ref['cov']})")
        print(f"  roundoff guard hits: {r['roundoff_guard_count']}")
    # confirm both hooks work
    dtc = 0.025
    dWt = np.sqrt(dtc) * np.random.default_rng(0).standard_normal((1000, 40, 3))
    print("dW hook dt:", solve_sde(1000, dtc, 1.0, dW=dWt)["dt"])
    ob = solve_sde(1000, dtc, 1.0, observables={"x1sq": lambda X: X[:, 0] ** 2})
    print("obs hook shape:", ob["path_integrals"]["x1sq"].shape)
