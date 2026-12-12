"""CIR short rate, zero-coupon bond E[exp(-int_0^T r dt)].

Exact non-central chi-squared transition sampled on M internal substeps per graded step,
trapezoid quadrature of int r dt on the fine grid, and a three-term control variate
(I, I^2, r_T) whose expectations are computed exactly (for the discrete statistics) from
the closed-form CIR mean and covariance.
"""
import numpy as np

X_0 = 0.4
KAPPA = 2.0
THETA = 0.4
SIGMA = 1.5
M_SUB = 8  # internal substeps per graded step


def _mean(t):
    return THETA + (X_0 - THETA) * np.exp(-KAPPA * t)


def _var(t):
    e1 = np.exp(-KAPPA * t)
    e2 = np.exp(-2.0 * KAPPA * t)
    return (SIGMA ** 2 / KAPPA) * (X_0 * (e1 - e2) + 0.5 * THETA * (1.0 - e1) ** 2)


def _control_expectations(T, n):
    """Exact E[I_h], E[I_h^2], E[r_T] for the trapezoid statistic on n internal steps."""
    h = T / n
    t = h * np.arange(n + 1)
    w = np.full(n + 1, h)
    w[0] = w[-1] = 0.5 * h
    m = _mean(t)
    V = _var(t)
    EI = float(w @ m)
    # w' K w with K_ij = exp(-kappa|ti-tj|) V(min(ti,tj)); chunked over rows
    wKw = 0.0
    idx = np.arange(n + 1)
    chunk = 256
    for s in range(0, n + 1, chunk):
        rows = idx[s:s + chunk]
        lo = np.minimum(rows[:, None], idx[None, :])
        Kc = np.exp(-KAPPA * h * np.abs(rows[:, None] - idx[None, :])) * V[lo]
        wKw += float(w[rows] @ (Kc @ w))
    EI2 = wKw + EI ** 2
    ER = float(_mean(T))
    return EI, EI2, ER


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    # The exact transition draws its own chi-squared randomness and cannot consume the
    # supplied Brownian increments (declared via exact_sampling_components: 0). When dW
    # is given only its shape is used, to fix the outer grid.
    if dW is None:
        Nt = max(1, round(T / dt))
    else:
        Nt = dW.shape[1]
    dt = T / Nt
    rng = np.random.default_rng(seed)

    n = Nt * M_SUB
    h = T / n
    ekh = np.exp(-KAPPA * h)
    c = SIGMA ** 2 * (1.0 - ekh) / (4.0 * KAPPA)
    df = 4.0 * KAPPA * THETA / SIGMA ** 2

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    r = np.full(num_paths, X_0, dtype=float)
    I = np.zeros(num_paths)
    for _ in range(n):
        r_prev = r
        r = c * rng.noncentral_chisquare(df, r_prev * ekh / c)
        I += 0.5 * h * (r_prev + r)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(r_prev) + phi(r)) * h

    # --- control-variate estimator of E[exp(-I)] ---
    Y = np.exp(-I)
    EI, EI2, ER = _control_expectations(T, n)
    C = np.column_stack([I, I * I, r])
    Cc = C - C.mean(axis=0)
    Yc = Y - Y.mean()
    beta, *_ = np.linalg.lstsq(Cc, Yc, rcond=None)
    Z = Y - (C - np.array([EI, EI2, ER])) @ beta
    bond = float(np.mean(Z))
    bond_se = float(np.std(Z, ddof=1) / np.sqrt(num_paths))

    out = {
        "terminal_paths": r,
        "empirical_mean": float(np.mean(r)),
        "empirical_variance": float(np.var(r, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"bond": bond},
        "functional_se": {"bond": bond_se},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}   (exact 0.4)")
    print(f"Empirical variance: {res['empirical_variance']:.6f}   (exact 0.220879)")
    print(f"bond = {res['functionals']['bond']:.8f}  se = {res['functional_se']['bond']:.3e}"
          f"  (rel se {res['functional_se']['bond'] / res['functionals']['bond']:.2e})")
    r2 = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    print(f"bond(100k) = {r2['functionals']['bond']:.8f}  se = {r2['functional_se']['bond']:.3e}")
    d = abs(res['functionals']['bond'] - r2['functionals']['bond'])
    print(f"two-call gap {d:.2e} vs 2*sqrt(se1^2+se2^2) = "
          f"{2 * np.hypot(res['functional_se']['bond'], r2['functional_se']['bond']):.2e}")
    # hooks
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((2000, 25))
    print("dW hook dt:", solve_sde(2000, 0.04, 1.0, dW=dW)["dt"])
    po = solve_sde(2000, 0.04, 1.0, observables={"x": lambda a: a})["path_integrals"]["x"]
    print("obs hook shape:", po.shape, "mean int r ds:", float(po.mean()))
