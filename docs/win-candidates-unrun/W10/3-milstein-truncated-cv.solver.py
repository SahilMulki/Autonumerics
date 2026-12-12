"""CIR integrated bond: full-truncation Milstein with Brownian-bridge substeps
and a regression control variate on (I_h, I_h^2, r_T).

    dr = kappa (theta - r) dt + sigma sqrt(r) dW,   r(0) = X_0
    graded functional: bond = E[exp(-int_0^T r dt)]

Each graded step (of size dt) is split into M internal steps of h = dt/M.  The
internal increments are reconstructed from the supplied increment by a Brownian
bridge so they sum exactly to it:  sub_j = Z_j - mean(Z) + dW_n / M.
"""
import numpy as np

# ---- problem parameters (problem_spec.json) --------------------------------
X_0 = 0.4
KAPPA = 2.0
THETA = 0.4
SIGMA = 1.5

# ---- scheme hyperparameter -------------------------------------------------
M_SUB = 32          # fixed number of internal substeps per graded step


def _cir_mean(t):
    return THETA + (X_0 - THETA) * np.exp(-KAPPA * t)


def _cir_var(t):
    e1 = np.exp(-KAPPA * t)
    e2 = np.exp(-2.0 * KAPPA * t)
    return (SIGMA ** 2 / KAPPA) * (X_0 * (e1 - e2) + 0.5 * THETA * (1.0 - e1) ** 2)


def _control_expectations(T, n_int):
    """Exact-CIR expectations of (I_h, I_h^2, max(r_T,0)) for the trapezoid
    statistic I_h on the internal grid t_j = j*h, j = 0..n_int."""
    h = T / n_int
    t = h * np.arange(n_int + 1)
    w = np.full(n_int + 1, h)
    w[0] = w[-1] = 0.5 * h
    m = _cir_mean(t)
    V = _cir_var(t)
    # K_ij = exp(-kappa |t_i - t_j|) * V(min(t_i, t_j))
    K = np.exp(-KAPPA * np.abs(t[:, None] - t[None, :])) * V[np.minimum.outer(np.arange(n_int + 1),
                                                                         np.arange(n_int + 1))]
    wm = float(w @ m)
    e_c1 = wm
    e_c2 = float(w @ (K @ w)) + wm ** 2
    e_c3 = float(_cir_mean(T))
    return np.array([e_c1, e_c2, e_c3])


def _solve(num_paths, dt, T, seed, dW, observables, M):
    rng = np.random.default_rng(seed)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
    h = dt / M
    sqh = np.sqrt(h)
    obs = observables or {}

    kt = KAPPA * THETA - SIGMA ** 2 / 4.0
    half_sig = 0.5 * SIGMA

    Xp = np.full(num_paths, X_0, dtype=float)     # max(r, 0): the only state the step reads
    I = np.zeros(num_paths)
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        # Brownian-bridge sub-increments summing exactly to dW[:, n]; (M, N) layout
        Z = sqh * rng.standard_normal((M, num_paths))
        Z -= Z.mean(axis=0, keepdims=True)
        Z += dW[:, n][None, :] / M
        for j in range(M):
            Xn = (np.sqrt(Xp) + half_sig * Z[j]) ** 2 + (kt - KAPPA * Xp) * h
            np.maximum(Xn, 0.0, out=Xn)
            I += (0.5 * h) * (Xp + Xn)
            for k, phi in obs.items():
                acc[k] += (0.5 * h) * (phi(Xp) + phi(Xn))
            Xp = Xn

    XT = Xp
    Y = np.exp(-I)

    # ---- control variate: C = (I, I^2, r_T^+), exact expectations ----------
    C = np.column_stack([I, I * I, XT])
    EC = _control_expectations(T, Nt * M)
    Cm = C.mean(axis=0)
    Cc = C - Cm
    scale = Cc.std(axis=0, ddof=1)
    scale[scale == 0.0] = 1.0
    beta_s, *_ = np.linalg.lstsq(Cc / scale, Y - Y.mean(), rcond=None)
    beta = beta_s / scale
    Zcv = Y - (C - EC) @ beta
    bond = float(np.mean(Zcv))
    bond_se = float(np.std(Zcv, ddof=1) / np.sqrt(num_paths))

    out = {
        "terminal_paths": XT,
        "empirical_mean": float(np.mean(XT)),
        "empirical_variance": float(np.var(XT, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"bond": bond},
        "functional_se": {"bond": bond_se},
    }
    if obs:
        out["path_integrals"] = acc
    return out


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    return _solve(num_paths, dt, T, seed, dW, observables, M_SUB)


if __name__ == "__main__":
    import time
    ref = 0.6951788881845377   # reporting only; never returned by the solver

    t0 = time.time()
    res = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    b, se = res["functionals"]["bond"], res["functional_se"]["bond"]
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"bond (400k): {b:.7f}  se={se:.2e}  rel_err_vs_ref={(b-ref)/ref:+.2e}  "
          f"({time.time()-t0:.1f}s)")

    res2 = solve_sde(num_paths=100000, dt=0.04, T=1.0, seed=42)
    b2, se2 = res2["functionals"]["bond"], res2["functional_se"]["bond"]
    print(f"bond (100k): {b2:.7f}  se={se2:.2e}  rel_err_vs_ref={(b2-ref)/ref:+.2e}")
    print(f"two-call difference / combined se: {(b-b2)/np.hypot(se, se2):+.2f}")

    # refinement in M (same seed): choose M where the bond stops moving
    for Mt in (16, 32, 64):
        r = _solve(400000, 0.04, 1.0, 42, None, None, Mt)
        bb = r["functionals"]["bond"]
        print(f"M={Mt:3d}: bond={bb:.7f}  rel_err_vs_ref={(bb-ref)/ref:+.2e}  "
              f"se_rel={r['functional_se']['bond']/bb:.2e}")

    # hooks
    dt_ = 0.04
    dWt = np.sqrt(dt_) * np.random.default_rng(0).standard_normal((2000, 25))
    print("dW hook dt:", solve_sde(2000, 0.5, 1.0, dW=dWt)["dt"])
    print("obs hook:", solve_sde(2000, 0.04, 1.0,
                                 observables={"x": lambda a: a})["path_integrals"]["x"].shape)
