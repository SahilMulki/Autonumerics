import numpy as np

V_0 = 0.15
KAPPA = 22.84
THETA = 0.218
EPS = 8.56


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    """3/2 vol model dV = kappa V (theta - V) dt + eps V^1.5 dW.

    Stepped in Y = 1/V (CIR: dY = (A - B Y) dt - eps sqrt(Y) dW) with the
    exponential-drift Milstein (Kahl-Schurz noise part) scheme; positive by construction.
    """
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    A = KAPPA + EPS ** 2
    B = KAPPA * THETA
    e2 = EPS ** 2
    # Exponential (exact-in-the-linear-part) drift treatment: the mean recursion
    # E[Y+] = e^{-B dt} Y + A (1-e^{-B dt})/B is exact for dm/dt = A - B m.
    # shift > 0 since A (e^{B dt}-1)/B >= A dt > eps^2 dt/4 : positivity structural.
    inv = np.exp(-B * dt)
    shift = A * np.expm1(B * dt) / B - e2 * dt / 4.0

    Y = np.full(num_paths, 1.0 / V_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    phi_prev = {k: phi(1.0 / Y) for k, phi in obs.items()} if obs else {}

    for n in range(Nt):
        # numerator = Y + A dt - eps sqrt(Y) dW + (eps^2/4)(dW^2 - dt), in squared form
        r = np.sqrt(Y) - 0.5 * EPS * dW[:, n]
        Y = (r * r + shift) * inv
        if obs:
            V = 1.0 / Y
            for k, phi in obs.items():
                cur = phi(V)
                acc[k] += 0.5 * (phi_prev[k] + cur) * dt
                phi_prev[k] = cur

    V = 1.0 / Y
    R = 1.0 / V                           # graded quantity 1/V_T
    m = float(np.mean(R))
    s2 = float(np.var(R, ddof=1))
    m4 = float(np.mean((R - m) ** 2 * (R - m) ** 2))
    out = {
        "terminal_paths": V,
        "empirical_mean": float(np.mean(V)),
        "empirical_variance": float(np.var(V, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"inv_var_mean": m, "inv_var_variance": s2},
        "functional_se": {
            "inv_var_mean": float(np.std(R, ddof=1) / np.sqrt(num_paths)),
            "inv_var_variance": float(np.sqrt(max(m4 - s2 ** 2, 0.0) / num_paths)),
        },
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    for M in (200000, 50000):
        r = solve_sde(num_paths=M, dt=0.004, T=0.1, seed=42)
        print(f"M={M} Empirical mean (V):     {r['empirical_mean']:.6f}")
        print(f"M={M} Empirical variance (V): {r['empirical_variance']:.6f}")
        print(f"M={M} functionals: {r['functionals']}  se: {r['functional_se']}")
        print(f"  min V {r['terminal_paths'].min():.4g}, finite {np.isfinite(r['terminal_paths']).all()}")
    print("exact: inv_var_mean 11.622786, inv_var_variance 45.235106")
    dWt = np.sqrt(0.004) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook:", solve_sde(1000, 0.004, 0.1, dW=dWt)["dt"])
    print("obs hook:", solve_sde(1000, 0.004, 0.1,
          observables={"x": lambda a: 1 / a})["path_integrals"]["x"].shape)
