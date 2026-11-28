import numpy as np

V_0, KAPPA, THETA, EPS = 0.15, 22.84, 0.218, 8.56
A = KAPPA + EPS**2
B = KAPPA * THETA
C = A - EPS**2 / 4.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    h = 0.5 * dt                           # trapezoid half-step
    a = 1.0 + 0.5 * B * h
    cdt = C * h
    Z = np.full(num_paths, V_0 ** -0.5, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    V = 1.0 / Z**2
    for n in range(Nt):
        V_prev = V
        # implicit trapezoid: Z' = Z + h*f(Z) + h*f(Z') - (eps/2) dW, f(z)=C/(2z)-(B/2)z
        w = Z + h * (C / (2.0 * Z) - 0.5 * B * Z) - 0.5 * EPS * dW[:, n]
        s = np.sqrt(w * w + 2.0 * a * cdt)
        pos = w >= 0
        Z = np.where(pos, (w + s) / (2.0 * a), cdt / np.where(pos, 1.0, s - w))
        V = 1.0 / Z**2
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(V_prev) + phi(V)) * dt

    Y = 1.0 / V
    m = float(np.mean(Y))
    var = float(np.var(Y, ddof=1))
    m4 = float(np.mean((Y - m) ** 4))
    out = {
        "terminal_paths": V,
        "empirical_mean": float(np.mean(V)),
        "empirical_variance": float(np.var(V, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"inv_var_mean": m, "inv_var_variance": var},
        "functional_se": {
            "inv_var_mean": float(np.std(Y, ddof=1) / np.sqrt(num_paths)),
            "inv_var_variance": float(np.sqrt(max(m4 - var**2, 0.0) / num_paths)),
        },
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    for M in (200000, 50000):
        r = solve_sde(M, 0.004, 0.1, seed=42)
        print(M, "mean V", r["empirical_mean"], "var V", r["empirical_variance"],
              r["functionals"], r["functional_se"], "min V", r["terminal_paths"].min())
    r2 = solve_sde(200000, 0.002, 0.1, seed=42)
    print("dt/2 check", r2["functionals"])
    print("exact: 11.622786285052442, 45.23510647598556")
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 10))
    print("dW hook:", solve_sde(1000, 0.004, 0.1, dW=dW)["dt"])
    print("obs hook:", solve_sde(1000, 0.004, 0.1,
          observables={"x": lambda a: 1 / a})["path_integrals"]["x"].shape)
