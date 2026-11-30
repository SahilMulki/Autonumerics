"""Lamperti-coordinate trapezoidal (drift-implicit) scheme for the 3/2 stochastic-volatility model.

    dV = kappa V (theta - V) dt + epsilon V^1.5 dW,   V(0) = 0.15

Ito on U = 1/V gives a CIR process driven by -dW, and the Lamperti coordinate
Y = sqrt(U) = 1/sqrt(V) has constant additive noise:

    dY = [ c / Y - (a/2) Y ] dt - (epsilon/2) dW,
    a = kappa*theta,  c = (kappa + 0.75*epsilon^2)/2

Step (trapezoidal / Crank-Nicolson drift, additive noise), one step of size h:

    Y' = Y + (h/2) [ d(Y) + d(Y') ] - (epsilon/2) dW_n,        d(Y) = c/Y - a Y/2

which is the quadratic  q Y'^2 - R Y' - B = 0  with
    q = 1 + a h/4,  B = c h/2,  R = Y (1 - a h/4) + c h/(2 Y) - (epsilon/2) dW_n.
Its unique positive root, Y' = 2B / (sqrt(R^2 + 4 q B) - R), exists for every R, so
Y' > 0 and V = 1/Y'^2 is finite and strictly positive structurally (no clip, no guard).

Every supplied Brownian increment is consumed.  terminal_paths is V = 1/U = 1/Y^2.
"""
import numpy as np

KAPPA = 22.84
THETA = 0.218
EPS = 8.56
X0 = 0.15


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

    a = KAPPA * THETA
    c = 0.5 * (KAPPA + 0.75 * EPS ** 2)
    h = dt
    q = 1.0 + 0.25 * a * h
    B = 0.5 * c * h
    r0 = 1.0 - 0.25 * a * h
    noise = 0.5 * EPS

    Y = np.full(num_paths, 1.0 / np.sqrt(X0), dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        Y_prev = Y
        # explicit part of the trapezoid: Y(1 - a h/4) + (h/2) c/Y, plus the additive noise shift (-eps/2) dW
        R = Y_prev * r0 + B / Y_prev - noise * dW[:, n]
        # positive root of q Y'^2 - R Y' - B = 0, in the cancellation-free form
        Y = 2.0 * B / (np.sqrt(R * R + 4.0 * q * B) - R)
        if obs:
            V_prev = 1.0 / (Y_prev * Y_prev)
            V_new = 1.0 / (Y * Y)
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(V_prev) + phi(V_new)) * dt

    U = Y * Y
    V = 1.0 / U
    nonpositive = int(np.sum(~(np.isfinite(V) & (V > 0.0))))
    M = num_paths
    ubar = float(np.mean(U))
    s2 = float(np.var(U, ddof=1))
    m4 = float(np.mean((U - ubar) ** 4))
    se_mean = float(np.sqrt(s2 / M))
    se_var = float(np.sqrt(max(m4 - s2 ** 2, 0.0) / M))

    out = {
        "terminal_paths": V,
        "empirical_mean": float(np.mean(V)),
        "empirical_variance": float(np.var(V, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "nonpositive_events": nonpositive,
        "functionals": {"inv_var_mean": ubar, "inv_var_variance": s2},
        "functional_se": {"inv_var_mean": se_mean, "inv_var_variance": se_var},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    for M in (200000, 50000):
        r = solve_sde(num_paths=M, dt=0.025, T=0.1, seed=42)
        f, se = r["functionals"], r["functional_se"]
        print(f"num_paths={M}  dt={r['dt']}  nonpositive_events={r['nonpositive_events']}")
        print(f"  Empirical mean (V):     {r['empirical_mean']:.6f}")
        print(f"  Empirical variance (V): {r['empirical_variance']:.6f}")
        print(f"  inv_var_mean     = {f['inv_var_mean']:.6f} +/- {se['inv_var_mean']:.4f}"
              f"  (ref 11.622786, rel {f['inv_var_mean']/11.622786285052442-1:+.4%})")
        print(f"  inv_var_variance = {f['inv_var_variance']:.6f} +/- {se['inv_var_variance']:.4f}"
              f"  (ref 45.235106, rel {f['inv_var_variance']/45.23510647598556-1:+.4%})")
        print(f"  min V = {r['terminal_paths'].min():.4f}, all finite/positive: "
              f"{bool(np.all(np.isfinite(r['terminal_paths'])) and np.all(r['terminal_paths'] > 0))}")

    # hook checks
    dWx = np.sqrt(0.0125) * np.random.default_rng(0).standard_normal((1000, 8))
    print("dW hook dt:", solve_sde(1000, 0.025, 0.1, dW=dWx)["dt"])
    po = solve_sde(1000, 0.025, 0.1, observables={"invV": lambda x: 1.0 / x})["path_integrals"]
    print("obs hook:", po["invV"].shape)
