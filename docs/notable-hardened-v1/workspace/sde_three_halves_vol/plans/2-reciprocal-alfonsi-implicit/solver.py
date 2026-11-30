"""3/2 stochastic-volatility model  dV = kappa V (theta - V) dt + eps V^1.5 dW.

Plan 2: step Y = sqrt(U) = V**(-1/2) (U = 1/V is CIR) by Strang splitting
    dY = [ c/Y - (a/2) Y ] dt - (eps/2) dW,   c = (4 beta - eps^2)/8
into  A: dY = -(a/2) Y dt              (exact flow, Y -> Y exp(-a h/2))
      B: dY = (c/Y) dt - (eps/2) dW    (trapezoidal / Crank-Nicolson in c/Y,
                                        closed-form positive root)
composed  exp(dt/2 A) o B(dt, dW) o exp(dt/2 A).  Step B solves
    Y1^2 - (Z + c dt/(2 Z)) Y1 - c dt/2 = 0,  Z = Y0 - eps dW/2,
whose positive root is unconditionally > 0, so no clipping.  Previously
(scheme_family milstein) the linear part was treated implicitly (Alfonsi).
"""
import numpy as np

X_0 = 0.15
KAPPA = 22.84
THETA = 0.218
EPS = 8.56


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
    beta = KAPPA + EPS ** 2
    c = (4.0 * beta - EPS ** 2) / 8.0
    half = np.exp(-0.25 * a * dt)    # exact linear half-flow of dY = -(a/2) Y dt
    hc = 0.5 * c * dt

    Y = np.full(num_paths, 1.0 / np.sqrt(X_0), dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    V = None
    if obs:
        V = 1.0 / (Y * Y)

    for n in range(Nt):
        Y = Y * half
        # B-step: Y1 = r + hc / Y1,  r = Y0 - eps dW/2 + hc / Y0
        r = Y - 0.5 * EPS * dW[:, n] + hc / Y
        disc = np.sqrt(r * r + 4.0 * hc)
        neg = r < 0.0
        # stable positive root: conjugate form when r < 0 (avoids cancellation)
        Y = np.where(neg,
                     2.0 * hc / np.where(neg, disc - r, 1.0),
                     0.5 * (r + disc))
        Y = Y * half
        if obs:
            V_prev = V
            V = 1.0 / (Y * Y)
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(V_prev) + phi(V)) * dt

    U = Y * Y
    Vt = 1.0 / U

    M = Vt.shape[0]
    out = {
        "terminal_paths": Vt,
        "empirical_mean": float(np.mean(Vt)),
        "empirical_variance": float(np.var(Vt, ddof=1)),
        "num_paths": int(M),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc

    Ubar = float(np.mean(U))
    s2 = float(np.var(U, ddof=1))
    m4 = float(np.mean((U - Ubar) ** 4))
    out["functionals"] = {"inv_var_mean": Ubar, "inv_var_variance": s2}
    out["functional_se"] = {
        "inv_var_mean": float(np.std(U, ddof=1) / np.sqrt(M)),
        "inv_var_variance": float(np.sqrt(max(m4 - s2 ** 2, 0.0) / M)),
    }
    return out


if __name__ == "__main__":
    EXACT_MEAN, EXACT_VAR = 11.622786285052442, 45.23510647598555
    for M in (200000, 50000):
        res = solve_sde(num_paths=M, dt=0.025, T=0.1, seed=42)
        f, se = res["functionals"], res["functional_se"]
        print(f"M={M}  dt={res['dt']}")
        print(f"Empirical mean:     {res['empirical_mean']:.6f}")
        print(f"Empirical variance: {res['empirical_variance']:.6f}")
        print(f"  min V={res['terminal_paths'].min():.4g}  finite={np.isfinite(res['terminal_paths']).all()}")
        print(f"  inv_var_mean     = {f['inv_var_mean']:.5f} +- {se['inv_var_mean']:.5f}"
              f"  (exact {EXACT_MEAN:.5f}, rel {f['inv_var_mean']/EXACT_MEAN-1:+.3%})")
        print(f"  inv_var_variance = {f['inv_var_variance']:.5f} +- {se['inv_var_variance']:.5f}"
              f"  (exact {EXACT_VAR:.5f}, rel {f['inv_var_variance']/EXACT_VAR-1:+.3%})")
    # hooks
    dW = np.sqrt(0.025) * np.random.default_rng(0).standard_normal((1000, 4))
    print("dW hook:", solve_sde(1000, 0.025, 0.1, dW=dW)["dt"])
    r = solve_sde(1000, 0.025, 0.1, observables={"inv": lambda v: 1.0 / v})
    print("obs hook:", r["path_integrals"]["inv"].shape)
