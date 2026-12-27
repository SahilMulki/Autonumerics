"""Euler-Maruyama with Brownian-bridge substeps for the random piecewise-constant
volatility GBM  dX = mu X dt + sigma(t) X dW,  dV = sigma(t)^2 dt.

State columns of terminal_paths: (X, V).  Plan 3: baseline EM control, M = 16
substeps per graded step, hinge = plain pathwise average of (X(1) - K)^+.
"""
import numpy as np

MU = 0.03
SIGMA_BASE = 0.10
SIGMA_AMP = 0.50
K_STRIKE = 1.8
X0 = 1.0
V0 = 0.0
N_QUARTERS = 4
M_SUB = 16          # fixed number of internal substeps per graded step


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    theta_rng, bm_rng, bridge_rng = np.random.default_rng(seed).spawn(3)

    # theta first and unconditionally: independent of dt and of whether dW was given.
    U = theta_rng.random((num_paths, N_QUARTERS))
    theta = np.sqrt(1.0 - (1.0 - U) ** 0.2)
    sig = SIGMA_BASE + SIGMA_AMP * theta           # (P, 4)
    sig2 = sig ** 2

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * bm_rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    M = M_SUB
    h = dt / M
    qlen = T / N_QUARTERS
    q_lo = np.arange(N_QUARTERS) * qlen
    q_hi = q_lo + qlen
    eps = 1e-12 * T

    X = np.full(num_paths, X0, dtype=float)
    V = np.full(num_paths, V0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    sqrt_h = np.sqrt(h)

    for n in range(Nt):
        t0 = n * dt
        t1 = t0 + dt
        # Brownian-bridge substeps: exact conditional law given the supplied increment.
        Z = sqrt_h * bridge_rng.standard_normal((num_paths, M))
        sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M

        k0 = min(N_QUARTERS - 1, int(np.floor(N_QUARTERS * t0 / T + 1e-12)))
        straddle = (t1 > q_hi[k0] + eps) and k0 < N_QUARTERS - 1

        X_prev = X
        if obs:
            state_prev = np.column_stack((X, V))

        if not straddle:
            s = sig[:, k0]
            a = 1.0 + MU * h
            Xn = X
            for j in range(M):
                Xn = Xn * (a + s * sub[:, j])
            X = Xn
            V = V + sig2[:, k0] * dt
        else:
            # exact integrated variance per substep, s_eff = sqrt(v / h)
            tj = t0 + h * np.arange(M)
            lo = np.maximum(tj[None, :], q_lo[:, None])
            hi = np.minimum((tj + h)[None, :], q_hi[:, None])
            overlap = np.clip(hi - lo, 0.0, None)          # (4, M)
            # the last quarter is closed on the right
            v = sig2 @ overlap                              # (P, M)
            s_eff = np.sqrt(v / h)
            Xn = X
            for j in range(M):
                Xn = Xn * (1.0 + MU * h + s_eff[:, j] * sub[:, j])
            X = Xn
            V = V + v.sum(axis=1)

        if obs:
            state = np.column_stack((X, V))
            for name, phi in obs.items():
                acc[name] += 0.5 * (phi(state_prev) + phi(state)) * dt

    term = np.column_stack((X, V))
    payoff = np.maximum(X - K_STRIKE, 0.0)
    out = {
        "terminal_paths": term,
        "empirical_mean": [float(v) for v in np.mean(term, axis=0)],
        "empirical_variance": [float(v) for v in np.var(term, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"hinge": float(np.mean(payoff))},
        "functional_se": {"hinge": float(np.std(payoff, ddof=1) / np.sqrt(num_paths))},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    import time
    t_start = time.time()
    res = solve_sde(num_paths=400000, dt=0.01, T=1.0, seed=42)
    el = time.time() - t_start
    T_ = res["terminal_paths"]
    print(f"Empirical mean     (X, V): {res['empirical_mean']}")
    print(f"Empirical variance (X, V): {res['empirical_variance']}")
    print(f"hinge = {res['functionals']['hinge']:.8f} +/- {res['functional_se']['hinge']:.2e} "
          f"(ref 0.0054655075565672)")
    print(f"X>0: {bool(np.all(T_[:, 0] > 0))}  finite: {bool(np.all(np.isfinite(T_)))}  "
          f"V range: [{T_[:,1].min():.4f}, {T_[:,1].max():.4f}]  time {el:.1f}s")
    print("exact: mean X 1.030454533953517, var X 0.09877792215835589, "
          "mean V 0.08860750360750361, var V 0.000681530445464428")

    r2 = solve_sde(num_paths=100000, dt=0.01, T=1.0, seed=42)
    print(f"100k-path hinge = {r2['functionals']['hinge']:.8f} (differs: "
          f"{r2['functionals']['hinge'] != res['functionals']['hinge']})")

    # hook checks: explicit dW (non-nested grid exercising the straddle branch) and observables
    dt_h = 0.01
    dWt = np.sqrt(dt_h) * np.random.default_rng(0).standard_normal((2000, 100))
    print("dW hook dt:", solve_sde(2000, dt_h, 1.0, dW=dWt)["dt"])
    dW7 = np.sqrt(1 / 7) * np.random.default_rng(1).standard_normal((2000, 7))
    r7 = solve_sde(2000, 1 / 7, 1.0, dW=dW7)
    print("straddle (Nt=7) V range:", r7["terminal_paths"][:, 1].min(), r7["terminal_paths"][:, 1].max())
    o = solve_sde(2000, 0.01, 1.0, observables={"x": lambda s: s[:, 0]})
    print("obs hook:", o["path_integrals"]["x"].shape)

    # invariants
    Xf, Vf = T_[:, 0], T_[:, 1]
    Zs = (np.log(Xf) - MU + 0.5 * Vf) / np.sqrt(Vf)
    for nm, f, ref in [("X^2 e^-V e^-2mu", Xf**2 * np.exp(-Vf - 2 * MU), 1.0),
                       ("e^{mu-V}/X", np.exp(MU - Vf) / Xf, 1.0),
                       ("E[Z]", Zs, 0.0), ("E[Z^2]", Zs**2, 1.0)]:
        z = (f.mean() - ref) / (f.std(ddof=1) / np.sqrt(len(f)))
        print(f"invariant {nm}: mean={f.mean():.6f} z={z:+.2f}")
