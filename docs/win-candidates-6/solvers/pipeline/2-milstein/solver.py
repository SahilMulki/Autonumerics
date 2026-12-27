"""Milstein solver for dX = mu X dt + sigma(t) X dW, dV = sigma(t)^2 dt, with a per-path
random piecewise-constant volatility on four quarters.

Each graded (outer) step is split into M fixed Milstein substeps whose increments are a
Brownian-bridge fill of the supplied outer increment, so every common-random-number level
consumes the supplied dW exactly (rows of the substeps sum to dW[:, n]).
"""
import numpy as np

MU = 0.03
SIGMA_BASE = 0.10
SIGMA_AMP = 0.50
X0 = 1.0
K_STRIKE = 1.8
N_QUARTERS = 4
M_SUB = 4  # fixed Milstein substeps per outer step


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    # Independent streams: thetas first and unconditionally (invariant in dt / dW),
    # then Brownian increments, then bridge fill.
    theta_rng, bm_rng, bridge_rng = np.random.default_rng(seed).spawn(3)

    # theta ~ f(t) = 10 t (1-t^2)^4, inverse CDF sqrt(1 - (1-U)^(1/5)); shape (N, 4)
    U = theta_rng.random((num_paths, N_QUARTERS))
    theta = np.sqrt(1.0 - (1.0 - U) ** 0.2)
    s2 = (SIGMA_BASE + SIGMA_AMP * theta) ** 2          # sigma_k^2, (N, 4)
    s = np.sqrt(s2)

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * bm_rng.standard_normal((num_paths, Nt))
    else:
        dW = np.asarray(dW)
        if dW.ndim == 3:
            dW = dW[..., 0]
        Nt = dW.shape[1]
        dt = T / Nt

    M = M_SUB
    h = dt / M
    Q = T / N_QUARTERS

    X = np.full(num_paths, X0, dtype=float)
    V = np.zeros(num_paths)

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    state_prev = np.stack([X, V], axis=1) if obs else None

    for n in range(Nt):
        Z = np.sqrt(h) * bridge_rng.standard_normal((num_paths, M))
        sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M
        for j in range(M):
            t0 = n * dt + j * h
            t1 = t0 + h
            k0 = min(N_QUARTERS - 1, int(np.floor((t0 + 1e-6 * h) / Q)))
            k1 = min(N_QUARTERS - 1, int(np.floor((t1 - 1e-6 * h) / Q)))
            if k0 == k1:
                v = h * s2[:, k0]
                s_eff = s[:, k0]
                s_eff2 = s2[:, k0]
            else:
                # straddling step: exact integrated variance over the substep
                v = np.zeros(num_paths)
                for k in range(N_QUARTERS):
                    ov = min(t1, (k + 1) * Q) - max(t0, k * Q)
                    if ov > 0:
                        v += ov * s2[:, k]
                s_eff2 = v / h
                s_eff = np.sqrt(s_eff2)
            dB = sub[:, j]
            X = X * (1.0 + MU * h + s_eff * dB + 0.5 * s_eff2 * (dB * dB - h))
            V = V + v
        if obs:
            state = np.stack([X, V], axis=1)
            for name, phi in obs.items():
                acc[name] += 0.5 * (phi(state_prev) + phi(state)) * dt
            state_prev = state

    terminal = np.stack([X, V], axis=1)
    payoff = np.maximum(X - K_STRIKE, 0.0)
    out = {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"hinge": float(np.mean(payoff))},
        "functional_se": {"hinge": float(np.std(payoff, ddof=1) / np.sqrt(num_paths))},
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    ref = dict(mx=1.030454533953517, vx=0.09877792215835589,
               mv=0.08860750360750361, vv=0.000681530445464428, hinge=0.0054655075565672)
    for npaths in (400000, 100000):
        r = solve_sde(num_paths=npaths, dt=0.01, T=1.0, seed=42)
        print(f"num_paths={npaths}")
        print(f"  Empirical mean:     {r['empirical_mean']}  (exact X {ref['mx']:.6f}, V {ref['mv']:.6f})")
        print(f"  Empirical variance: {r['empirical_variance']}  (exact X {ref['vx']:.6f}, V {ref['vv']:.6f})")
        print(f"  hinge: {r['functionals']['hinge']:.6e} +/- {r['functional_se']['hinge']:.2e}"
              f"  (ref {ref['hinge']:.6e})")
    dWt = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((2000, 100))
    print("dW hook dt:", solve_sde(2000, 0.01, 1.0, dW=dWt)["dt"])
    dWt2 = np.sqrt(0.02) * np.random.default_rng(0).standard_normal((2000, 50))
    print("dW hook (coarse) dt:", solve_sde(2000, 0.01, 1.0, dW=dWt2)["dt"])
    po = solve_sde(2000, 0.01, 1.0, observables={"x": lambda a: a[:, 0]})
    print("obs hook:", po["path_integrals"]["x"].shape)
