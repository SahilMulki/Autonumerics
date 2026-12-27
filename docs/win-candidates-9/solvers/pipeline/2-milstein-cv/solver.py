"""Plan 2 (milstein-cv): scalar Milstein on X with bridge-filled substeps, exact V,
pathwise hinge average with a regression control variate (exact means).

State (X, V):  dX = mu X dt + sigma(t) X dW,  dV = sigma(t)^2 dt,  sigma^2 piecewise
constant on quarters with per-path latent variances s_k = u_k + 0.1 theta_k.
"""
import numpy as np

MU = 0.03
K_STRIKE = 1.15
VSTAR = 0.22
X0 = 1.0
N_ATOMS = 64
U_BASE = 0.01
U_STEP = 0.0055
WEIGHT_MOD = 23
THETA_SCALE = 0.10
M_SUB = 4  # fixed number of Milstein substeps per graded step (never tied to dt)

# Exact terminal moments of V(1) (from problem_spec analytic_moments.values_at_T)
MEAN_V = 0.22499484928651597
VAR_V = 0.0026771226189843734


def _draw_latents(rng, num_paths):
    """Quarterly variances, shape (4, num_paths). Depends only on num_paths."""
    j = np.arange(N_ATOMS)
    w = 2.0 + (j * j) % WEIGHT_MOD
    p = w / w.sum()
    idx = rng.choice(N_ATOMS, size=(num_paths, 4), p=p)
    U = rng.random((num_paths, 4))
    theta = np.sqrt(1.0 - (1.0 - U) ** 0.2)
    s = (U_BASE + U_STEP * idx) + THETA_SCALE * theta
    return np.ascontiguousarray(s.T)


def _run(num_paths, dt, T, seed, dW, observables, M):
    rng = np.random.default_rng(seed)
    S = _draw_latents(rng, num_paths)            # latents first, always
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
    h = dt / M
    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    X = np.full(num_paths, X0, dtype=float)
    V = np.zeros(num_paths)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    sqh = np.sqrt(h)

    if obs:
        state_prev = np.column_stack((X, V))
        phi_prev = {k: np.asarray(f(state_prev), dtype=float) for k, f in obs.items()}

    for n in range(Nt):
        Z = sqh * rng.standard_normal((num_paths, M))
        sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M   # rows sum to dW[:, n]
        for m in range(M):
            t0 = (n * M + m) * h
            t1 = t0 + h
            ov = np.clip(np.minimum(t1, edges[1:]) - np.maximum(t0, edges[:-1]), 0.0, None)
            kmax = int(np.argmax(ov))
            if ov[kmax] >= h * (1.0 - 1e-9):
                s = S[kmax]                                   # whole substep in one quarter
                V += s * h
            else:                                             # straddles a boundary
                s = np.zeros(num_paths)
                for kq in range(4):
                    if ov[kq] > 0.0:
                        s += S[kq] * ov[kq]
                V += s
                s = s / h                                     # time-weighted variance
            d = sub[:, m]
            # Milstein with pre-step X in every term
            X = X + MU * X * h + np.sqrt(s) * X * d + 0.5 * s * X * (d * d - h)
        if obs:
            state = np.column_stack((X, V))
            for k, f in obs.items():
                ph = np.asarray(f(state), dtype=float)
                acc[k] += 0.5 * (phi_prev[k] + ph) * dt
                phi_prev[k] = ph

    return X, V, acc, dt


def _hinge_cv(X, V):
    N = X.shape[0]
    p = np.where(V >= VSTAR, np.maximum(X - K_STRIKE, 0.0), 0.0)
    em = np.exp(MU)
    EV2 = VAR_V + MEAN_V ** 2
    C = np.column_stack((X, V, X * V, V * V, X * V * V))
    EC = np.array([em, MEAN_V, em * MEAN_V, EV2, em * EV2])
    Cc = C - EC
    A = np.column_stack((np.ones(N), Cc))
    coef, *_ = np.linalg.lstsq(A, p, rcond=None)
    beta = coef[1:]
    est = float(np.mean(p - Cc @ beta))
    # residual of the regression (with intercept) is the SE basis
    resid = p - A @ coef
    se = float(np.std(resid, ddof=1) / np.sqrt(N))
    raw = float(np.mean(p))
    raw_se = float(np.std(p, ddof=1) / np.sqrt(N))
    return est, se, raw, raw_se


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    X, V, acc, dt = _run(num_paths, dt, T, seed, dW, observables, M_SUB)
    paths = np.column_stack((X, V))
    est, se, raw, raw_se = _hinge_cv(X, V)
    out = {
        "terminal_paths": paths,
        "empirical_mean": [float(v) for v in np.mean(paths, axis=0)],
        "empirical_variance": [float(v) for v in np.var(paths, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"hinge": est, "hinge_raw": raw},
        "functional_se": {"hinge": se, "hinge_raw": raw_se},
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = solve_sde(num_paths=400000, dt=0.01, T=1.0, seed=42)
    print(f"[400k] time {time.time() - t0:.1f}s")
    print("Empirical mean:    ", r["empirical_mean"], " exact X 1.030454534, V 0.224994849")
    print("Empirical variance:", r["empirical_variance"], " exact X 0.269699935, V 0.002677123")
    print("hinge (CV):", r["functionals"]["hinge"], "+/-", r["functional_se"]["hinge"],
          "| raw:", r["functionals"]["hinge_raw"], "+/-", r["functional_se"]["hinge_raw"],
          "| reference 0.0889207")
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1.0, seed=42)
    print("[100k] hinge:", r2["functionals"]["hinge"], "+/-", r2["functional_se"]["hinge"])

    # substep sensitivity: M = 4, 8, 16 (same seed, 200k paths)
    for M in (4, 8, 16):
        X, V, _, _ = _run(200000, 0.01, 1.0, 42, None, None, M)
        e, s, _, _ = _hinge_cv(X, V)
        print(f"M={M:2d}: hinge {e:.6f} (se {s:.2e})  mean X {X.mean():.6f}  var X {X.var(ddof=1):.6f}")

    # hooks
    dWt = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook dt:", solve_sde(1000, 0.01, 1.0, dW=dWt)["dt"])
    dW2 = np.sqrt(0.005) * np.random.default_rng(1).standard_normal((1000, 200))
    print("dW hook dt (200 steps):", solve_sde(1000, 0.01, 1.0, dW=dW2)["dt"])
    po = solve_sde(2000, 0.01, 1.0, observables={"x": lambda a: a[:, 0], "v": lambda a: a[:, 1]})
    print("obs hook:", {k: v.shape for k, v in po["path_integrals"].items()},
          "E int X ds ~", po["path_integrals"]["x"].mean())
    # non-aligned dt (straddling quarter boundaries) sanity
    rr = solve_sde(20000, 0.03, 1.0)
    print("dt=0.03 (Nt=33) mean V:", rr["empirical_mean"][1], " range:",
          rr["terminal_paths"][:, 1].min(), rr["terminal_paths"][:, 1].max())
