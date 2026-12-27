"""Euler-Maruyama on X with bridge-filled substeps, exact summation for V.

dX = mu X dt + sigma(t) X dW,   dV = sigma(t)^2 dt,   X(0)=1, V(0)=0, t in [0,1]
sigma(t)^2 = u_k + 0.10 theta_k on quarter k (per-path latents, drawn once, first).

Plan 3 is the baseline: plain pathwise hinge average, no variance reduction.
"""
import numpy as np

MU = 0.03
K_STRIKE = 1.15
VSTAR = 0.22
X0 = 1.0
V0 = 0.0
N_ATOMS = 64
U_BASE = 0.01
U_STEP = 0.0055
WEIGHT_MOD = 23
THETA_SCALE = 0.10
QUARTER_EDGES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
M_SUB = 4  # fixed number of substeps per graded step (never a pinned h)


def _lattice():
    j = np.arange(N_ATOMS)
    w = 2.0 + (j * j) % WEIGHT_MOD
    return U_BASE + U_STEP * j, w / w.sum()


def _draw_latents(rng, num_paths):
    """Shapes depend only on num_paths; drawn before any Brownian randomness."""
    u_vals, p = _lattice()
    idx = rng.choice(N_ATOMS, size=(num_paths, 4), p=p)
    U = rng.random((num_paths, 4))
    theta = np.sqrt(1.0 - (1.0 - U) ** 0.2)
    return u_vals[idx] + THETA_SCALE * theta          # (num_paths, 4) quarterly variances


def _overlap_weights(t0, h):
    """Fraction of [t0, t0+h] lying in each quarter -> time-weighted variance."""
    lo = np.maximum(QUARTER_EDGES[:-1], t0)
    hi = np.minimum(QUARTER_EDGES[1:], t0 + h)
    return np.clip(hi - lo, 0.0, None) / h


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None,
              substeps: int = M_SUB) -> dict:
    rng = np.random.default_rng(seed)
    # Latents FIRST, identical whether or not dW is supplied (CRN across levels).
    S = _draw_latents(rng, num_paths)

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    M = int(substeps)
    h = dt / M
    sqh = np.sqrt(h)

    X = np.full(num_paths, X0, dtype=float)
    V = np.full(num_paths, V0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev, V_prev = X, V
        if obs:
            state_prev = np.column_stack([X_prev, V_prev])
        # Brownian bridge: rows sum to dW[:, n] exactly.
        Z = sqh * rng.standard_normal((num_paths, M))
        sub = Z - Z.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M
        Xn = X.copy()
        Vn = V.copy()
        for m in range(M):
            t0 = n * dt + m * h
            s = S @ _overlap_weights(t0, h)            # time-weighted variance on the substep
            Xn += MU * Xn * h + np.sqrt(s) * Xn * sub[:, m]
            Vn += s * h
        X, V = Xn, Vn
        if obs:
            state = np.column_stack([X, V])
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(state_prev) + phi(state)) * dt

    term = np.column_stack([X, V])
    payoff = (V >= VSTAR) * np.maximum(X - K_STRIKE, 0.0)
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
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    import time
    EX = [1.030454533953517, 0.26969993491033, 0.22499484928651597, 0.0026771226189843734]
    HINGE_REF = 0.0889207

    t = time.time()
    r = solve_sde(400000, 0.01, 1.0, seed=42)
    print(f"[graded 400k] time {time.time() - t:.1f}s")
    m, v = r["empirical_mean"], r["empirical_variance"]
    print(f"Empirical mean:     X={m[0]:.6f}  V={m[1]:.6f}")
    print(f"Empirical variance: X={v[0]:.6f}  V={v[1]:.6f}")
    print(f"exact mean/var:     X={EX[0]:.6f}/{EX[1]:.6f}  V={EX[2]:.6f}/{EX[3]:.6f}")
    print(f"rel err mean X={abs(m[0]/EX[0]-1):.2e} V={abs(m[1]/EX[2]-1):.2e}; "
          f"var X={abs(v[0]/EX[1]-1):.2e} V={abs(v[1]/EX[3]-1):.2e}")
    h, se = r["functionals"]["hinge"], r["functional_se"]["hinge"]
    print(f"hinge = {h:.6f} +/- {se:.6f}  (rel se {se/h:.2e}; documentary ref {HINGE_REF}, "
          f"rel err {abs(h/HINGE_REF-1):.2e})")
    tp = r["terminal_paths"]
    assert np.all(np.isfinite(tp)) and np.all(tp[:, 0] > 0), "constraint violated"
    assert tp[:, 1].min() >= 0.01 - 1e-9 and tp[:, 1].max() <= 0.4565 + 1e-9

    r2 = solve_sde(100000, 0.01, 1.0, seed=42)
    print(f"[100k] hinge = {r2['functionals']['hinge']:.6f} +/- {r2['functional_se']['hinge']:.6f}")

    # substep refinement study (200k paths, same seed): moments/hinge should barely move
    print("substep study (200k paths):")
    for M in (4, 8, 16):
        rr = solve_sde(200000, 0.01, 1.0, seed=42, substeps=M)
        print(f"  M={M:2d}: meanX={rr['empirical_mean'][0]:.6f} varX={rr['empirical_variance'][0]:.6f} "
              f"hinge={rr['functionals']['hinge']:.6f}")

    # hooks
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook dt:", solve_sde(1000, 0.01, 1.0, dW=dW)["dt"])
    dW2 = np.sqrt(0.02) * np.random.default_rng(0).standard_normal((1000, 50))
    print("dW hook (Nt=50) dt:", solve_sde(1000, 0.01, 1.0, dW=dW2)["dt"])
    po = solve_sde(1000, 0.01, 1.0, observables={"x": lambda a: a[:, 0]})["path_integrals"]["x"]
    print("obs hook:", po.shape)
