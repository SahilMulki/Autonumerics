"""Linear stochastic delay equation, additive noise:

    dX(t) = -a X(t - tau) dt + sigma dW(t),     X(s) = 1 on [-tau, 0]

Scheme: explicit trapezoidal rule on the delayed drift, linear interpolation of the
lagged state on the substep grid, M fixed substeps per supplied step (h = dt / M),
substep increments from a Brownian bridge when the outer increments are supplied.
"""
import math

import numpy as np

A = 1.0
TAU = 0.25
SIGMA = 0.4
X0 = 1.0
M_SUB = 8                    # substeps per outer step (fixed on every ladder level)
CHUNK_BYTES = 96 * 1024**2   # per-chunk budget for the stored path / noise arrays


def _lag_table(n_nodes, r):
    """For each substep node k, the interpolation (index, weight) of X(s_k - tau).

    r = tau / h. Position of the lagged time on the node axis is u = k - r.
    idx < 0 marks the constant-history branch (u <= 0 -> value 1).
    """
    idx = np.full(n_nodes, -1, dtype=np.int64)
    wt = np.zeros(n_nodes)
    for k in range(n_nodes):
        u = k - r
        if u <= 0.0:
            continue
        i = int(math.floor(u))
        w = u - i
        if w < 1e-12:
            w = 0.0
        elif w > 1.0 - 1e-12:
            i, w = i + 1, 0.0
        idx[k], wt[k] = i, w
    return idx, wt


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    # h must not exceed tau, otherwise the trapezoid needs the unknown X_{k+1}
    M = max(M_SUB, int(math.ceil(dt / TAU - 1e-12)))
    h = dt / M
    Nsub = Nt * M
    r = TAU / h
    if abs(r - round(r)) < 1e-9 * max(1.0, r):
        r = float(round(r))
    idx, wt = _lag_table(Nsub + 1, r)

    rng = np.random.default_rng(seed)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    X_T = np.empty(num_paths)

    # chunk so that (Nsub+1) stored nodes + the noise block stay within budget
    per_path = 8 * (Nsub + 1 + 2 * Nsub)
    chunk = int(max(1000, min(num_paths, CHUNK_BYTES // per_path)))
    sqh = math.sqrt(h)
    half_ah = 0.5 * A * h

    for c0 in range(0, num_paths, chunk):
        c1 = min(num_paths, c0 + chunk)
        P = c1 - c0
        if dW is None:
            Bt = np.ascontiguousarray((sqh * rng.standard_normal((P, Nsub))).T)
        else:
            Z = sqh * rng.standard_normal((P, Nt, M))
            sub = Z - Z.mean(axis=2, keepdims=True) + dW[c0:c1, :, None] / M
            Bt = np.ascontiguousarray(sub.reshape(P, Nsub).T)
            del Z, sub

        Xs = np.empty((Nsub + 1, P))
        Xs[0] = X0
        D_cur = np.full(P, 1.0)                  # lag of node 0 is in the history
        phi_prev = {k: f(Xs[0]) for k, f in obs.items()}
        for k in range(Nsub):
            i = idx[k + 1]
            if i < 0:
                D_next = np.full(P, 1.0)
            elif wt[k + 1] == 0.0:
                D_next = Xs[i]
            else:
                w = wt[k + 1]
                D_next = (1.0 - w) * Xs[i] + w * Xs[i + 1]
            Xs[k + 1] = Xs[k] - half_ah * (D_cur + D_next) + SIGMA * Bt[k]
            D_cur = D_next
            for name, f in obs.items():
                phi_new = f(Xs[k + 1])
                acc[name][c0:c1] += 0.5 * (phi_prev[name] + phi_new) * h
                phi_prev[name] = phi_new
        X_T[c0:c1] = Xs[Nsub]
        del Xs, Bt

    out = {
        "terminal_paths": X_T,
        "empirical_mean": float(np.mean(X_T)),
        "empirical_variance": float(np.var(X_T, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    import time

    t0 = time.time()
    res = solve_sde(num_paths=1_000_000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}   (exact 0.260579)")
    print(f"Empirical variance: {res['empirical_variance']:.6f}   (exact 0.095229)")
    print(f"rel err mean {abs(res['empirical_mean'] / 0.2605794270833333 - 1):.3e}, "
          f"var {abs(res['empirical_variance'] / 0.09522909691220237 - 1):.3e}, "
          f"time {time.time() - t0:.1f}s")

    # dW hook + CRN ladder (3 levels sharing one Brownian path)
    P, Nf = 20000, 100
    dWf = math.sqrt(1.0 / Nf) * np.random.default_rng(0).standard_normal((P, Nf))
    xs = []
    for agg in (4, 2, 1):
        d = dWf.reshape(P, -1, agg).sum(axis=2)
        r = solve_sde(P, 0.04, 1.0, dW=d)
        xs.append(r["terminal_paths"])
        print("dW hook: dt =", r["dt"])
    s0, s1 = np.mean(np.abs(xs[0] - xs[1])), np.mean(np.abs(xs[1] - xs[2]))
    print("CRN strong order estimate:", math.log2(s0 / s1))

    # observables hook
    o = solve_sde(1000, 0.04, 1.0, observables={"x": lambda a: a})
    print("obs hook:", o["path_integrals"]["x"].shape)
