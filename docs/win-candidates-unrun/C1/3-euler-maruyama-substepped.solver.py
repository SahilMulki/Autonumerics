"""Euler-Maruyama with M fixed substeps per graded step for the linear stochastic
delay equation

    dX(t) = -a X(t - tau) dt + sigma dW(t),     X(s) = 1 for s in [-tau, 0].

The outer grid is the supplied dt (or T / dW.shape[1]); inside each outer step the
state is advanced with M Euler-Maruyama substeps of size h = dt / M.  The substep
Brownian increments are a Brownian bridge conditioned to sum exactly to the outer
increment dW[:, n], so the supplied increments are consumed exactly (CRN ladder).
The delayed value X(s - tau) is read by linear interpolation from a per-path ring
buffer (never snapped to a node); lagged times <= 0 read the constant history.
"""
import numpy as np

A = 1.0
TAU = 0.25
SIGMA = 0.4
X0 = 1.0

M_SUB = 100            # substeps per outer step, fixed on every ladder level
CHUNK = 25000          # paths per chunk (ring buffer ~ L * CHUNK * 8 bytes)


def _simulate_chunk(dWc, M, rng, dt, sigma, a, tau, x0, phis):
    """Advance one chunk of paths.

    dWc  : (Nt, P) outer Brownian increments, time-major (contiguous rows).
    phis : dict name -> callable for the trapezoid path integrals (outer grid).
    Returns terminal values (P,) and a dict of path integrals.
    """
    Nt, P = dWc.shape
    h = dt / M
    lag = tau / h                                  # delay in substeps (real-valued)
    lag_int = int(round(lag))
    if abs(lag - lag_int) < 1e-9:
        lag = float(lag_int)
    L = int(np.ceil(lag)) + 2                      # ring length
    nsub = Nt * M

    # Path-independent interpolation indices, one per substep k (time k*h):
    # delayed node position q = k - lag, bracketed by nodes floor(q), floor(q)+1.
    k = np.arange(nsub)
    q = k - lag
    j = np.floor(q + 1e-12).astype(np.int64)
    w = q - j
    w[np.abs(w) < 1e-9] = 0.0
    w[np.abs(w - 1.0) < 1e-9] = 1.0
    slot0 = j % L
    slot1 = (j + 1) % L
    slotn = (k + 1) % L
    integer_lag = bool(np.all(w == 0.0))

    buf = np.full((L, P), x0, dtype=float)         # constant history in every slot
    X = np.full(P, x0, dtype=float)
    acc = {name: np.zeros(P) for name in phis}
    sig_sqrt_h = sigma * np.sqrt(h)
    ah = a * h
    tmp = np.empty(P)

    kk = 0
    for n in range(Nt):
        # Brownian bridge: substep increments summing exactly to dWc[n]
        Z = rng.standard_normal((M, P))
        Z -= Z.mean(axis=0)
        Z *= sig_sqrt_h
        Z += (sigma / M) * dWc[n]
        X_prev = X
        for m in range(M):
            if integer_lag:
                Xd = buf[slot0[kk]]
            else:
                b0 = buf[slot0[kk]]
                b1 = buf[slot1[kk]]
                np.subtract(b1, b0, out=tmp)
                tmp *= w[kk]
                tmp += b0
                Xd = tmp
            Xn = buf[slotn[kk]]
            # Xn may alias the slot of an old node that is no longer needed
            np.multiply(Xd, -ah, out=Xn)
            Xn += X
            Xn += Z[m]
            X = Xn
            kk += 1
        # buf rows are overwritten later; keep an independent copy of the outer node
        X = X.copy()
        for name, phi in phis.items():
            acc[name] += 0.5 * (phi(X_prev) + phi(X)) * dt
        # X_prev for the next outer step is this X (copied), so it survives ring reuse
    return X, acc


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))   # one block, path-major
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]
        rng = np.random.default_rng(seed)    # bridge noise only; dW is used exactly

    phis = dict(observables or {})
    M = M_SUB
    X_out = np.empty(num_paths)
    acc_out = {k: np.empty(num_paths) for k in phis}

    for lo in range(0, num_paths, CHUNK):
        hi = min(lo + CHUNK, num_paths)
        dWc = np.ascontiguousarray(dW[lo:hi].T)
        Xc, accc = _simulate_chunk(dWc, M, rng, dt, SIGMA, A, TAU, X0, phis)
        X_out[lo:hi] = Xc
        for k_ in phis:
            acc_out[k_][lo:hi] = accc[k_]

    out = {
        "terminal_paths": X_out,
        "empirical_mean": float(np.mean(X_out)),
        "empirical_variance": float(np.var(X_out, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc_out
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    res = solve_sde(num_paths=1_000_000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}   (exact 0.260579)")
    print(f"Empirical variance: {res['empirical_variance']:.6f}   (exact 0.095229)")
    print(f"mean rel err {abs(res['empirical_mean']/0.2605794270833333-1):.3%}, "
          f"var rel err {abs(res['empirical_variance']/0.09522909691220237-1):.3%}, "
          f"time {time.time()-t0:.1f}s")
    dWt = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((2000, 25))
    r2 = solve_sde(2000, 0.04, 1.0, dW=dWt)
    print("dW hook: dt =", r2["dt"], " mean =", r2["empirical_mean"])
    r3 = solve_sde(2000, 0.04, 1.0, dW=dWt, observables={"x": lambda a: a})
    print("obs hook:", r3["path_integrals"]["x"].shape)
