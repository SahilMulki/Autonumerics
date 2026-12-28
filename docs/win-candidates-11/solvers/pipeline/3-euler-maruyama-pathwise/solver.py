"""Regime-switching GBM with occupation time -- Euler-Maruyama, pathwise hinge (plan 3).

State (X, Tau).  The hidden two-state chain J is sampled exactly (switch-time table);
Tau = O(T) is the exact high-regime occupation.  X is stepped by Euler-Maruyama on M
Brownian-bridge sub-steps inside every supplied outer increment, with the occupation-
weighted volatility  s^2 = sig_lo^2 + (sig_hi^2 - sig_lo^2) * occ / h.  The hinge is the
plain pathwise payoff average -- no conditional formula anywhere.
"""
import numpy as np

# ---- problem parameters (problem_spec.json) --------------------------------------
X_0, MU = 1.0, 0.03
SIG_HI, SIG_LO = 0.46, 0.14
R_HI, R_LO = 1.6, 2.4
A_SHOCK, STRIKE = 0.08, 1.25
TAU_LO, TAU_HI = 0.50, 0.70

M_SUB = 4          # internal substeps per outer step (set by the refinement test)
BATCH = 25_000     # paths per batch for the time loop


def _chain_switch_table(chain_rng, num_paths, T):
    """Exact switch times, shape (num_paths, K), padded with +inf.  Start in high.

    Odd switch number leaves high (rate r_hi), even leaves low (rate r_lo).  Consumption
    of chain_rng depends only on num_paths and T, never on dt or on dW.
    """
    cum = np.zeros(num_paths)
    active = np.arange(num_paths)
    cols = []
    r = 0
    while active.size:
        r += 1
        rate = R_HI if r % 2 == 1 else R_LO
        cum[active] += chain_rng.exponential(1.0 / rate, size=active.size)
        col = np.full(num_paths, np.inf)
        col[active] = cum[active]
        cols.append(col)
        active = active[cum[active] <= T]
    S = np.stack(cols, axis=1)
    if S.shape[1] % 2:                       # even number of columns -> pairs (a_k, b_k)
        S = np.concatenate([S, np.full((num_paths, 1), np.inf)], axis=1)
    return S


def _occupation(S, tg):
    """Cumulative high-regime occupation O(t) for each row of S at times tg -> (B, len(tg))."""
    B = S.shape[0]
    # high intervals [a_k, b_k]: a = [0, s2, s4, ...] (0-based S1, S3,...), b = [s1, s3, ...]
    a = np.concatenate([np.zeros((B, 1)), S[:, 1::2]], axis=1)[:, : S.shape[1] // 2]
    b = S[:, 0::2]
    # drop interval columns that are empty for every path in the batch
    keep = np.isfinite(a).any(axis=0)
    a, b = a[:, keep], b[:, keep]
    O = np.zeros((B, tg.size))
    for k in range(a.shape[1]):
        ak = a[:, k][:, None]
        bk = b[:, k][:, None]
        seg = np.minimum(tg[None, :], bk) - ak
        np.maximum(seg, 0.0, out=seg)
        O += seg
    return O


def _simulate(num_paths, dt, T, seed, dW, observables, M):
    ss = np.random.default_rng(seed)
    w_rng, chain_rng, u_rng, sub_rng = ss.spawn(4)

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        supplied = False
    else:
        dW = np.asarray(dW)
        if dW.ndim == 3:
            dW = dW[:, :, 0]
        Nt = dW.shape[1]
        dt = T / Nt
        supplied = True
    h = dt / M

    S = _chain_switch_table(chain_rng, num_paths, T)
    U = u_rng.random(num_paths)
    m_a = np.expm1(A_SHOCK) / A_SHOCK

    tg = np.arange(Nt * M + 1) * h
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}
    X_T = np.empty(num_paths)
    Tau = np.empty(num_paths)
    ds2 = SIG_HI ** 2 - SIG_LO ** 2

    for lo in range(0, num_paths, BATCH):
        hi = min(lo + BATCH, num_paths)
        B = hi - lo
        O = _occupation(S[lo:hi], tg)                       # (B, Nt*M+1)
        if supplied:
            dWb = dW[lo:hi]
        else:
            dWb = np.sqrt(dt) * w_rng.standard_normal((B, Nt))
        X = np.full(B, X_0)
        for n in range(Nt):
            X_prev = X
            Z = np.sqrt(h) * sub_rng.standard_normal((B, M))
            dWs = Z - Z.mean(axis=1, keepdims=True) + dWb[:, n:n + 1] / M
            for j in range(M):
                i = n * M + j
                occ = O[:, i + 1] - O[:, i]
                s2 = SIG_LO ** 2 + ds2 * occ / h
                X = X + MU * X * h + np.sqrt(np.maximum(s2, 0.0)) * X * dWs[:, j]
            if obs:
                st_prev = np.column_stack([X_prev, O[:, n * M]])
                st = np.column_stack([X, O[:, (n + 1) * M]])
                for k, phi in obs.items():
                    acc[k][lo:hi] += 0.5 * (phi(st_prev) + phi(st)) * dt
        X_T[lo:hi] = X
        Tau[lo:hi] = np.clip(O[:, -1], 0.0, T)
        del O

    X_T = X_T * np.exp(A_SHOCK * U) / m_a

    assert np.all(np.isfinite(X_T)) and np.all(np.isfinite(Tau)), "non-finite state"
    assert np.all(X_T > 0.0), "X left (0, inf)"
    assert np.all((Tau >= 0.0) & (Tau <= T)), "Tau outside [0, T]"

    terminal = np.column_stack([X_T, Tau])
    inside = (Tau >= TAU_LO) & (Tau <= TAU_HI)
    payoff = inside * np.maximum(X_T - STRIKE, 0.0)

    out = {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(X_T)), float(np.mean(Tau))],
        "empirical_variance": [float(np.var(X_T, ddof=1)), float(np.var(Tau, ddof=1))],
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
        "functionals": {"hinge": float(np.mean(payoff))},
        "functional_se": {"hinge": float(np.std(payoff, ddof=1) / np.sqrt(num_paths))},
    }
    if obs:
        out["path_integrals"] = acc
    return out


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    return _simulate(num_paths, dt, T, seed, dW, observables, M_SUB)


if __name__ == "__main__":
    import time
    T = 1.0
    ex_mean = [1.030454533953517, 0.6981684361111266]
    ex_var = [0.1786351383623992, 0.07182820926259442]
    prev = None
    for npaths in (1_000_000, 250_000):
        t0 = time.time()
        res = solve_sde(num_paths=npaths, dt=0.01, T=T, seed=42)
        P = res["terminal_paths"]
        print(f"--- num_paths={npaths}  ({time.time() - t0:.1f}s)")
        print(f"Empirical mean:     {res['empirical_mean']}  (exact {ex_mean})")
        print(f"Empirical variance: {res['empirical_variance']}  (exact {ex_var})")
        print("rel err mean:", [abs(m / e - 1) for m, e in zip(res['empirical_mean'], ex_mean)])
        print("rel err var: ", [abs(v / e - 1) for v, e in zip(res['empirical_variance'], ex_var)])
        print("hinge:", res["functionals"]["hinge"], "+/-", res["functional_se"]["hinge"])
        print("corridor fraction:", np.mean((P[:, 1] >= TAU_LO) & (P[:, 1] <= TAU_HI)), "(~0.2038)")
        print("P(Tau==1):", np.mean(P[:, 1] >= T - 1e-12), "(~", np.exp(-1.6), ")")
        print("E[exp(-mu T) X]:", np.exp(-MU * T) * P[:, 0].mean(), "(~1)")
        if prev is not None:
            z = abs(prev[0] - res["functionals"]["hinge"]) / np.hypot(prev[1], res["functional_se"]["hinge"])
            print("|dhinge|/sqrt(se1^2+se2^2):", z)
        prev = (res["functionals"]["hinge"], res["functional_se"]["hinge"])

    # hook checks
    Nt = 100
    dWt = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((2000, Nt))
    r1 = solve_sde(2000, 0.01, T, dW=dWt)
    r2 = solve_sde(2000, 0.01, T, dW=dWt)
    print("dW hook: dt =", r1["dt"], " X reproducible (chain/U/bridge fixed by seed):",
          np.allclose(r1["terminal_paths"], r2["terminal_paths"]))
    r3 = solve_sde(2000, 0.01, T, dW=dWt[:, ::2] + dWt[:, 1::2])
    print("coarser dW dt =", r3["dt"])
    ro = solve_sde(2000, 0.01, T, observables={"x": lambda s: s[:, 0], "occ": lambda s: s[:, 1]})
    print("obs hook:", ro["path_integrals"]["x"].shape,
          "E[int occ ds] =", ro["path_integrals"]["occ"].mean())
