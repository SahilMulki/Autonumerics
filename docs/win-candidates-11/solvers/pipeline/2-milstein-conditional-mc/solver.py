"""Regime-switching GBM with occupation time and a corridor hinge.

Plan 2: exact chain switch times (so Tau is exact), Milstein on X with M Brownian-bridge
substeps per supplied increment and occupation-weighted volatility on each substep, and the
hinge by conditional Monte Carlo (W and U integrated out, given the simulated Tau).

numpy and stdlib only.  No work at import.
"""
import math

import numpy as np

# --- problem parameters (problem_spec.json) ---------------------------------------------
X_0 = 1.0
MU = 0.03
SIGMA_HI = 0.46
SIGMA_LO = 0.14
R_HI = 1.6
R_LO = 2.4
A_SHOCK = 0.08
K_STRIKE = 1.25
TAU_LO = 0.50
TAU_HI = 0.70

M_A = (math.exp(A_SHOCK) - 1.0) / A_SHOCK          # E[exp(aU)]
S2_HI = SIGMA_HI ** 2
S2_LO = SIGMA_LO ** 2
DS2 = S2_HI - S2_LO

# --- scheme parameters ---------------------------------------------------------------------
M_SUB = 4            # internal substeps per supplied increment (fixed count, never a pinned h)
BATCH = 100_000      # path batch; keeps every working array small and cache resident
N_CHEB = 40          # Chebyshev nodes for C(tau) on [TAU_LO, TAU_HI]
N_GL = 24            # Gauss-Legendre nodes for the integral over the shock uniform


# ---------------------------------------------------------------------------------------
# exact chain
# ---------------------------------------------------------------------------------------
def _chain_table(rng, B, T):
    """Switch times, shape (B, K + 1).  Last column is +inf (sentinel).

    Every path starts high; the holding time is exp(r_hi) before an odd-numbered switch and
    exp(r_lo) before an even one.  One exponential per path per round (finished paths simply
    keep growing), so consumption depends on the number of paths only.
    """
    cols = []
    c = np.zeros(B)
    i = 0
    while True:
        rate = R_HI if i % 2 == 0 else R_LO
        c = c + rng.exponential(1.0 / rate, size=B)
        cols.append(c)
        i += 1
        if c.min() >= T:
            break
    cols.append(np.full(B, np.inf))
    return np.column_stack(cols)


def _tau_from_table(S, T):
    """Exact high-regime occupation time on [0, T]; clipped into [0, T] against roundoff."""
    B = S.shape[0]
    b = np.minimum(np.column_stack([np.zeros(B), S]), T)      # (B, K + 2), boundaries
    seg = b[:, 1:] - b[:, :-1]                                 # segment j: [b_j, b_{j+1}]
    tau = seg[:, 0::2].sum(axis=1)                             # even segments are high
    return np.clip(tau, 0.0, T)


def _occupation(t0, t1, state):
    """High-regime time inside [t0, t1] for every path; advances the switch pointers."""
    S, k, nxt, hi = state
    idx = np.flatnonzero(nxt < t1)
    if idx.size == 0:
        return hi * (t1 - t0)
    occ = np.zeros(hi.shape[0])
    pos = np.full(hi.shape[0], t0)
    while idx.size:
        occ[idx] += hi[idx] * (nxt[idx] - pos[idx])
        pos[idx] = nxt[idx]
        k[idx] += 1
        hi[idx] = 1.0 - (k[idx] & 1)
        nxt[idx] = S[idx, k[idx]]
        idx = np.flatnonzero(nxt < t1)
    occ += hi * (t1 - pos)
    return occ


# ---------------------------------------------------------------------------------------
# closed-form conditional hinge  C(tau)
# ---------------------------------------------------------------------------------------
def _ncdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _cond_price(tau, T):
    """E[(X(T) - K)^+ | Tau = tau], integrating W (lognormal) and U (Gauss-Legendre)."""
    V = S2_LO * T + DS2 * tau
    sV = math.sqrt(V)
    xg, wg = np.polynomial.legendre.leggauss(N_GL)
    u = 0.5 * (xg + 1.0)
    w = 0.5 * wg
    total = 0.0
    for ui, wi in zip(u, w):
        F = X_0 * math.exp(MU * T) * math.exp(A_SHOCK * ui) / M_A
        d1 = (math.log(F / K_STRIKE) + 0.5 * V) / sV
        d2 = d1 - sV
        total += wi * (F * _ncdf(d1) - K_STRIKE * _ncdf(d2))
    return total


def _cheb_interpolant(T):
    """Coefficients of C(tau) on [TAU_LO, TAU_HI] from N_CHEB Chebyshev nodes."""
    j = np.arange(N_CHEB)
    xn = np.cos(np.pi * (j + 0.5) / N_CHEB)
    tn = 0.5 * (TAU_HI + TAU_LO) + 0.5 * (TAU_HI - TAU_LO) * xn
    vals = np.array([_cond_price(float(t), T) for t in tn])
    return np.polynomial.chebyshev.chebfit(xn, vals, N_CHEB - 1)


def _cond_hinge_terms(tau, coef):
    """Per-path 1{corridor}(tau) * C(tau)."""
    inside = (tau >= TAU_LO) & (tau <= TAU_HI)
    out = np.zeros_like(tau)
    if inside.any():
        x = (2.0 * tau[inside] - (TAU_HI + TAU_LO)) / (TAU_HI - TAU_LO)
        out[inside] = np.polynomial.chebyshev.chebval(x, coef)
    return out, inside


# ---------------------------------------------------------------------------------------
# the solver
# ---------------------------------------------------------------------------------------
def _solve(num_paths, dt, T, seed, dW, observables, M):
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
    else:
        dW = np.asarray(dW)
        if dW.ndim == 3:
            dW = dW[:, :, 0]
        Nt = dW.shape[1]
        dt = T / Nt
    h = dt / M
    sqh = math.sqrt(h)

    rng = np.random.default_rng(seed)
    w_rng, chain_rng, u_rng, sub_rng = rng.spawn(4)

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    X_T = np.empty(num_paths)
    tau_all = np.empty(num_paths)
    for lo in range(0, num_paths, BATCH):
        hi_ix = min(num_paths, lo + BATCH)
        B = hi_ix - lo

        # exact chain and shock uniform: consumption depends on num_paths only
        S = _chain_table(chain_rng, B, T)
        U = u_rng.random(B)
        tau_all[lo:hi_ix] = _tau_from_table(S, T)

        if dW is None:
            dWb = math.sqrt(dt) * w_rng.standard_normal((B, Nt))
        else:
            dWb = np.ascontiguousarray(dW[lo:hi_ix])

        k = np.zeros(B, dtype=np.int64)
        state = (S, k, S[:, 0].copy(), np.ones(B))      # (table, pointer, next switch, high flag)
        X = np.full(B, X_0, dtype=float)
        O = np.zeros(B)                                 # running occupation (for observables)

        for n in range(Nt):
            X_prev, O_prev = X, O
            Z = sqh * sub_rng.standard_normal((B, M))
            Z -= Z.mean(axis=1, keepdims=True)
            Z += dWb[:, n:n + 1] / M
            t_n = n * dt
            occ_n = 0.0
            for j in range(M):
                occ = _occupation(t_n + j * h, t_n + (j + 1) * h, state)
                s2 = S2_LO + DS2 * (occ / h)
                dws = Z[:, j]
                # Milstein with the substep-average variance rate; uses the pre-step X
                X = X * (1.0 + MU * h + np.sqrt(s2) * dws + 0.5 * s2 * (dws * dws - h))
                occ_n = occ_n + occ
            if obs:
                O = O_prev + occ_n
                sp = np.column_stack([X_prev, O_prev])
                sn = np.column_stack([X, O])
                for name, phi in obs.items():
                    acc[name][lo:hi_ix] += 0.5 * (phi(sp) + phi(sn)) * dt

        # terminal shock, once per path
        X_T[lo:hi_ix] = X * np.exp(A_SHOCK * U) / M_A

    if not (np.all(np.isfinite(X_T)) and np.all(X_T > 0.0)):
        raise FloatingPointError("X left (0, inf) or became non-finite")
    if not (np.all(tau_all >= 0.0) and np.all(tau_all <= T)):
        raise FloatingPointError("Tau left [0, T]")

    terminal = np.column_stack([X_T, tau_all])

    # --- hinge: conditional Monte Carlo over the simulated Tau --------------------------
    coef = _cheb_interpolant(T)
    cond, inside = _cond_hinge_terms(tau_all, coef)
    hinge = float(np.mean(cond))
    hinge_se = float(np.std(cond, ddof=1) / math.sqrt(num_paths))

    raw = inside * np.maximum(X_T - K_STRIKE, 0.0)
    diagnostics = {
        "hinge_raw": float(np.mean(raw)),
        "hinge_raw_se": float(np.std(raw, ddof=1) / math.sqrt(num_paths)),
        "corridor_fraction": float(np.mean(inside)),
        "tau_eq_T_fraction": float(np.mean(tau_all >= T)),
        "martingale_mean": float(np.mean(X_T) * math.exp(-MU * T)),
        "M": M,
    }

    out = {
        "terminal_paths": terminal,
        "empirical_mean": [float(v) for v in np.mean(terminal, axis=0)],
        "empirical_variance": [float(v) for v in np.var(terminal, axis=0, ddof=1)],
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "diagnostics": diagnostics,
    }
    if obs:
        out["path_integrals"] = acc
    return out


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    return _solve(num_paths, dt, T, seed, dW, observables, M_SUB)


# ---------------------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import time

    EX, VX, ET, VT = 1.030454533953517, 0.1786351383623992, 0.6981684361111266, 0.07182820926259442

    if len(sys.argv) > 1 and sys.argv[1] == "refine":
        # M-refinement test: chain, U and the outer dW held fixed; M = 4, 8, 16
        N = 1_000_000
        dt0, T0 = 0.01, 1.0
        dWf = math.sqrt(dt0) * np.random.default_rng(7).standard_normal((N, 100))
        prev = None
        for M in (4, 8, 16):
            t0 = time.time()
            r = _solve(N, dt0, T0, 42, dWf, None, M)
            row = (r["empirical_mean"][0], r["empirical_variance"][0], r["diagnostics"]["hinge_raw"])
            print(f"M={M:2d}  E[X]={row[0]:.6f} (err {row[0]/EX-1:+.2e})  Var[X]={row[1]:.6f} "
                  f"(err {row[1]/VX-1:+.2e})  raw hinge={row[2]:.6f} +- {r['diagnostics']['hinge_raw_se']:.6f}"
                  f"  [{time.time()-t0:.0f}s]")
            if prev:
                print("      moves:", [f"{abs(a/b-1):.2e}" for a, b in zip(row, prev)])
            prev = row
        sys.exit(0)

    res_hist = {}
    for n_paths in (1_000_000, 250_000):
        t0 = time.time()
        res = solve_sde(num_paths=n_paths, dt=0.01, T=1.0, seed=42)
        res_hist[n_paths] = res
        m, v = res["empirical_mean"], res["empirical_variance"]
        d = res["diagnostics"]
        print(f"--- num_paths={n_paths}  ({time.time()-t0:.1f}s)")
        print(f"Empirical mean:     X={m[0]:.6f}  Tau={m[1]:.6f}")
        print(f"Empirical variance: X={v[0]:.6f}  Tau={v[1]:.6f}")
        print(f"rel err  mean X {m[0]/EX-1:+.3e}  var X {v[0]/VX-1:+.3e}  "
              f"mean Tau {m[1]/ET-1:+.3e}  var Tau {v[1]/VT-1:+.3e}")
        print(f"hinge (cond MC) = {res['functionals']['hinge']:.6f} +- {res['functional_se']['hinge']:.6f}"
              f"   raw = {d['hinge_raw']:.6f} +- {d['hinge_raw_se']:.6f}")
        comb = math.hypot(res['functional_se']['hinge'], d['hinge_raw_se'])
        print(f"  |cond - raw| / combined SE (loose, they share Tau) = "
              f"{abs(res['functionals']['hinge'] - d['hinge_raw'])/comb:.2f}")
        print(f"corridor fraction {d['corridor_fraction']:.4f} (0.2038)   "
              f"P(Tau=T) {d['tau_eq_T_fraction']:.4f} (0.2019)   E[e^-muT X] {d['martingale_mean']:.5f}")
    a, b = res_hist[1_000_000], res_hist[250_000]
    z = abs(a["functionals"]["hinge"] - b["functionals"]["hinge"]) / math.hypot(
        a["functional_se"]["hinge"], b["functional_se"]["hinge"])
    print(f"two-count |dhinge| / sqrt(se1^2+se2^2) = {z:.3f}")

    # --- hook checks ---
    dW = math.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    r1 = solve_sde(1000, 0.01, 1.0, dW=dW)
    print("dW hook: dt =", r1["dt"], " shape", r1["terminal_paths"].shape)
    ob = solve_sde(1000, 0.01, 1.0, observables={"x": lambda s: s[:, 0]})
    print("obs hook:", ob["path_integrals"]["x"].shape,
          " mean int X ds =", float(ob["path_integrals"]["x"].mean()), "(~ e^.03-ish 1.0)")
    # interpolant accuracy against direct evaluation
    coef = _cheb_interpolant(1.0)
    rt = np.random.default_rng(3).uniform(TAU_LO, TAU_HI, 20)
    direct = np.array([_cond_price(float(t), 1.0) for t in rt])
    interp, _ = _cond_hinge_terms(rt, coef)
    print("Chebyshev C(tau) max abs err:", float(np.max(np.abs(interp - direct))))
    # Tau from table vs from substep occupations
    r_ = np.random.default_rng(5)
    S = _chain_table(r_, 5000, 1.0)
    st = (S, np.zeros(5000, dtype=np.int64), S[:, 0].copy(), np.ones(5000))
    O = np.zeros(5000)
    for i in range(400):
        O += _occupation(i * 0.0025, (i + 1) * 0.0025, st)
    print("max |Tau_table - sum occ| =", float(np.max(np.abs(_tau_from_table(S, 1.0) - O))))
