"""Exact-transition solver for the occupation-time corridor call.

State (X, Tau) with a hidden two-state chain J.  The chain is sampled exactly
(switch times), Tau comes from the exact occupation time, X takes an exact-in-law
log-step on the supplied Brownian increments, and the hinge is estimated by
sampling Tau from its closed-form occupation-time density on the corridor
(antithetic uniform proposal) times the closed-form conditional call price.
"""
import math

import numpy as np

# ---- problem parameters (problem_spec.json) --------------------------------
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
M_A = (math.exp(A_SHOCK) - 1.0) / A_SHOCK
C_VAR = SIGMA_HI ** 2 - SIGMA_LO ** 2

_BATCH = 100_000
_SERIES_TERMS = 40
_CHEB_NODES = 40
_GL_NODES = 24


# ---- exact two-state chain --------------------------------------------------
def _chain_switch_times(n, rng, T):
    """Switch-time table (n, K) of a chain started in high; padded with T.

    Column k holds the (k+1)-th switch time, clipped to T.  Holding times are
    drawn in rounds, one exponential per still-active path, rate r_hi for the
    1st, 3rd, ... holding time and r_lo for the 2nd, 4th, ...
    """
    cols = []
    t = np.zeros(n)
    active = np.arange(n)
    k = 0
    while active.size:
        rate = R_HI if k % 2 == 0 else R_LO
        t_new = t[active] + rng.exponential(1.0 / rate, size=active.size)
        col = np.full(n, T)
        col[active] = np.minimum(t_new, T)
        t[active] = t_new
        cols.append(col)
        active = active[t_new < T]
        k += 1
    return np.stack(cols, axis=1)


def _occupation(sw, grid, T):
    """High-state occupation O(t) on `grid` for each path; sw is (n, K)."""
    n, K = sw.shape
    zeros = np.zeros(n)
    O = np.zeros((n, grid.size))
    # high on [s_{k-1}, s_k) for k = 0, 2, 4, ... with s_{-1} = 0
    for k in range(0, K + 1, 2):
        lo = zeros if k == 0 else sw[:, k - 1]
        hi = sw[:, k] if k < K else np.full(n, T)
        idx = np.nonzero(lo < T)[0]
        if idx.size == 0:
            break
        l, h = lo[idx][:, None], hi[idx][:, None]
        O[idx] += np.clip(grid[None, :], l, h) - l
    return O


# ---- law of Tau and the conditional call price -------------------------------
def _tau_density(s, T=1.0):
    """Density of the absolutely continuous part of Tau(T), chain started high."""
    s = np.asarray(s, dtype=float)
    u = T - s
    z = R_HI * R_LO * s * u
    A = np.ones_like(s)
    sum_a = A.copy()
    sum_ka = np.zeros_like(s)
    for k in range(1, _SERIES_TERMS):
        A = A * z / (k * k)
        sum_a += A
        sum_ka += k * A
    return np.exp(-R_HI * s - R_LO * u) * (R_HI * sum_a + sum_ka / u)


def _bs_call(F, K, V):
    sv = math.sqrt(V)
    d1 = (math.log(F / K) + 0.5 * V) / sv
    d2 = d1 - sv
    n1 = 0.5 * math.erfc(-d1 / math.sqrt(2.0))
    n2 = 0.5 * math.erfc(-d2 / math.sqrt(2.0))
    return F * n1 - K * n2


def _cond_price_exact(tau, T=1.0):
    """C(tau) = int_0^1 BS(F(u), K, V(tau)) du, V = s_lo^2 T + c tau."""
    V = SIGMA_LO ** 2 * T + C_VAR * tau
    x, w = np.polynomial.legendre.leggauss(_GL_NODES)
    us, ws = 0.5 * (x + 1.0), 0.5 * w
    total = 0.0
    for u, wt in zip(us, ws):
        F = X_0 * math.exp(MU * T) * math.exp(A_SHOCK * u) / M_A
        total += wt * _bs_call(F, K_STRIKE, V)
    return total


def _build_price_interpolant(T=1.0):
    j = np.arange(_CHEB_NODES)
    xn = np.cos(np.pi * (j + 0.5) / _CHEB_NODES)               # nodes in [-1, 1]
    tn = 0.5 * (TAU_LO + TAU_HI) + 0.5 * (TAU_HI - TAU_LO) * xn
    vals = np.array([_cond_price_exact(t, T) for t in tn])
    return np.polynomial.chebyshev.chebfit(xn, vals, _CHEB_NODES - 1)


def _cond_price(coef, tau):
    x = (2.0 * tau - (TAU_LO + TAU_HI)) / (TAU_HI - TAU_LO)
    return np.polynomial.chebyshev.chebval(x, coef)


def corridor_quadrature(T=1.0, nodes=80):
    """(P(corridor), hinge) by Gauss-Legendre -- diagnostics / validation only."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    s = TAU_LO + 0.5 * (TAU_HI - TAU_LO) * (x + 1.0)
    wt = 0.5 * (TAU_HI - TAU_LO) * w
    f = _tau_density(s, T)
    C = _cond_price(_build_price_interpolant(T), s)
    return float(np.sum(wt * f)), float(np.sum(wt * f * C))


# ---- solver ------------------------------------------------------------------
def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
    else:
        if dW.ndim == 3:
            dW = dW[..., 0]
        Nt = dW.shape[1]
        dt = T / Nt
    grid = np.linspace(0.0, T, Nt + 1)

    # independent streams: consumption depends on num_paths only (never dt / dW)
    rng = np.random.default_rng(seed)
    w_rng, chain_rng, u_rng, tau_rng = rng.spawn(4)
    U = u_rng.random(num_paths)

    X = np.empty(num_paths)          # post-shock terminal X
    Tau = np.empty(num_paths)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}
    obs = observables or {}

    for b0 in range(0, num_paths, _BATCH):
        b1 = min(b0 + _BATCH, num_paths)
        n = b1 - b0
        sw = _chain_switch_times(n, chain_rng, T)
        O = _occupation(sw, grid, T)                         # (n, Nt+1)
        Tau[b0:b1] = np.clip(O[:, -1], 0.0, T)
        dWb = dW[b0:b1] if dW is not None else \
            math.sqrt(dt) * w_rng.standard_normal((n, Nt))

        logX = np.full(n, math.log(X_0))
        if obs:
            Xprev_state = np.column_stack([np.exp(logX), O[:, 0]])
        for step in range(Nt):
            occ = O[:, step + 1] - O[:, step]
            s2 = SIGMA_LO ** 2 + C_VAR * np.clip(occ / dt, 0.0, 1.0)
            logX += (MU - 0.5 * s2) * dt + np.sqrt(s2) * dWb[:, step]
            if obs:
                state = np.column_stack([np.exp(logX), O[:, step + 1]])
                for k, phi in obs.items():
                    acc[k][b0:b1] += 0.5 * (phi(Xprev_state) + phi(state)) * dt
                Xprev_state = state
        X[b0:b1] = np.exp(logX) * np.exp(A_SHOCK * U[b0:b1]) / M_A

    terminal = np.column_stack([X, Tau])
    out = {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(X)), float(np.mean(Tau))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(Tau, ddof=1))],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if obs:
        out["path_integrals"] = acc

    # ---- hinge from the closed-form law of Tau (antithetic uniform proposal) --
    coef = _build_price_interpolant(T)
    width = TAU_HI - TAU_LO
    npair = max(1, num_paths // 2)
    t1 = TAU_LO + 0.5 * width * tau_rng.random(npair)
    t2 = (TAU_LO + TAU_HI) - t1
    g1 = width * _tau_density(t1, T) * _cond_price(coef, t1)
    g2 = width * _tau_density(t2, T) * _cond_price(coef, t2)
    pair = 0.5 * (g1 + g2)
    hinge = float(np.mean(pair))
    hinge_se = float(np.std(pair, ddof=1) / math.sqrt(npair)) if npair > 1 else float("nan")
    out["functionals"] = {"hinge": hinge}
    out["functional_se"] = {"hinge": hinge_se}

    # ---- diagnostics (not graded functionals) ----------------------------------
    inc = (Tau >= TAU_LO) & (Tau <= TAU_HI)
    cm = np.where(inc, _cond_price(coef, np.clip(Tau, TAU_LO, TAU_HI)), 0.0)
    raw = np.where(inc, np.maximum(X - K_STRIKE, 0.0), 0.0)
    out["diagnostics"] = {
        "hinge_cond_mc": float(np.mean(cm)),
        "hinge_cond_mc_se": float(np.std(cm, ddof=1) / math.sqrt(num_paths)),
        "hinge_raw": float(np.mean(raw)),
        "hinge_raw_se": float(np.std(raw, ddof=1) / math.sqrt(num_paths)),
        "corridor_fraction": float(np.mean(inc)),
        "martingale_mean": float(np.mean(X) * math.exp(-MU * T)),
    }
    return out


if __name__ == "__main__":
    import time

    t0 = time.time()
    r = solve_sde(num_paths=1_000_000, dt=0.01, T=1.0, seed=42)
    print(f"[1e6] time {time.time() - t0:.1f}s")
    print(f"Empirical mean:     {r['empirical_mean']}")
    print(f"Empirical variance: {r['empirical_variance']}")
    print(f"hinge: {r['functionals']['hinge']:.8f}  se: {r['functional_se']['hinge']:.3e}")
    print("diagnostics:", r["diagnostics"])
    r2 = solve_sde(num_paths=250_000, dt=0.01, T=1.0, seed=42)
    print(f"[2.5e5] mean {r2['empirical_mean']}  var {r2['empirical_variance']}")
    h1, h2 = r["functionals"]["hinge"], r2["functionals"]["hinge"]
    s1, s2 = r["functional_se"]["hinge"], r2["functional_se"]["hinge"]
    print(f"hinge 2.5e5: {h2:.8f} se {s2:.3e}; |d|/sqrt(se1^2+se2^2) = "
          f"{abs(h1 - h2) / math.sqrt(s1 ** 2 + s2 ** 2):.3f}")
    print("exact: mean [1.030454533953517, 0.6981684361111266] "
          "var [0.1786351383623992, 0.07182820926259442]")
    # hooks
    dWt = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((2000, 100))
    print("dW hook dt:", solve_sde(2000, 0.01, 1.0, dW=dWt)["dt"])
    dWt2 = np.sqrt(0.02) * np.random.default_rng(0).standard_normal((2000, 50))
    print("dW hook dt (Nt=50):", solve_sde(2000, 0.01, 1.0, dW=dWt2)["dt"])
    po = solve_sde(2000, 0.01, 1.0, observables={"x": lambda a: a[:, 0]})
    print("obs hook:", po["path_integrals"]["x"].shape, float(po["path_integrals"]["x"].mean()))
    pc, hq = corridor_quadrature()
    print(f"quadrature: P(corridor)={pc:.8f} hinge={hq:.8f}")
