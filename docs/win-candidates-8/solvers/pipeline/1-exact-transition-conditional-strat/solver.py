"""Exact-transition solver with a deep conditional / stratified estimator of the hinge.

State (X, V):
    dX = mu X dt + sigma(t) X dW + X(t-) d(sum (e^{J_i} - 1)),  dV = sigma(t)^2 dt
sigma is piecewise constant on four quarters, sigma_k = 0.1 + 0.5 theta_k, theta_k i.i.d.

State columns:  log-exact GBM step on X, consuming the supplied increments; V integrated
exactly (overlap-weighted sigma^2); the compound-Poisson jump factor exp(S) is applied
once at the end (the X equation is linear, so the factors commute).

Hinge  E[exp(-A/a0) (X(1)-K)^+],  A = (sigma_1^2 + sigma_2^2)/4:
    W integrated out (Black), Poisson count summed, jump marks convolved (tabulated
    G(v), Chebyshev), (theta_3, theta_4) integrated by Gauss-Legendre (Gt(a)), and
    (theta_1, theta_2) sampled by 2-D jittered stratification in R independent replicates.
"""
import math

import numpy as np
from numpy.polynomial import chebyshev as C

# ---- problem constants (problem_spec.json) --------------------------------------------
X0, V0 = 1.0, 0.0
MU = 0.03
SIG_BASE, SIG_SCALE = 0.1, 0.5
QLEN = 0.25
LAM = 0.8
J_SHIFT, J_SCALE = 0.15, 0.65
BETA_A, BETA_B = 2.0, 5.0
KSTRIKE, A0 = 2.1, 0.05

_V_LO, _V_HI = 0.01, 0.36          # support of V(1)
_A_LO, _A_HI = 0.005, 0.18         # support of A and of Q
_NMAX = 16                         # Poisson count truncation (tail ~ 3e-13)
_R_REPL = 16                       # stratification replicates


# ---- vectorised double-precision normal CDF (Hart 1968, West 2005 form) ---------------
def _ndtr(x):
    x = np.asarray(x, dtype=float)
    ax = np.abs(x)
    out = np.empty_like(ax)
    small = ax < 7.07106781186547
    xs = ax[small]
    e = np.exp(-0.5 * xs * xs)
    num = 3.52624965998911e-02 * xs + 0.700383064443688
    num = num * xs + 6.37396220353165
    num = num * xs + 33.912866078383
    num = num * xs + 112.079291497871
    num = num * xs + 221.213596169931
    num = num * xs + 220.206867912376
    den = 8.83883476483184e-02 * xs + 1.75566716318264
    den = den * xs + 16.064177579207
    den = den * xs + 86.7807322029461
    den = den * xs + 296.564248779674
    den = den * xs + 637.333633378831
    den = den * xs + 793.826512519948
    den = den * xs + 440.413735824752
    out[small] = e * num / den
    xl = ax[~small]
    b = xl + 0.65
    b = xl + 4.0 / b
    b = xl + 3.0 / b
    b = xl + 2.0 / b
    b = xl + 1.0 / b
    out[~small] = np.exp(-0.5 * xl * xl) / b / 2.506628274631
    return np.where(x > 0, 1.0 - out, out)


def _black(logF, v):
    """E[(F e^{sqrt(v) Z - v/2} - K)^+] for log-forward logF; v > 0. Broadcasts."""
    sv = np.sqrt(v)
    d1 = (logF - math.log(KSTRIKE) + 0.5 * v) / sv
    return np.exp(logF) * _ndtr(d1) - KSTRIKE * _ndtr(d1 - sv)


# ---- tabulation of G(v) and Gt(a) -------------------------------------------------------
def _beta_pdf(b):
    # Beta(2,5): 30 b (1-b)^4
    return 30.0 * b * (1.0 - b) ** 4


def _G_at_db(v, db):
    """sum_n p_n int Black(e^{mu + 0.15 n + 0.65 b}, K, v) f_n(b) db, on a lattice of step db."""
    L = int(round(1.0 / db))
    b1 = np.arange(L + 1) * db
    w = _beta_pdf(b1) * db
    w /= w.sum()
    nfft = 1
    while nfft < _NMAX * L + 1:
        nfft *= 2
    F = np.fft.rfft(w, nfft)
    v = np.asarray(v, dtype=float)
    out = np.zeros_like(v)
    p = math.exp(-LAM)
    out += p * _black(MU, v)                         # n = 0 (no jump)
    for n in range(1, _NMAX + 1):
        p *= LAM / n
        m = np.fft.irfft(F ** n, nfft)[: n * L + 1]
        keep = m > 1e-19
        idx = np.nonzero(keep)[0]
        mk = m[idx]
        logF = MU + J_SHIFT * n + J_SCALE * (idx * db)
        for lo in range(0, len(idx), 4096):
            sl = slice(lo, lo + 4096)
            out += p * (_black(logF[sl][None, :], v[:, None]) @ mk[sl])
    return out


_TAB = {}


def _tables():
    """Lazy, cached: Chebyshev coefficients of G on [V_LO,V_HI] and of Gt on [A_LO,A_HI]."""
    if _TAB:
        return _TAB
    deg = 80
    c_v, h_v = 0.5 * (_V_HI + _V_LO), 0.5 * (_V_HI - _V_LO)

    def Gfun(x):
        v = c_v + h_v * np.asarray(x)
        return (4.0 * _G_at_db(v, 5e-4) - _G_at_db(v, 1e-3)) / 3.0     # Richardson in db

    cG = C.chebinterpolate(Gfun, deg)

    def G(v):
        return C.chebval((np.asarray(v) - c_v) / h_v, cG)

    # theta-pair for the second half (Q = (s3^2 + s4^2)/4), Gauss-Legendre with the theta density
    def second_half_nodes(nq):
        x, wq = np.polynomial.legendre.leggauss(nq)
        th = 0.5 * (x + 1.0)
        wt = 0.5 * wq * 10.0 * th * (1.0 - th ** 2) ** 4
        s2 = (SIG_BASE + SIG_SCALE * th) ** 2
        Q = 0.25 * (s2[:, None] + s2[None, :])
        return Q.ravel(), (wt[:, None] * wt[None, :]).ravel()

    c_a, h_a = 0.5 * (_A_HI + _A_LO), 0.5 * (_A_HI - _A_LO)

    def make_Gt(nq):
        Q, W = second_half_nodes(nq)

        def Gtfun(x):
            a = c_a + h_a * np.asarray(x)
            return (G(a[:, None] + Q[None, :]) * W[None, :]).sum(axis=1)
        return C.chebinterpolate(Gtfun, deg)

    _TAB["cG"], _TAB["cGt"] = cG, make_Gt(48)
    _TAB["cGt_check"] = make_Gt(64)
    _TAB["c_v"], _TAB["h_v"], _TAB["c_a"], _TAB["h_a"] = c_v, h_v, c_a, h_a
    return _TAB


def _Gt(a):
    t = _tables()
    return C.chebval((np.asarray(a) - t["c_a"]) / t["h_a"], t["cGt"])


def _hinge_of_theta12(th1, th2):
    A = 0.25 * ((SIG_BASE + SIG_SCALE * th1) ** 2 + (SIG_BASE + SIG_SCALE * th2) ** 2)
    return np.exp(-A / A0) * _Gt(A), A


def _theta_from_u(u):
    return np.sqrt(1.0 - (1.0 - u) ** 0.2)


# ---- the solver -------------------------------------------------------------------------
def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    P = int(num_paths)
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
    else:
        if dW.ndim == 3:
            dW = dW[:, :, 0]
        Nt = dW.shape[1]
        dt = T / Nt
    rng = np.random.default_rng(seed)

    # ---- everything that is not a Brownian increment, drawn first and dt-independently ----
    R = _R_REPL
    if P < 4 * R:
        R = max(2, P // 4)
    m = int(math.isqrt(max(P // R, 1)))
    ntrat = R * m * m
    stratified = (P >= 8) and ntrat <= P and m >= 1
    if stratified:
        U1 = rng.random((R, m, m))
        U2 = rng.random((R, m, m))
        grid = np.arange(m)
        u1 = (grid[None, :, None] + U1) / m
        u2 = (grid[None, None, :] + U2) / m
        t1s, t2s = _theta_from_u(u1), _theta_from_u(u2)
        hs, _ = _hinge_of_theta12(t1s, t2s)
        rep_means = hs.reshape(R, -1).mean(axis=1)
        hinge = float(rep_means.mean())
        hinge_se = float(rep_means.std(ddof=1) / math.sqrt(R))
        nrest = P - ntrat
        ur = rng.random((nrest, 2))
        perm = rng.permutation(ntrat)                 # path order carries no stratum structure
        th1 = np.concatenate([t1s.ravel()[perm], _theta_from_u(ur[:, 0])])
        th2 = np.concatenate([t2s.ravel()[perm], _theta_from_u(ur[:, 1])])
    else:
        u12 = rng.random((P, 2))
        th1, th2 = _theta_from_u(u12[:, 0]), _theta_from_u(u12[:, 1])
        hh, _ = _hinge_of_theta12(th1, th2)
        hinge = float(hh.mean())
        hinge_se = float(hh.std(ddof=1) / math.sqrt(P)) if P > 1 else float("nan")
    u34 = rng.random((P, 2))
    th3, th4 = _theta_from_u(u34[:, 0]), _theta_from_u(u34[:, 1])
    theta = np.stack([th1, th2, th3, th4], axis=1)
    sig2 = (SIG_BASE + SIG_SCALE * theta) ** 2                     # (P, 4)

    Ncnt = rng.poisson(LAM * T, P)
    nm = max(1, int(Ncnt.max()))
    Bm = rng.beta(BETA_A, BETA_B, (P, nm))
    mask = np.arange(nm)[None, :] < Ncnt[:, None]
    Jm = (J_SHIFT + J_SCALE * Bm) * mask                           # (P, nm), zero past N
    S = Jm.sum(axis=1)
    if observables:
        # own stream: asking for observables must not shift the Brownian draws that follow
        tj = T * np.random.default_rng([seed, 1]).random((P, nm))   # jump times, dt-independent
        jstep = np.minimum((tj / dt).astype(np.int64), Nt - 1)

    # ---- quarter overlaps of each outer step -----------------------------------------------
    edges = np.arange(5) * QLEN
    tn = np.arange(Nt + 1) * dt
    lo = np.maximum(tn[:-1, None], edges[None, :-1])
    upper = np.append(edges[1:-1], np.inf)                         # last quarter closed at T
    hi = np.minimum(tn[1:, None], upper[None, :])
    ov = np.maximum(hi - lo, 0.0)                                  # (Nt, 4)

    lx = np.full(P, math.log(X0))
    V = np.full(P, V0)
    acc = {k: np.zeros(P) for k in (observables or {})}
    state = np.stack([np.exp(lx), V], axis=1) if observables else None
    sqdt = math.sqrt(dt)
    for n in range(Nt):
        vs = sig2 @ ov[n]                                          # int sigma^2 over the step
        dWn = dW[:, n] if dW is not None else sqdt * rng.standard_normal(P)
        lx += MU * dt - 0.5 * vs + np.sqrt(vs / dt) * dWn
        V += vs
        if observables:
            lx += (Jm * (jstep == n)).sum(axis=1)
            prev = state
            state = np.stack([np.exp(lx), V], axis=1)
            for k, phi in observables.items():
                acc[k] += 0.5 * (phi(prev) + phi(state)) * dt
    if observables:
        X = state[:, 0]
    else:
        X = np.exp(lx + S)

    term = np.stack([X, V], axis=1)
    plain = np.exp(-0.25 * (sig2[:, 0] + sig2[:, 1]) / A0) * np.maximum(X - KSTRIKE, 0.0)
    out = {
        "terminal_paths": term,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "num_paths": P,
        "dt": dt,
        "T": T,
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "diagnostics": {"hinge_plain": float(plain.mean()),
                        "hinge_plain_se": float(plain.std(ddof=1) / math.sqrt(P)),
                        "stratified": bool(stratified)},
    }
    if observables:
        out["path_integrals"] = acc
    return out


def _quadrature_hinge(nq=64):
    """Deterministic 2-D Gauss-Legendre of exp(-A/a0) Gt(A): diagnostic only, never returned."""
    x, wq = np.polynomial.legendre.leggauss(nq)
    th = 0.5 * (x + 1.0)
    wt = 0.5 * wq * 10.0 * th * (1.0 - th ** 2) ** 4
    t1, t2 = np.meshgrid(th, th, indexing="ij")
    h, _ = _hinge_of_theta12(t1, t2)
    return float((wt[:, None] * wt[None, :] * h).sum())


if __name__ == "__main__":
    import time

    t0 = time.time()
    _tables()
    print(f"tabulation: {time.time() - t0:.1f} s")
    xs = np.random.default_rng(1).normal(scale=4.0, size=100000)
    err = np.max(np.abs(_ndtr(xs) - 0.5 * np.array([1 + math.erf(x / math.sqrt(2)) for x in xs])))
    print(f"Phi max abs err vs math.erf: {err:.2e}")
    t = _tables()
    a = np.linspace(_A_LO, _A_HI, 7)
    print("Gt 48 vs 64 GL nodes, max rel diff:",
          float(np.max(np.abs(C.chebval((a - t['c_a']) / t['h_a'], t['cGt'])
                              / C.chebval((a - t['c_a']) / t['h_a'], t['cGt_check']) - 1))))
    print(f"deterministic quadrature hinge (diagnostic): {_quadrature_hinge():.10f}")

    for P in (400000, 100000):
        t0 = time.time()
        r = solve_sde(num_paths=P, dt=0.01, T=1.0, seed=42)
        Xp, Vp = r["terminal_paths"][:, 0], r["terminal_paths"][:, 1]
        print(f"--- P={P}  ({time.time() - t0:.1f} s)")
        print(f"Empirical mean:     {r['empirical_mean']}   (exact 1.4266416015, 0.0886075036)")
        print(f"Empirical variance: {r['empirical_variance']}   (exact 0.5506384235, 6.815304e-4)")
        print(f"hinge = {r['functionals']['hinge']:.10f}  se = {r['functional_se']['hinge']:.3e}  "
              f"plain = {r['diagnostics']['hinge_plain']:.6f} +- {r['diagnostics']['hinge_plain_se']:.1e}")
        print("V range:", Vp.min(), Vp.max())
        print("mean(logX+V/2) =", np.mean(np.log(Xp) + 0.5 * Vp), "(0.298571)")
        print("mean(X^2 e^-V) =", np.mean(Xp ** 2 * np.exp(-Vp)), "(2.365859)")
        print("martingale coupling:", np.mean((np.log(Xp) + 0.5 * Vp) * (Vp - 0.08860750360750361)), "(0)")

    # hooks
    dWt = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((2000, 100))
    r1 = solve_sde(2000, 0.01, 1.0, dW=dWt)
    print("dW hook dt:", r1["dt"], " same-dW rerun identical:",
          bool(np.array_equal(r1["terminal_paths"], solve_sde(2000, 0.01, 1.0, dW=dWt)["terminal_paths"])))
    d2 = solve_sde(2000, 0.02, 1.0, dW=dWt.reshape(2000, 50, 2).sum(axis=2))
    print("CRN coarse-vs-fine max |dX|, |dV|:",
          float(np.max(np.abs(d2["terminal_paths"] - r1["terminal_paths"]), axis=0)[0]),
          float(np.max(np.abs(d2["terminal_paths"] - r1["terminal_paths"]), axis=0)[1]))
    r3 = solve_sde(2000, 0.01, 1.0, observables={"x": lambda s: s[:, 0]})
    r4 = solve_sde(2000, 0.01, 1.0)
    print("obs hook:", r3["path_integrals"]["x"].shape,
          " terminal matches no-observable run:", float(np.max(np.abs(r3["terminal_paths"] - r4["terminal_paths"]))))
