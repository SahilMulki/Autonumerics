"""Plan 2: Milstein on X (4 fixed substeps per graded step), exact shock draws for C,
and a hinge estimator that integrates Z_4 out in closed form, sums the Z_1/Z_2 lattice
exactly (via a piecewise tensor-Chebyshev table of H(G, R)) and applies a tensor
Hermite x Legendre control variate in (W(1), R) with exact moments.

State is (log X, C).  log X(1) = G + C(1) where G is the discretised continuous log-path.
"""
import math
import sys
import time
from fractions import Fraction

import numpy as np

# ----------------------------------------------------------------------------- parameters
MU, SIGMA = 0.03, 0.20
A_AMP = (0.25, 0.50, 2.40, 1.05, 0.49)
LAM = 2.6
K_STRIKE, CSTAR = 1.15, 1.20
T_SHOCK = (0.2, 0.4, 0.6, 0.8, 1.0)
_W1 = 3 + (np.arange(24) ** 3 % 29)                     # Z_1 integer weights
_P1 = _W1 / _W1.sum()

M_SUB = 4                     # fixed internal substeps per graded step (h = dt / M_SUB)
CV_DEG_W, CV_DEG_R = 8, 10    # tensor control variate degrees (He_i(W) x P_j(R))
R_MAX = 3 * A_AMP[2] + A_AMP[4]                         # support of R = a3 Z3 + a5 U4

# log-MGF normalisers kappa_k = log E exp(a_k Z_k)
_KAPPA = (
    math.log(float(np.sum(_W1 * np.exp(A_AMP[0] * np.arange(24))) / _W1.sum())),
    LAM * (math.exp(A_AMP[1]) - 1.0),
    3.0 * math.log((math.exp(A_AMP[2]) - 1.0) / A_AMP[2]),
    A_AMP[3] ** 2 / 2.0,
    math.log((math.exp(A_AMP[4]) - 1.0) / A_AMP[4]),
)
K_TOT = float(sum(_KAPPA))
G_KINK = math.log(K_STRIKE) - CSTAR      # H(G, R) has a C^1 kink in G exactly here, for every atom

_erfc = np.frompyfunc(math.erfc, 1, 1)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _ncdf(x):
    """Standard normal CDF, exact via erfc (no scipy)."""
    x = np.asarray(x, dtype=float)
    return 0.5 * _erfc(-x * _INV_SQRT2).astype(float)


# ----------------------------------------------------------------------------- lattice and H
def _lattice():
    """Atoms of a_1 Z_1 + a_2 Z_2 = 0.25 n, n = Z_1 + 2 Z_2, with weights p_n.
    Poisson truncated at 80 (pmf via lgamma); atoms are pruned against their *payoff* weight
    p_n exp(0.25 n), not against p_n."""
    zmax = 80
    pois = np.array([math.exp(-LAM + z * math.log(LAM) - math.lgamma(z + 1.0))
                     for z in range(zmax + 1)])
    p = np.zeros(24 + 2 * zmax)
    for z in range(zmax + 1):
        p[2 * z:2 * z + 24] += pois[z] * _P1
    n = np.arange(p.size)
    w = p * np.exp(0.25 * n)
    keep = w > 1e-17 * w.max()
    return n[keep].astype(float), p[keep]


_ATOM_N, _ATOM_P = _lattice()


def _h2(G, A):
    """E_{Z4}[ 1{C >= cstar} (X - K)^+ ] given G and A (C = A + a4 Z4); A includes -kappa_4."""
    a4 = A_AMP[3]
    zlo = np.maximum((CSTAR - A) / a4, (math.log(K_STRIKE) - G - A) / a4)
    return (np.exp(G + A + 0.5 * a4 * a4) * _ncdf(a4 - zlo)
            - K_STRIKE * _ncdf(-zlo))


def _direct_H(G, R, chunk=2000):
    """Direct lattice sum, used for validation and for the (vanishingly rare) out-of-table paths."""
    G = np.atleast_1d(np.asarray(G, dtype=float))
    R = np.atleast_1d(np.asarray(R, dtype=float))
    out = np.empty(G.size)
    off = 0.25 * _ATOM_N - K_TOT
    for s in range(0, G.size, chunk):
        g = G[s:s + chunk, None]
        r = R[s:s + chunk, None]
        out[s:s + chunk] = (_h2(g, off[None, :] + r) * _ATOM_P[None, :]).sum(axis=1)
    return out


def _cheb_coef_matrix(n):
    j = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = (2.0 / n) * np.cos(np.pi * j * (i + 0.5) / n)
    c[0, :] *= 0.5
    return c


def _build_piece(lo, hi, nG, nR):
    xg = np.cos(np.pi * (np.arange(nG) + 0.5) / nG)
    xr = np.cos(np.pi * (np.arange(nR) + 0.5) / nR)
    g = 0.5 * (lo + hi) + 0.5 * (hi - lo) * xg
    r = 0.5 * R_MAX * (xr + 1.0)
    off = 0.25 * _ATOM_N - K_TOT
    F = np.empty((nG, nR))
    for i in range(nG):
        F[i] = (_h2(g[i], off[None, :] + r[:, None]) * _ATOM_P[None, :]).sum(axis=1)
    coef = _cheb_coef_matrix(nG) @ F @ _cheb_coef_matrix(nR).T      # [j (G), l (R)]
    mag = np.abs(coef).max(axis=0)
    last = np.nonzero(mag > 1e-17 * np.abs(coef).max())[0].max() + 1
    return {"lo": lo, "hi": hi, "coefT": np.ascontiguousarray(coef[:, :last].T)}


_TABLE = None


def _table():
    """H(G, R) on two tensor Chebyshev pieces split at the kink G* = log K - cstar (H is analytic
    on each piece, so the tensor interpolation converges spectrally; across the kink it would not).
    Built once per process, lazily, and shared by every call."""
    global _TABLE
    if _TABLE is None:
        g_lo = MU - 0.5 * SIGMA ** 2 - 9.0 * SIGMA - 0.05
        g_hi = MU - 0.5 * SIGMA ** 2 + 9.0 * SIGMA + 0.05
        _TABLE = [_build_piece(g_lo, G_KINK, 48, 257), _build_piece(G_KINK, g_hi, 48, 257)]
    return _TABLE


def _eval_piece(piece, g, r):
    """Tensor-Chebyshev evaluation: contract the G basis by matmul, then Clenshaw in R."""
    nG = piece["coefT"].shape[1]
    x = (2.0 * g - (piece["lo"] + piece["hi"])) / (piece["hi"] - piece["lo"])
    x = np.clip(x, -1.0, 1.0)
    TG = np.empty((nG, x.size))
    TG[0] = 1.0
    if nG > 1:
        TG[1] = x
    for j in range(2, nG):
        TG[j] = 2.0 * x * TG[j - 1] - TG[j - 2]
    U = piece["coefT"] @ TG                                   # (nRused, chunk)
    y = np.clip(2.0 * r / R_MAX - 1.0, -1.0, 1.0)
    b1 = np.zeros_like(y)
    b2 = np.zeros_like(y)
    for k in range(U.shape[0] - 1, 0, -1):
        b1, b2 = U[k] + 2.0 * y * b1 - b2, b1
    return U[0] + y * b1 - b2


def _H_table(G, R, chunk=40000):
    """H(G, R) per path from the table; direct lattice sum for paths outside its G range."""
    pieces = _table()
    out = np.empty(G.size)
    lo, hi = pieces[0]["lo"], pieces[1]["hi"]
    for s in range(0, G.size, chunk):
        g = G[s:s + chunk]
        r = R[s:s + chunk]
        o = np.empty(g.size)
        inside = (g >= lo) & (g <= hi)
        low = inside & (g < G_KINK)
        up = inside & (g >= G_KINK)
        if low.any():
            o[low] = _eval_piece(pieces[0], g[low], r[low])
        if up.any():
            o[up] = _eval_piece(pieces[1], g[up], r[up])
        if not inside.all():
            o[~inside] = _direct_H(g[~inside], r[~inside])
        out[s:s + chunk] = o
    return out


# ----------------------------------------------------------------------------- control variate
def _legendre_exact_means(deg):
    """E[P_j(R)] for the shifted Legendre basis on x = 2R/R_MAX - 1, computed exactly with
    Fractions from E[R^k] (R is a sum of independent a_3 U_1, a_3 U_2, a_3 U_3, a_5 U_4)."""
    a3, a5 = Fraction(12, 5), Fraction(49, 100)
    rmax = 3 * a3 + a5

    def mom_of(c, kmax):                                       # E[(cU)^k] = c^k/(k+1)
        return [c ** k / (k + 1) for k in range(kmax + 1)]

    kmax = deg
    mom = [Fraction(1)] + [Fraction(0)] * kmax
    for c in (a3, a3, a3, a5):
        m2 = mom_of(c, kmax)
        new = []
        for k in range(kmax + 1):
            new.append(sum(math.comb(k, i) * mom[i] * m2[k - i] for i in range(k + 1)))
        mom = new
    # Legendre polynomials in x as coefficient lists, then substitute x = (2/rmax) R - 1
    P = [[Fraction(1)], [Fraction(0), Fraction(1)]]
    for k in range(1, deg):
        a = [Fraction(0)] + [(2 * k + 1) * c for c in P[k]]      # (2k+1) x P_k
        b = P[k - 1] + [Fraction(0)] * (len(a) - len(P[k - 1]))
        P.append([(ai - k * bi) / (k + 1) for ai, bi in zip(a, b)])
    s, o = 2 / rmax, Fraction(-1)
    means = []
    for j in range(deg + 1):
        poly = [Fraction(0)]                                     # polynomial in R
        for ck in reversed(P[j]):                                # Horner in x = s R + o
            new = [Fraction(0)] * (len(poly) + 1)
            for i, v in enumerate(poly):
                new[i + 1] += v * s
                new[i] += v * o
            new[0] += ck
            poly = new
        means.append(float(sum(v * mom[i] for i, v in enumerate(poly) if i <= kmax)))
    return means


def _cv_columns(Wn, R, dw_deg, dr_deg, pmeans):
    """Columns He_i(Wn) P_j(R) - E[...] for 0<=i<=dw_deg, 0<=j<=dr_deg, (i,j) != (0,0)."""
    He = [np.ones_like(Wn), Wn]
    for k in range(1, dw_deg):
        He.append(Wn * He[k] - k * He[k - 1])
    x = np.clip(2.0 * R / R_MAX - 1.0, -1.0, 1.0)
    Pl = [np.ones_like(x), x]
    for k in range(1, dr_deg):
        Pl.append(((2 * k + 1) * x * Pl[k] - k * Pl[k - 1]) / (k + 1))
    cols = []
    for i in range(dw_deg + 1):
        for j in range(dr_deg + 1):
            if i == 0 and j == 0:
                continue
            c = He[i] * Pl[j]
            if i == 0:
                c = c - pmeans[j]
            cols.append(c)
    return np.column_stack(cols)


def _cv_estimate(Y, Wn, R, dw_deg, dr_deg, chunk=100000):
    """Regression control variate.  Returns (estimate, standard error, naive mean, naive se)."""
    N = Y.size
    pmeans = _legendre_exact_means(max(dr_deg, 1))
    if dw_deg == 0 and dr_deg == 0:
        return float(Y.mean()), float(Y.std(ddof=1) / math.sqrt(N)), float(Y.mean()), \
            float(Y.std(ddof=1) / math.sqrt(N))
    y0 = float(Y.mean())
    p = (dw_deg + 1) * (dr_deg + 1) - 1
    gram = np.zeros((p + 1, p + 1))
    rhs = np.zeros(p + 1)
    for s in range(0, N, chunk):
        X = np.column_stack([np.ones(min(chunk, N - s)),
                             _cv_columns(Wn[s:s + chunk], R[s:s + chunk], dw_deg, dr_deg, pmeans)])
        gram += X.T @ X
        rhs += X.T @ (Y[s:s + chunk] - y0)
    d = np.sqrt(np.diag(gram))
    beta = np.linalg.lstsq(gram / np.outer(d, d), rhs / d, rcond=1e-14)[0] / d
    adj = np.empty(N)
    for s in range(0, N, chunk):
        C = _cv_columns(Wn[s:s + chunk], R[s:s + chunk], dw_deg, dr_deg, pmeans)
        adj[s:s + chunk] = Y[s:s + chunk] - C @ beta[1:]
    return (float(adj.mean()), float(adj.std(ddof=1) / math.sqrt(N)),
            float(Y.mean()), float(Y.std(ddof=1) / math.sqrt(N)))


# ----------------------------------------------------------------------------- the solver
def _draw_shocks(rng, N):
    """Z_1..Z_5 in the fixed order, independent of dt, M and of whether dW is supplied."""
    cum = np.cumsum(_W1) / _W1.sum()
    z1 = np.minimum(np.searchsorted(cum, rng.random(N), side="right"), 23).astype(float)
    z2 = rng.poisson(LAM, N).astype(float)
    U = rng.random((N, 3))
    z3 = U.sum(axis=1)
    z4 = rng.standard_normal(N)
    z5 = rng.random(N)
    return z1, z2, z3, z4, z5


def _solve_core(num_paths, dt, T, seed, dW, observables, M, dw_deg, dr_deg):
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        N = num_paths
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        N = dW.shape[0]
    h = dt / M
    sh = math.sqrt(h)
    s1, s2 = SIGMA, SIGMA ** 2
    rng = np.random.default_rng(seed)

    # --- shocks first (fixed order), then the Brownian / bridge normals
    Z = _draw_shocks(rng, N)
    logY = [A_AMP[k] * Z[k] - _KAPPA[k] for k in range(5)]
    C_final = logY[0] + logY[1] + logY[2] + logY[3] + logY[4]
    R = A_AMP[2] * Z[2] + A_AMP[4] * Z[4]
    # outer step after which shock k lands: first n with (n+1) dt >= t_k - 1e-12
    land = [min(Nt - 1, max(0, math.ceil((t - 1e-12) / dt) - 1)) for t in T_SHOCK]

    acc = {k: np.zeros(N) for k in (observables or {})}
    G = np.zeros(N)                         # sum of log Milstein factors = log X - C
    W1 = np.zeros(N)
    c1 = 1.0 + MU * h - 0.5 * s2 * h
    buf = np.empty(N)
    tmp = np.empty(N)
    C_cur = np.zeros(N) if observables else None
    if observables:
        prev = np.column_stack((G + C_cur, C_cur))

    for n in range(Nt):
        if dW is None:
            for _ in range(M):
                rng.standard_normal(N, out=buf)
                buf *= sh
                W1 += buf
                np.multiply(buf, 0.5 * s2, out=tmp)
                tmp += s1
                tmp *= buf
                tmp += c1
                np.log(tmp, out=tmp)
                G += tmp
        else:
            Zs = sh * rng.standard_normal((N, M))
            sub = np.ascontiguousarray(
                (Zs - Zs.mean(axis=1, keepdims=True) + dW[:, n:n + 1] / M).T)
            for m in range(M):
                buf[:] = sub[m]
                np.multiply(buf, 0.5 * s2, out=tmp)
                tmp += s1
                tmp *= buf
                tmp += c1
                np.log(tmp, out=tmp)
                G += tmp
        if observables:
            for k in range(5):
                if land[k] == n:
                    C_cur += logY[k]
            cur = np.column_stack((G + C_cur, C_cur))
            for name, phi in observables.items():
                acc[name] += 0.5 * (phi(prev) + phi(cur)) * dt
            prev = cur
    if dW is not None:
        W1 = dW.sum(axis=1)

    term = np.column_stack((G + C_final, C_final))
    out = {
        "terminal_paths": term,
        "empirical_mean": [float(v) for v in term.mean(axis=0)],
        "empirical_variance": [float(v) for v in term.var(axis=0, ddof=1)],
        "num_paths": int(N),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc

    # --- hinge: Z_4 integrated out, Z_1/Z_2 lattice summed exactly, tensor control variate
    Y = _H_table(G, R)
    est, se, naive, naive_se = _cv_estimate(Y, W1 / math.sqrt(T), R, dw_deg, dr_deg)
    out["functionals"] = {"hinge": est}
    out["functional_se"] = {"hinge": se}
    out["_hinge_parts"] = {"G": G, "R": R, "W1": W1, "Y": Y, "naive_H": naive, "naive_H_se": naive_se}
    return out


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    out = _solve_core(num_paths, dt, T, seed, dW, observables, M_SUB, CV_DEG_W, CV_DEG_R)
    out.pop("_hinge_parts")
    return out


# ----------------------------------------------------------------------------- self-checks
_EXACT = {"mean": (-2.693811548621, -2.703811548621), "var": (5.724021445719, 5.684021445719)}


def _report(tag, r):
    m, v = r["empirical_mean"], r["empirical_variance"]
    print(f"[{tag}] mean = {m}  var = {v}")
    print(f"    rel err mean = {[abs(m[i] / _EXACT['mean'][i] - 1) for i in range(2)]}"
          f"  var = {[abs(v[i] / _EXACT['var'][i] - 1) for i in range(2)]}")
    print(f"    hinge = {r['functionals']['hinge']:.9f}  se = {r['functional_se']['hinge']:.3e}"
          f"  (rel se {r['functional_se']['hinge'] / r['functionals']['hinge']:.2e})")


if __name__ == "__main__":
    t0 = time.time()
    r1 = solve_sde(num_paths=1_000_000, dt=0.01, T=1.0, seed=42)
    print(f"graded 1e6: {time.time() - t0:.1f}s")
    _report("1e6", r1)
    t0 = time.time()
    r2 = solve_sde(num_paths=250_000, dt=0.01, T=1.0, seed=42)
    print(f"graded 250k: {time.time() - t0:.1f}s")
    _report("250k", r2)
    h1, h2 = r1["functionals"]["hinge"], r2["functionals"]["hinge"]
    s1_, s2_ = r1["functional_se"]["hinge"], r2["functional_se"]["hinge"]
    print(f"two-count: |diff| = {abs(h1 - h2):.3e}  rel = {abs(h1 - h2) / h1:.3e}  "
          f"z = {abs(h1 - h2) / math.hypot(s1_, s2_):.2f}")

    # hooks
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((2000, 100))
    rd = solve_sde(2000, 0.01, 1.0, dW=dW)
    print("dW hook: dt =", rd["dt"], " terminal shape", rd["terminal_paths"].shape)
    ro = solve_sde(2000, 0.01, 1.0, observables={"g": lambda a: a[:, 0] - a[:, 1]})
    print("obs hook:", ro["path_integrals"]["g"].shape, " E int(logX - C) =",
          float(ro["path_integrals"]["g"].mean()), "(expect ~ 0.01)")

    if "--checks" in sys.argv:
        # table vs direct lattice sum, and CV rungs on the graded 1e6 run
        rng = np.random.default_rng(7)
        Gs = MU - 0.5 * SIGMA ** 2 + SIGMA * rng.standard_normal(10000)
        Rs = A_AMP[2] * rng.random((10000, 3)).sum(axis=1) + A_AMP[4] * rng.random(10000)
        dirct = _direct_H(Gs, Rs)
        tab = _H_table(Gs, Rs)
        print("table vs direct: max abs err", np.abs(tab - dirct).max(),
              " max rel err", np.max(np.abs(tab - dirct) / np.maximum(dirct, 1e-3 * dirct.mean())),
              " mean H", dirct.mean(), " atoms", _ATOM_N.size)
        # Z4-integrated-only and naive checks against terminal_paths
        rr = _solve_core(1_000_000, 0.01, 1.0, 42, None, None, M_SUB, 4, 6)
        parts = rr["_hinge_parts"]
        term = rr["terminal_paths"]
        crude = np.where(term[:, 1] >= CSTAR, np.maximum(np.exp(term[:, 0]) - K_STRIKE, 0.0), 0.0)
        print(f"crude MC hinge {crude.mean():.6f} +- {crude.std(ddof=1) / 1000:.6f};"
              f" trigger frac {np.mean(term[:, 1] >= CSTAR):.4f}")
        print(f"H only (no CV) {parts['naive_H']:.6f} +- {parts['naive_H_se']:.6f}")
        Y, Wn, Rr = parts["Y"], parts["W1"], parts["R"]
        for dwd, drd in [(0, 2), (2, 2), (4, 4), (4, 6), (6, 8), (8, 10)]:
            e, s, _, _ = _cv_estimate(Y, Wn, Rr, dwd, drd)
            print(f"  CV (W^{dwd}, R^{drd}): {e:.9f}  se {s:.3e}  rel {s / e:.2e}")

    if "--confirm" in sys.argv:
        for M in (4, 8, 16):
            t0 = time.time()
            rm = _solve_core(1_000_000, 0.01, 1.0, 42, None, None, M, CV_DEG_W, CV_DEG_R)
            print(f"M = {M}: {time.time() - t0:.1f}s")
            _report(f"M={M}", rm)
