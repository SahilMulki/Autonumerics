"""Exact-transition GBM + five-shock cascade, with a fully conditioned hinge estimator.

State is carried in the graded coordinates (log X, C).  The continuous leg is stepped with its
exact lognormal transition; C is drawn from its exact shock law.  The hinge

    E[ 1{C >= cstar} (X(1) - K)^+ ]

is estimated by integrating out W, Z_4 and the Z_1/Z_2 lattice in closed form / deterministic
quadrature, leaving a smooth function G(R) of R = a_3 Z_3 + a_5 U_4 which is averaged over the
simulated R_i under an exact-moment orthogonal-polynomial control variate.
"""
import math
from fractions import Fraction

import numpy as np

# ----------------------------------------------------------------------------- parameters
MU, SIGMA = 0.03, 0.2
A1, A2, A3, A4, A5 = 0.25, 0.5, 2.4, 1.05, 0.49
LAM = 2.6
KSTRIKE, CSTAR = 1.15, 1.2
T_SHOCK = (0.2, 0.4, 0.6, 0.8, 1.0)
W1 = 3.0 + (np.arange(24) ** 3 % 29)           # integer weights of Z_1
P1 = W1 / W1.sum()
CUM1 = np.cumsum(P1)
CUM1[-1] = 1.0

KAPPA = (
    math.log(float(np.sum(P1 * np.exp(A1 * np.arange(24))))),
    LAM * (math.exp(A2) - 1.0),
    3.0 * math.log((math.exp(A3) - 1.0) / A3),
    0.5 * A4 * A4,
    math.log((math.exp(A5) - 1.0) / A5),
)
K_TOT = float(sum(KAPPA))
RMAX = 3.0 * A3 + A5
CV_DEGREE = 8

_TABLE_CACHE = {}


# ----------------------------------------------------------------------------- hinge machinery
def _phi_cdf(x):
    """Standard normal CDF, vectorised, exact to machine precision (math.erfc)."""
    x = np.asarray(x, dtype=float)
    f = np.frompyfunc(math.erfc, 1, 1)
    return 0.5 * f(-x / math.sqrt(2.0)).astype(float)


def _lattice():
    """pmf p_n of n = Z_1 + 2 Z_2, kept where the PAYOFF weight p_n e^{0.25 n} is non-negligible."""
    zmax = 80
    lp2 = np.array([-LAM + z * math.log(LAM) - math.lgamma(z + 1) for z in range(zmax + 1)])
    p2 = np.exp(lp2)
    p = np.zeros(23 + 2 * zmax + 1)
    for z2 in range(zmax + 1):
        p[2 * z2: 2 * z2 + 24] += p2[z2] * P1
    n = np.arange(p.size)
    w = p * np.exp(A1 * n)
    keep = w >= 1e-18 * w.max()
    return n[keep], p[keep]


def _gl(nodes_per_panel, lo, hi, width):
    npan = max(1, int(math.ceil((hi - lo) / width)))
    x, w = np.polynomial.legendre.leggauss(nodes_per_panel)
    edges = np.linspace(lo, hi, npan + 1)
    half = 0.5 * (edges[1:] - edges[:-1])
    mid = 0.5 * (edges[1:] + edges[:-1])
    u = (mid[:, None] + half[:, None] * x[None, :]).ravel()
    wt = (half[:, None] * w[None, :]).ravel()
    return u, wt


def _G_direct(R, n_atoms, p_atoms, nodes_per_panel=12, width=0.5):
    """G(R) = sum_n p_n h(0.25 n + R - K_tot), with
    h(A) = int_{cstar}^inf BlackCall(e^{mu+u}) N(u; A, a4^2) du   (u = A + a4 z)."""
    R = np.atleast_1d(np.asarray(R, dtype=float))
    u_hi = RMAX + A1 * n_atoms.max() - K_TOT + A4 * A4 + 9.0 * A4
    u, wt = _gl(nodes_per_panel, CSTAR, u_hi, width)
    F = np.exp(MU + u)
    d1 = (np.log(F / KSTRIKE) + 0.5 * SIGMA ** 2) / SIGMA
    B = F * _phi_cdf(d1) - KSTRIKE * _phi_cdf(d1 - SIGMA)
    bw = B * wt / (A4 * math.sqrt(2.0 * math.pi))
    out = np.empty(R.size)
    for i, r in enumerate(R):
        A = A1 * n_atoms + r - K_TOT                                   # atoms
        dens = np.exp(-0.5 * ((u[None, :] - A[:, None]) / A4) ** 2)    # (atoms, nodes)
        out[i] = float(p_atoms @ (dens @ bw))
    return out


def _table():
    """Chebyshev representation of G on [0, RMAX], built once per process."""
    if "coef" in _TABLE_CACHE:
        return _TABLE_CACHE["coef"]
    n_atoms, p_atoms = _lattice()
    M = 257
    x = np.cos(np.pi * (np.arange(M) + 0.5) / M)
    R = 0.5 * (x + 1.0) * RMAX
    y = _G_direct(R, n_atoms, p_atoms)
    coef = np.polynomial.chebyshev.chebfit(x, y, 200)
    keep = np.nonzero(np.abs(coef) > 1e-15)[0]
    coef = coef[: keep.max() + 1] if keep.size else coef[:1]
    _TABLE_CACHE["coef"] = coef
    return coef


def _cheb_poly_moments(deg):
    """Exact E[T_j(s)], s = 2R/RMAX - 1, j = 0..deg, via Fraction arithmetic."""
    a3, a5, rmax = Fraction(12, 5), Fraction(49, 100), Fraction(769, 100)
    kmax = deg

    def unif_moments(c):
        return [c ** k / (k + 1) for k in range(kmax + 1)]

    def convolve(m1, m2):
        out = []
        for k in range(kmax + 1):
            s = Fraction(0)
            for j in range(k + 1):
                s += math.comb(k, j) * m1[j] * m2[k - j]
            out.append(s)
        return out

    m = unif_moments(a3)
    for _ in range(2):
        m = convolve(m, unif_moments(a3))
    m = convolve(m, unif_moments(a5))                    # E[R^k]
    # monomial coefficients (in s) of T_j, then s = (2/rmax) R - 1
    Tm = [[Fraction(1)], [Fraction(0), Fraction(1)]]
    for j in range(2, deg + 1):
        prev, prev2 = Tm[j - 1], Tm[j - 2]
        cur = [Fraction(0)] * (j + 1)
        for k, c in enumerate(prev):
            cur[k + 1] += 2 * c
        for k, c in enumerate(prev2):
            cur[k] -= c
        Tm.append(cur)
    # E[s^k] with s = a R + b
    a, b = 2 / rmax, Fraction(-1)
    Es = []
    for k in range(deg + 1):
        s = Fraction(0)
        for j in range(k + 1):
            s += math.comb(k, j) * a ** j * m[j] * b ** (k - j)
        Es.append(s)
    return [float(sum(c * Es[k] for k, c in enumerate(Tm[j]))) for j in range(deg + 1)]


def _hinge_estimate(R, degree=CV_DEGREE):
    """Control-variate estimate of E[G(R)] from the simulated R_i; returns (estimate, se)."""
    coef = _table()
    s = 2.0 * R / RMAX - 1.0
    y = np.polynomial.chebyshev.chebval(s, coef)
    N = y.size
    if degree <= 0:
        return float(y.mean()), float(y.std(ddof=1) / math.sqrt(N))
    ET = _cheb_poly_moments(degree)
    V = np.empty((N, degree))
    V[:, 0] = s
    if degree > 1:
        V[:, 1] = 2.0 * s * s - 1.0
    for j in range(2, degree):
        V[:, j] = 2.0 * s * V[:, j - 1] - V[:, j - 2]
    V -= np.asarray(ET[1:])[None, :]                     # centred: exact zero mean
    vbar = V.mean(axis=0)
    Vc = V - vbar
    beta, *_ = np.linalg.lstsq(Vc, y - y.mean(), rcond=None)
    adj = y - V @ beta
    return float(adj.mean()), float(adj.std(ddof=1) / math.sqrt(N))


# ----------------------------------------------------------------------------- the solver
def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        N = num_paths
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        N = dW.shape[0]
    rng = np.random.default_rng(seed)

    # shocks first, fixed order, independent of dt and of dW
    Z1 = np.minimum(np.searchsorted(CUM1, rng.random(N), side="right"), 23).astype(float)
    Z2 = rng.poisson(LAM, N).astype(float)
    U = rng.random((N, 3))
    Z3 = U.sum(axis=1)
    Z4 = rng.standard_normal(N)
    U4 = rng.random(N)
    logY = [A1 * Z1 - KAPPA[0], A2 * Z2 - KAPPA[1], A3 * Z3 - KAPPA[2],
            A4 * Z4 - KAPPA[3], A5 * U4 - KAPPA[4]]

    obs = observables or {}
    acc = {k: np.zeros(N) for k in obs}
    S = np.zeros((N, 2))                                  # (log X, C)
    m_h = (MU - 0.5 * SIGMA ** 2) * dt
    applied = [False] * 5
    for n in range(Nt):
        S_prev = S.copy() if obs else None
        if dW is None:
            inc = math.sqrt(dt) * rng.standard_normal(N)
        else:
            inc = dW[:, n]
        S[:, 0] += m_h + SIGMA * inc
        t_end = (n + 1) * dt
        for k in range(5):
            if not applied[k] and t_end >= T_SHOCK[k] - 1e-12:
                S[:, 0] += logY[k]
                S[:, 1] += logY[k]
                applied[k] = True
        for name, phi in obs.items():
            acc[name] += 0.5 * (np.asarray(phi(S_prev)) + np.asarray(phi(S))) * dt

    out = {
        "terminal_paths": S,
        "empirical_mean": [float(v) for v in S.mean(axis=0)],
        "empirical_variance": [float(v) for v in S.var(axis=0, ddof=1)],
        "num_paths": N,
        "dt": dt,
        "T": T,
    }
    if obs:
        out["path_integrals"] = acc

    R = A3 * Z3 + A5 * U4
    est, se = _hinge_estimate(R)
    out["functionals"] = {"hinge": est}
    out["functional_se"] = {"hinge": se}
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = solve_sde(num_paths=1000000, dt=0.01, T=1.0, seed=42)
    print(f"[1e6] mean     = {r['empirical_mean']}")
    print(f"[1e6] variance = {r['empirical_variance']}")
    print(f"[1e6] hinge = {r['functionals']['hinge']:.10f}  se = {r['functional_se']['hinge']:.3e}"
          f"  ({time.time() - t0:.1f}s)")
    S = r["terminal_paths"]
    naive = np.where(S[:, 1] >= CSTAR, np.maximum(np.exp(S[:, 0]) - KSTRIKE, 0.0), 0.0)
    print(f"[1e6] naive pathwise hinge (diagnostic) = {naive.mean():.5f} +/- "
          f"{naive.std(ddof=1) / math.sqrt(len(naive)):.5f}")
    r2 = solve_sde(num_paths=250000, dt=0.01, T=1.0, seed=42)
    print(f"[250k] mean     = {r2['empirical_mean']}")
    print(f"[250k] variance = {r2['empirical_variance']}")
    print(f"[250k] hinge = {r2['functionals']['hinge']:.10f}  se = {r2['functional_se']['hinge']:.3e}")
    h1, h2 = r["functionals"]["hinge"], r2["functionals"]["hinge"]
    print(f"two-count rel diff = {abs(h1 - h2) / h1:.3e}")
    # hooks
    dW = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook dt:", solve_sde(1000, 0.01, 1.0, dW=dW)["dt"])
    dW8 = np.sqrt(1 / 8) * np.random.default_rng(0).standard_normal((1000, 8))
    print("dW (Nt=8) hook dt:", solve_sde(1000, 0.01, 1.0, dW=dW8)["dt"])
    po = solve_sde(1000, 0.01, 1.0, observables={"d": lambda a: a[:, 0] - a[:, 1]})
    print("obs hook:", po["path_integrals"]["d"].shape, float(po["path_integrals"]["d"].mean()))
