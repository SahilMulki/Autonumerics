"""Plan 2: Milstein (M Brownian-bridge substeps per graded step) on X, V exact,
hinge by per-path Black formula with the Poisson count summed out plus a
regression control variate with exactly known feature means.

State (X, V):  dX = mu X dt + sigma(t) X dW + X(t-) d(sum (e^J - 1)),  dV = sigma^2 dt.
"""
import math

import numpy as np

# ---- problem constants (problem_spec.json) --------------------------------
MU = 0.03
SIG_BASE, SIG_SCALE = 0.10, 0.50
LAM = 0.80
J_SHIFT, J_SCALE = 0.15, 0.65
BETA_A, BETA_B = 2.0, 5.0
K_STRIKE = 2.1
A0 = 0.05
QLEN = 0.25
E_EXPJ = 1.406653939679407
E_J = 0.33571428571428574
NMAX = 18          # Poisson truncation: P(N > 18) ~ 1e-19
NSUB = 2           # Brownian-bridge Milstein substeps per graded step
_CHUNK = 50_000

_P_N = np.array([math.exp(-LAM) * LAM ** n / math.factorial(n) for n in range(NMAX + 1)])


# ---- vectorised double-precision standard normal CDF (West 2005 / Hart 1968)
def _ndtr(x):
    x = np.asarray(x, dtype=float)
    ax = np.abs(x)
    e = np.exp(-0.5 * ax * ax)
    # branch 1: |x| < 7.07106781186547 (rational), branch 2: continued fraction
    a = np.minimum(ax, 7.07106781186547)
    num = 3.52624965998911e-02 * a + 0.700383064443688
    num = num * a + 6.37396220353165
    num = num * a + 33.912866078383
    num = num * a + 112.079291497871
    num = num * a + 221.213596169931
    num = num * a + 220.206867912376
    den = 8.83883476483184e-02 * a + 1.75566716318264
    den = den * a + 16.064177579207
    den = den * a + 86.7807322029461
    den = den * a + 296.564248779674
    den = den * a + 637.333633378831
    den = den * a + 793.826512519948
    den = den * a + 440.413735824752
    low = e * num / den
    b = np.maximum(ax, 7.07106781186547)
    c = b + 0.65
    c = b + 4.0 / c
    c = b + 3.0 / c
    c = b + 2.0 / c
    c = b + 1.0 / c
    high = e / c / 2.506628274631
    tail = np.where(ax < 7.07106781186547, low, high)
    tail = np.where(ax > 37.0, 0.0, tail)
    return np.where(x > 0, 1.0 - tail, tail)


def _black(logF, K, V):
    """E[(F e^{-V/2 + sqrt(V) Z} - K)^+] with logF = log F, total variance V."""
    sv = np.sqrt(V)
    d1 = (logF - math.log(K) + 0.5 * V) / sv
    d2 = d1 - sv
    return np.exp(logF) * _ndtr(d1) - K * _ndtr(d2)


# ---- exact means of the theta features (1-D Gauss-Legendre, weight 10 t (1-t^2)^4)
def _theta_moments():
    xg, wg = np.polynomial.legendre.leggauss(80)
    t = 0.5 * (xg + 1.0)
    w = 0.5 * wg * 10.0 * t * (1.0 - t * t) ** 4
    q = (SIG_BASE + SIG_SCALE * t) ** 2 / 4.0
    e = np.exp(-q / A0)
    return {
        "e": float(np.sum(w * e)),
        "qe": float(np.sum(w * q * e)),
        "q2e": float(np.sum(w * q * q * e)),
        "q": float(np.sum(w * q)),
        "q2": float(np.sum(w * q * q)),
    }


def _hinge_estimate(theta, marks):
    """Return (estimate, se) of the hinge from the path's own theta and marks."""
    P = theta.shape[0]
    sig2 = (SIG_BASE + SIG_SCALE * theta) ** 2            # (P,4)
    q = sig2 / 4.0
    e = np.exp(-q / A0)
    D = e[:, 0] * e[:, 1]
    Vtot = q.sum(axis=1)                                   # sum sigma_k^2 / 4
    ns = np.arange(NMAX + 1)

    C = np.empty(P)
    nmark = 6
    F = np.empty((P, 2 * nmark + 9))
    for lo in range(0, P, _CHUNK):
        sl = slice(lo, min(P, lo + _CHUNK))
        S = np.zeros((sl.stop - sl.start, NMAX + 1))
        S[:, 1:] = J_SHIFT * ns[1:] + J_SCALE * np.cumsum(marks[sl], axis=1)
        logF = MU + S
        bl = _black(logF, K_STRIKE, Vtot[sl][:, None])
        C[sl] = D[sl] * (bl @ _P_N)
        for n in range(1, nmark + 1):
            F[sl, n - 1] = D[sl] * _P_N[n] * (np.exp(S[:, n]) - E_EXPJ ** n)
            F[sl, nmark + n - 1] = D[sl] * _P_N[n] * (S[:, n] - n * E_J)

    m = _theta_moments()
    q1, q2, q3, q4 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    e1, e2 = e[:, 0], e[:, 1]
    b = 2 * nmark
    cols = [
        (e1 * e2, m["e"] ** 2),
        (e1, m["e"]),
        (e2, m["e"]),
        (D * (q3 + q4), m["e"] ** 2 * 2 * m["q"]),
        (D * (q1 + q2), 2 * m["qe"] * m["e"]),
        (D * (q3 ** 2 + q4 ** 2), m["e"] ** 2 * 2 * m["q2"]),
        (D * (q1 ** 2 + q2 ** 2), 2 * m["q2e"] * m["e"]),
        (D * q3 * q4, m["e"] ** 2 * m["q"] ** 2),
        (D * q1 * q2, m["qe"] ** 2),
    ]
    for j, (col, mean) in enumerate(cols):
        F[:, b + j] = col - mean

    # OLS with intercept on exactly-centred features: intercept = mean(C - F beta)
    scale = F.std(axis=0)
    scale[scale == 0.0] = 1.0
    Fs = F / scale
    Fm = Fs.mean(axis=0)
    Cm = C.mean()
    beta, *_ = np.linalg.lstsq(Fs - Fm, C - Cm, rcond=1e-12)
    resid = C - Fs @ beta
    est = float(resid.mean())
    se = float(resid.std(ddof=1) / math.sqrt(P))
    return est, se


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    P = int(num_paths)
    rng = np.random.default_rng(seed)

    # dt-independent draws first: theta, jump count, jump marks
    u = rng.random((P, 4))
    theta = np.sqrt(1.0 - (1.0 - u) ** 0.2)
    Ncnt = np.minimum(rng.poisson(LAM * T, P), NMAX)
    marks = rng.beta(BETA_A, BETA_B, (P, NMAX))

    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        dW = np.sqrt(dt) * rng.standard_normal((P, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt

    sigma = SIG_BASE + SIG_SCALE * theta                   # (P,4)
    sig2 = sigma ** 2
    jump_logs = np.where(np.arange(NMAX)[None, :] < Ncnt[:, None],
                         J_SHIFT + J_SCALE * marks, 0.0)   # (P,NMAX)
    S_N = jump_logs.sum(axis=1)

    obs = observables or {}
    acc = {k: np.zeros(P) for k in obs}
    if obs:
        jt = rng.random((P, NMAX))                         # jump times (observables only)

    # overlap of each outer step with each quarter
    edges = np.arange(5) * QLEN
    t0 = np.arange(Nt) * dt
    t1 = t0 + dt
    ovl = np.clip(np.minimum(t1[:, None], edges[None, 1:]) -
                  np.maximum(t0[:, None], edges[None, :-1]), 0.0, None)  # (Nt,4)

    M = NSUB
    h = dt / M
    X = np.ones(P)
    V = np.zeros(P)

    def state(Xc, Vc, t):
        if not obs:
            return None
        Sn = (jump_logs * (jt <= t)).sum(axis=1)
        return np.column_stack((Xc * np.exp(Sn), Vc))

    st_prev = state(X, V, 0.0)
    for n in range(Nt):
        s2int = sig2 @ ovl[n]                              # int sigma^2 over the step
        s2 = s2int / dt
        sg = np.sqrt(s2)
        Z = rng.standard_normal((P, M))
        sub = math.sqrt(h) * (Z - Z.mean(axis=1, keepdims=True)) + dW[:, n:n + 1] / M
        Xn = X
        for j in range(M):
            dw = sub[:, j]
            Xn = Xn * (1.0 + MU * h + sg * dw + 0.5 * s2 * (dw * dw - h))
        X = Xn
        V = V + s2int
        if obs:
            st = state(X, V, (n + 1) * dt)
            for k, phi in obs.items():
                acc[k] += 0.5 * (phi(st_prev) + phi(st)) * dt
            st_prev = st

    X = X * np.exp(S_N)                                    # terminal jump factor
    term = np.column_stack((X, V))
    hinge, hinge_se = _hinge_estimate(theta, marks)

    out = {
        "terminal_paths": term,
        "empirical_mean": [float(v) for v in term.mean(axis=0)],
        "empirical_variance": [float(v) for v in term.var(axis=0, ddof=1)],
        "num_paths": P,
        "dt": dt,
        "T": T,
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    EX_M, EX_V = [1.4266416015204344, 0.08860750360750361], [0.55063842354792, 6.81530445464428e-4]
    REF_H = 0.0430737605  # for printing only; not used by the solver
    for P in (400000, 100000):
        r = solve_sde(P, 0.01, 1.0, 42)
        tp = r["terminal_paths"]
        print(f"P={P} dt={r['dt']}")
        print("  mean     ", r["empirical_mean"], " rel err", [abs(a / b - 1) for a, b in zip(r["empirical_mean"], EX_M)])
        print("  variance ", r["empirical_variance"], " rel err", [abs(a / b - 1) for a, b in zip(r["empirical_variance"], EX_V)])
        print("  hinge    ", r["functionals"]["hinge"], "+-", r["functional_se"]["hinge"],
              " (rel err vs doc ref %.2e)" % (r["functionals"]["hinge"] / REF_H - 1))
        print("  V range", tp[:, 1].min(), tp[:, 1].max(), " X>0:", bool((tp[:, 0] > 0).all()))
        X, V = tp[:, 0], tp[:, 1]
        print("  mean(logX+V/2)", np.mean(np.log(X) + 0.5 * V), "(0.29857)  mean(X^2 e^-V)",
              np.mean(X ** 2 * np.exp(-V)), "(2.36586)")
    # M = 2 vs 4
    for m in (2, 4):
        NSUB = m
        r = solve_sde(100000, 0.01, 1.0, 7)
        print("NSUB", m, r["empirical_mean"], r["empirical_variance"])
    NSUB = 2
    # hooks
    dWx = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook dt:", solve_sde(1000, 0.01, 1.0, dW=dWx)["dt"])
    r = solve_sde(1000, 0.01, 1.0, observables={"x": lambda a: a[:, 0]})
    print("obs hook:", r["path_integrals"]["x"].shape, r["path_integrals"]["x"].mean())
