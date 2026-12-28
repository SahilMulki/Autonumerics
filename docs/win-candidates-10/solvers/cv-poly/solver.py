"""The BYPASS TEST. R1 plus a degree-6 polynomial control variate in the cascade level C, with EXACT moments: `E[e^{m C}]` and hence `E[C^n]` factor over independent shocks, so this control needs no law of any sum. Section 7.10 measured the same move at 10,041x on a design whose payoff was smooth in the scalar. Here the threshold puts a step of 3.27 hinges in the conditional value, which a polynomial cannot represent, and the control variate is expected to earn under 2x."""
import math

import numpy as np

# The statement's parameters, verbatim.
N_AT, W_OFF, W_MOD, A_LAT = 24, 3, 29, 0.25
LAM, A_POI, N_POI = 2.6, 0.50, 44
N_IH, A_IH = 3, 2.40
TAU = 1.05
A_RES = 0.49
MU, SIGMA, X0, KSTRIKE, CSTAR = 0.03, 0.20, 1.0, 1.15, 1.20

_P = (3.52624965998911e-02, 0.700383064443688, 6.37396220353165,
      33.912866078383, 112.079291497871, 221.213596169931, 220.206867912376)
_Q = (8.83883476483184e-02, 1.75566716318264, 16.064177579207,
      86.7807322029461, 296.564248779674, 637.333633378831,
      793.826512519948, 440.413735824752)


def _ncdf(z):
    """Standard normal CDF, vectorised (Hart). scipy is unavailable in the sandbox."""
    z = np.asarray(z, dtype=float)
    x = np.abs(z)
    e = np.exp(-0.5 * np.minimum(x, 40.0) ** 2)
    num = np.full_like(x, _P[0])
    for c in _P[1:]:
        num = num * x + c
    den = np.full_like(x, _Q[0])
    for c in _Q[1:]:
        den = den * x + c
    tail = np.where(x < 37.0, e * num / den, 0.0)
    return np.where(z >= 0.0, 1.0 - tail, tail)


def _bs(F, sd):
    """E[(F e^{sd Z - sd^2/2} - K)^+], broadcast over F, with sd > 0 a scalar."""
    F = np.asarray(F, dtype=float)
    d1 = (np.log(np.maximum(F, 1e-300) / KSTRIKE) + 0.5 * sd * sd) / sd
    return F * _ncdf(d1) - KSTRIKE * _ncdf(d1 - sd)


def _weights():
    j = np.arange(N_AT)
    return (W_OFF + (j ** 3) % W_MOD).astype(np.int64)


def _lognorms():
    """The five log-normalisers that make each shock have mean exactly one."""
    w = _weights().astype(float)
    z = A_LAT * np.arange(N_AT)
    m = float(z.max())
    lat = m + float(np.log((w / w.sum()) @ np.exp(z - m)))
    poi = LAM * float(np.expm1(A_POI))
    def _u(a, n):
        return n * (a + float(np.log(-np.expm1(-a))) - float(np.log(a)))
    return {"lat": lat, "poi": poi, "ih": _u(A_IH, N_IH),
            "nrm": 0.5 * TAU * TAU, "res": _u(A_RES, 1)}


def _draw(rng, n):
    """One exact-in-law draw of the five shocks' log contributions."""
    M = _lognorms()
    w = _weights().astype(float)
    return {
        "lat": A_LAT * rng.choice(np.arange(N_AT), size=n, p=w / w.sum()) - M["lat"],
        "poi": A_POI * rng.poisson(LAM, size=n) - M["poi"],
        "ih": A_IH * rng.random((n, N_IH)).sum(1) - M["ih"],
        "nrm": TAU * rng.standard_normal(n) - M["nrm"],
        "res": A_RES * rng.random(n) - M["res"],
    }


def _disc_atoms():
    """The two DISCRETE shocks' joint law.

    A_LAT = 0.25 and A_POI = 0.50 are commensurate, so `A_LAT j + A_POI n` is an exact
    multiple of 0.25 and the 24 x 45 configurations collapse to 112 distinct atoms. The
    lattice weights are integers, so this law is an exact rational apart from the
    Poisson factor.
    """
    M = _lognorms()
    w = _weights().astype(float)
    p_lat = w / w.sum()
    k = np.arange(N_POI + 1)
    lw = (-LAM + k * np.log(LAM)
          - np.cumsum(np.concatenate([[0.0], np.log(np.arange(1, N_POI + 1))])))
    idx = (np.arange(N_AT)[:, None] + 2 * k[None, :]).ravel()
    pr = (p_lat[:, None] * np.exp(lw)[None, :]).ravel()
    acc = np.zeros(int(idx.max()) + 1)
    np.add.at(acc, idx, pr)
    return A_LAT * np.arange(acc.size) - M["lat"] - M["poi"], acc


def _ih_density(x):
    """Exact density of U_1 + U_2 + U_3 on (0, 3): a piecewise quadratic."""
    x = np.asarray(x, dtype=float)
    return 0.5 * (np.where(x > 0, x ** 2, 0.0)
                  - 3.0 * np.where(x > 1, (x - 1.0) ** 2, 0.0)
                  + 3.0 * np.where(x > 2, (x - 2.0) ** 2, 0.0))


def _pack(logx, cas, hinge):
    tp = np.column_stack([logx, cas])
    return {"terminal_paths": tp,
            "empirical_mean": tp.mean(axis=0),
            "empirical_variance": tp.var(axis=0),
            "functionals": {"hinge": float(hinge)}}


def _state(rng, L, n, T):
    """The two graded state components from one draw: (log X(1), C(1))."""
    C = L["lat"] + L["poi"] + L["ih"] + L["nrm"] + L["res"]
    sd = SIGMA * math.sqrt(T)
    logx = math.log(X0) + MU * T - 0.5 * sd * sd + C + sd * rng.standard_normal(n)
    return logx, C

_DEG = 6


def _c_raw_moments(d):
    """Exact raw moments E[C^n] from each shock's own exact moments."""
    from math import comb
    M = _lognorms()
    per = []
    w = _weights().astype(float)
    v = A_LAT * np.arange(N_AT) - M["lat"]
    per.append([float((w / w.sum()) @ v ** n) for n in range(d + 1)])
    k = np.arange(400)
    lw = (-LAM + k * np.log(LAM)
          - np.cumsum(np.concatenate([[0.0], np.log(np.arange(1, 400))])))
    v = A_POI * k - M["poi"]
    per.append([float(np.exp(lw) @ v ** n) for n in range(d + 1)])
    xs, wn = np.polynomial.legendre.leggauss(400)
    for a, nu, m0 in ((A_IH, N_IH, M["ih"]), (A_RES, 1, M["res"])):
        s = 0.5 * nu + 0.5 * nu * xs
        den = np.ones_like(s) if nu == 1 else _ih_density(s)
        wq = wn * 0.5 * nu * den
        v = a * s - m0
        per.append([float(wq @ v ** n) for n in range(d + 1)])
    mu0, sg = -0.5 * TAU * TAU, TAU
    nrm = []
    for n in range(d + 1):
        t = 0.0
        for i in range(n + 1):
            if i % 2:
                continue
            dd = 1.0
            for q in range(1, i, 2):
                dd *= q
            t += comb(n, i) * mu0 ** (n - i) * sg ** i * dd
        nrm.append(float(t))
    per.append(nrm)
    mom = [1.0] + [0.0] * d
    for sm in per:
        mom = [float(sum(comb(n, i) * mom[n - i] * sm[i] for i in range(n + 1)))
               for n in range(d + 1)]
    return mom


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    L = _draw(rng, num_paths)
    sd = SIGMA * math.sqrt(T)
    F = X0 * math.exp(MU * T)
    C = L["lat"] + L["poi"] + L["ih"] + L["nrm"] + L["res"]
    from math import comb
    mom = _c_raw_moments(_DEG)
    p1 = np.where(C >= CSTAR, _bs(F * np.exp(C), sd), 0.0)
    s0 = math.sqrt(max(mom[2] - mom[1] ** 2, 1e-300))
    u = (C - mom[1]) / s0
    cols, means = [], []
    for m in range(1, _DEG + 1):
        cols.append(u ** m)
        means.append(float(sum(comb(m, i) * mom[m - i] * (-mom[1]) ** i
                               for i in range(m + 1))) / s0 ** m)
    B = np.stack(cols, 1)
    Bc = B - np.array(means)
    beta = np.linalg.lstsq(Bc - Bc.mean(0), p1 - p1.mean(), rcond=None)[0]
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, float((p1 - Bc @ beta).mean()))
