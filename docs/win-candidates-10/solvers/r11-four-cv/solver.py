"""r8-four PLUS the same exponential control variate, now in the residual alone -- the deepest estimator this ladder contains. If the screen's deepest draw is beaten here, the ceiling the entry was published with was not the ceiling."""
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


def _mgf_unif(x):
    """E[e^{x U}] for U uniform on (0,1), stable at x -> 0."""
    return 1.0 if abs(x) < 1e-12 else math.expm1(x) / x


def _mgf_s(th):
    """E[e^{theta s}] for s = the idiosyncratic shock plus the residual, both
    mean-one in level: a product of uniform mgfs, exact."""
    M = _lognorms()
    return (_mgf_unif(th * A_IH) ** N_IH * math.exp(-th * M["ih"])
            * _mgf_unif(th * A_RES) * math.exp(-th * M["res"]))


def _mgf_res(th):
    """E[e^{theta r}] for the residual alone."""
    M = _lognorms()
    return _mgf_unif(th * A_RES) * math.exp(-th * M["res"])

_NQ, _NG = 20, 513


def _g_on_residual(F, sd):
    M = _lognorms()
    at, pr = _disc_atoms()
    xs, wn = np.polynomial.legendre.leggauss(_NQ)
    rs = np.linspace(-M["res"], A_RES - M["res"], _NG)
    g = np.zeros(_NG)
    for a, p in zip(at, pr, strict=True):
        if p <= 0.0:
            continue
        base = rs + a - M["ih"]
        acc = np.zeros(_NG)
        for lo0, hi0 in ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0)):
            c, hh = 0.5 * (lo0 + hi0), 0.5 * (hi0 - lo0)
            s = c + hh * xs
            dens = _ih_density(s)
            b = base[:, None] + A_IH * s[None, :]
            kap = (CSTAR - b + 0.5 * TAU * TAU) / TAU
            hi2 = np.maximum(kap, TAU) + 12.0
            mid = 0.5 * (kap + hi2)
            inner = np.zeros(b.shape)
            for lo_, hi_ in ((kap, mid), (mid, hi2)):
                cc, h2 = 0.5 * (lo_ + hi_), 0.5 * (hi_ - lo_)
                xi = cc[..., None] + h2[..., None] * xs
                inner += h2 * ((_bs(F * np.exp(b[..., None] + TAU * xi
                                               - 0.5 * TAU * TAU), sd)
                                * np.exp(-0.5 * xi ** 2)
                                / math.sqrt(2.0 * math.pi)) @ wn)
            acc += hh * ((inner * dens[None, :]) @ wn)
        g += p * acc
    return rs, g


_THETAS = (0.5, 1.0, 1.5)


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    L = _draw(rng, num_paths)
    sd = SIGMA * math.sqrt(T)
    F = X0 * math.exp(MU * T)
    C = L["lat"] + L["poi"] + L["ih"] + L["nrm"] + L["res"]
    rs, g = _g_on_residual(F, sd)
    acc = np.interp(L["res"], rs, g)
    Xb = np.column_stack([np.exp(th * L["res"]) for th in _THETAS])
    EX = np.array([_mgf_res(th) for th in _THETAS])
    Xc = Xb - Xb.mean(0)
    beta = np.linalg.lstsq(Xc, acc - acc.mean(), rcond=None)[0]
    est = float(acc.mean() - (Xb.mean(0) - EX) @ beta)
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, est)
