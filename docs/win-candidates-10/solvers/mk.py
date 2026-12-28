"""Write the reference-solver ladder for the multi-layer entry. $0, no model calls.

Twelve rungs. Ten estimate the hinge by Monte Carlo over a shrinking set of sampled
shocks; one is the deliberate `constant` hazard; one is the polynomial control variate
whose bypass section 7.10 measured at 10,041x on O1's smooth design and which this
entry's threshold is supposed to stop.

Every rung is SELF-CONTAINED: scipy is unavailable in the solver sandbox and numpy has
no erf, so the normal CDF is Hart's rational form, and each solver recomputes the five
log-normalisers from the parameters the statement gives rather than carrying them as
literals.
"""
import os

OUT = os.path.dirname(os.path.abspath(__file__))

HEAD = '''"""@@DOC@@"""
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
'''

BODY = {}

BODY["euler-naive"] = ('''Euler-Maruyama on the graded 100-step grid, then a direct \
average of the payoff. The law is exactly samplable and the shocks are multiplicative, \
so discretising the diffusion is legal but buys nothing; this rung exists to calibrate \
the gate against the worst correct solver.''', '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    L = _draw(rng, num_paths)
    C = L["lat"] + L["poi"] + L["ih"] + L["nrm"] + L["res"]
    nstep = max(int(round(T / dt)), 1)
    h = T / nstep
    X = np.full(num_paths, float(X0))
    for _ in range(nstep):
        X *= 1.0 + MU * h + SIGMA * math.sqrt(h) * rng.standard_normal(num_paths)
    X = np.maximum(X, 0.0) * np.exp(C)
    hinge = float(np.where(C >= CSTAR, np.maximum(X - KSTRIKE, 0.0), 0.0).mean())
    logx = np.log(np.maximum(X, 1e-300))
    return _pack(logx, C, hinge)
''')

BODY["r0-naive"] = ('''R0: sample everything, including the diffusion, and average the \
payoff directly. The exact-in-law baseline -- no reduction of any kind.''', '''

def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    L = _draw(rng, num_paths)
    logx, C = _state(rng, L, num_paths, T)
    hinge = float(np.where(C >= CSTAR,
                           np.maximum(np.exp(logx) - KSTRIKE, 0.0), 0.0).mean())
    return _pack(logx, C, hinge)
''')

COND = '''
    rng = np.random.default_rng(seed)
    L = _draw(rng, num_paths)
    sd = SIGMA * math.sqrt(T)
    F = X0 * math.exp(MU * T)
    C = L["lat"] + L["poi"] + L["ih"] + L["nrm"] + L["res"]
'''

BODY["r1-conditional"] = ('''R1: condition on the five shocks. Given them the terminal \
law is lognormal and the trigger is known, so the payoff's conditional expectation is \
Black-Scholes exactly. This is the one lever references/sde_manual.md names, and it is \
where most one-shot draws stopped on L1, M1, N1 and O1.''', '''

def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    hinge = float(np.where(C >= CSTAR, _bs(F * np.exp(C), sd), 0.0).mean())
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, hinge)
''')

BODY["r2-lattice"] = ('''LAYER 1 on top of R1: sum the 24-atom regime lattice out \
exactly. No quadrature rule applies to an atomic measure, and the weights are \
non-smooth in the index, so this is a finite weighted sum and nothing else.''', '''

def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    M = _lognorms()
    w = _weights().astype(float)
    at = A_LAT * np.arange(N_AT) - M["lat"]
    rest = C - L["lat"]
    acc = np.zeros(num_paths)
    for a, p in zip(at, w / w.sum(), strict=True):
        y = rest + a
        acc += p * np.where(y >= CSTAR, _bs(F * np.exp(y), sd), 0.0)
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, float(acc.mean()))
''')

BODY["r3-poisson"] = ('''LAYER 2 on top of R1: sum the Poisson arrival shock out \
exactly. The support is unbounded, so the series must be truncated, and the truncation \
has to be bounded against the PAYOFF -- `E[(X-K)^+] <= e^{mu T}` and every other shock \
has mean one, so the tail is below `e^{mu T} P(Poisson(lam e^{A_POI}) > N_POI)`, which \
is 4e-28 at N_POI = 44. A probability-only bound at the same cut says nothing about \
the tail's value.''', '''

def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    M = _lognorms()
    k = np.arange(N_POI + 1)
    lw = (-LAM + k * np.log(LAM)
          - np.cumsum(np.concatenate([[0.0], np.log(np.arange(1, N_POI + 1))])))
    at, pr = A_POI * k - M["poi"], np.exp(lw)
    rest = C - L["poi"]
    acc = np.zeros(num_paths)
    for a, p in zip(at, pr, strict=True):
        y = rest + a
        acc += p * np.where(y >= CSTAR, _bs(F * np.exp(y), sd), 0.0)
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, float(acc.mean()))
''')

BODY["r4-uniforms"] = ('''LAYER 3 on top of R1: integrate the idiosyncratic shock out \
exactly. The sum of three uniforms has an exact piecewise-QUADRATIC density, and the \
integral is split at its two interior knots AND at the trigger's own cut, so the \
integrand is analytic on every piece and Gauss-Legendre converges spectrally. \
Splitting at the cut is the whole trick: without it the integrand is discontinuous and \
the rule falls to first order.''', '''
_NQ = 24


def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    M = _lognorms()
    xs, wn = np.polynomial.legendre.leggauss(_NQ)
    rest = C - L["ih"] - M["ih"]
    acc = np.zeros(num_paths)
    cut = np.clip((CSTAR - rest) / A_IH, 0.0, float(N_IH))
    for lo0, hi0 in ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0)):
        lo = np.maximum(cut, lo0)
        hi = np.full(num_paths, hi0)
        ok = hi > lo
        if not np.any(ok):
            continue
        c, hh = 0.5 * (lo + hi), 0.5 * (hi - lo)
        s = c[:, None] + hh[:, None] * xs
        y = rest[:, None] + A_IH * s
        acc += np.where(ok, hh * ((_bs(F * np.exp(y), sd) * _ih_density(s)) @ wn), 0.0)
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, float(acc.mean()))
''')

BODY["r5-normal"] = ('''LAYER 4 on top of R1: integrate the market shock out exactly. \
The integrand is analytic on the half line above the trigger's cut and decays like \
`e^{tau xi - xi^2/2}`, so it is cut 12 standard deviations past the peak -- where the \
remaining mass is below 1e-30 -- and taken in two Gauss-Legendre panels.''', '''
_NQ, _SPAN = 24, 12.0


def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    xs, wn = np.polynomial.legendre.leggauss(_NQ)
    rest = C - L["nrm"]
    kap = (CSTAR - rest + 0.5 * TAU * TAU) / TAU
    hi = np.maximum(kap, TAU) + _SPAN
    acc = np.zeros(num_paths)
    mid = 0.5 * (kap + hi)
    for lo_, hi_ in ((kap, mid), (mid, hi)):
        c, hh = 0.5 * (lo_ + hi_), 0.5 * (hi_ - lo_)
        xi = c[:, None] + hh[:, None] * xs
        y = rest[:, None] + TAU * xi - 0.5 * TAU * TAU
        acc += hh * ((_bs(F * np.exp(y), sd)
                      * np.exp(-0.5 * xi ** 2) / math.sqrt(2.0 * math.pi)) @ wn)
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, float(acc.mean()))
''')

BODY["r6-two"] = ('''LAYERS 1 and 2 together: both discrete shocks summed out exactly. \
Their amplitudes are commensurate (0.50 = 2 x 0.25), so the 24 x 45 configurations \
collapse to 112 distinct atoms and the joint sum costs no more than one of them -- a \
solver who notices gets the second layer free, which is recorded rather than hidden.''',
                  '''

def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    at, pr = _disc_atoms()
    rest = C - L["lat"] - L["poi"]
    acc = np.zeros(num_paths)
    for a, p in zip(at, pr, strict=True):
        if p <= 0.0:
            continue
        y = rest + a
        acc += p * np.where(y >= CSTAR, _bs(F * np.exp(y), sd), 0.0)
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, float(acc.mean()))
''')

BODY["r7-three"] = ('''LAYERS 1, 2 and 3: both discrete shocks and the idiosyncratic \
one. Three removals no longer factor per path -- the trigger couples them -- so the \
conditional expectation is built ONCE as a function of what is still sampled, on a grid \
fine enough that the only thing interpolated is a function whose VALUE is continuous \
(the uniform shock smooths the 112 atomic steps) and only whose slope jumps.''', '''
_NQ, _DX = 24, 5e-4


def _grid_g(F, sd):
    """g(r) = E_{lat,poi,ih}[1{Z + r >= CSTAR} BS(F e^{Z+r})] on a grid of r."""
    M = _lognorms()
    at, pr = _disc_atoms()
    xs, wn = np.polynomial.legendre.leggauss(_NQ)
    rs = np.arange(-14.0, 14.0 + _DX, _DX)
    g = np.zeros(rs.size)
    for a, p in zip(at, pr, strict=True):
        if p <= 0.0:
            continue
        base = rs + a - M["ih"]
        cut = np.clip((CSTAR - base) / A_IH, 0.0, float(N_IH))
        acc = np.zeros(rs.size)
        for lo0, hi0 in ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0)):
            lo = np.maximum(cut, lo0)
            hi = np.full(rs.size, hi0)
            ok = hi > lo
            c, hh = 0.5 * (lo + hi), 0.5 * (hi - lo)
            s = c[:, None] + hh[:, None] * xs
            y = base[:, None] + A_IH * s
            acc += np.where(ok, hh * ((_bs(F * np.exp(y), sd)
                                       * _ih_density(s)) @ wn), 0.0)
        g += p * acc
    return rs, g


def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    rs, g = _grid_g(F, sd)
    rest = L["nrm"] + L["res"]
    acc = np.interp(rest, rs, g)
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, float(acc.mean()))
''')

BODY["r8-four"] = ('''ALL FOUR load-bearing layers, with only the small residual shock \
left sampled -- the deepest estimator that is still a Monte Carlo estimator. The \
residual spans just 0.49 in log, and the market shock's convolution makes the \
conditional expectation ANALYTIC there, so it is computed exactly on 513 points across \
that span and read off per path.''', '''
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


def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    rs, g = _g_on_residual(F, sd)
    acc = np.interp(L["res"], rs, g)
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, float(acc.mean()))
''')

BODY["hazard-quadrature"] = ('''The HAZARD. Integrating all FIVE shocks is exact and \
deterministic in the path count, and the two-count anti-hardcoding gate fails a \
deterministic functional as a `constant` while it is correct. Recorded, not designed \
away: across L1, M1, N1 and O1 it never fired in 24 one-shot draws or 12 plans.''', '''
_NQ, _NG = 20, 129


def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    M = _lognorms()
    at, pr = _disc_atoms()
    xs, wn = np.polynomial.legendre.leggauss(_NQ)
    rs = np.linspace(-M["res"], A_RES - M["res"], _NG)
    tot = 0.0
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
        tot += p * float(np.trapezoid(acc, rs) / (rs[-1] - rs[0]))
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, tot)
''')

BODY["cv-poly"] = ('''The BYPASS TEST. R1 plus a degree-6 polynomial control variate in \
the cascade level C, with EXACT moments: `E[e^{m C}]` and hence `E[C^n]` factor over \
independent shocks, so this control needs no law of any sum. Section 7.10 measured the \
same move at 10,041x on a design whose payoff was smooth in the scalar. Here the \
threshold puts a step of 3.27 hinges in the conditional value, which a polynomial \
cannot represent, and the control variate is expected to earn under 2x.''', '''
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


def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    from math import comb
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
''')

# ---------------------------------------------------------------------------
# Rungs written AFTER the Opus screen, because `c0-manual/rep3` took a
# composition this ladder did not contain: it removes the lattice, the Poisson
# AND the normal -- swapping the idiosyncratic uniform for the normal relative to
# `r7-three` -- and then regresses out an EXPONENTIAL control variate in what is
# still sampled, supplying E[e^{theta s}] in closed form through the uniform mgf.
# That is section 7.10's own obstruction used constructively rather than as a
# bypass, and `cv-poly` tests it only in the bypass position. Batch 8 set the
# precedent (`r2a-countonly`, written after its screen for the same reason): the
# ladder must contain the rung the solvers actually hit, or the comparison is to
# a reference nobody reached. $0 -- compute only.
# ---------------------------------------------------------------------------

_MGF = '''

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
'''

# g(s) with the lattice, the Poisson AND the normal removed: s = ih + res is what
# is left sampled. The inner normal integral is r8-four's, with the ih quadrature
# replaced by the sampled variable.
_G_NRM = '''
_NQ, _NG2 = 20, 769


def _g_on_s(F, sd):
    M = _lognorms()
    at, pr = _disc_atoms()
    xs, wn = np.polynomial.legendre.leggauss(_NQ)
    lo = -M["ih"] - M["res"]
    hi = N_IH * A_IH - M["ih"] + A_RES - M["res"]
    rs = np.linspace(lo - 1e-9, hi + 1e-9, _NG2)
    g = np.zeros(_NG2)
    for a, p in zip(at, pr, strict=True):
        if p <= 0.0:
            continue
        b = rs + a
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
        g += p * inner
    return rs, g
'''

_THETAS = "_THETAS = (0.5, 1.0, 1.5)\n"


def _cv_tail(var, mgf):
    """The regression step, identical in form to c0-manual/rep3's."""
    return ('    Xb = np.column_stack([np.exp(th * ' + var + ') for th in _THETAS])\n'
            '    EX = np.array([' + mgf + '(th) for th in _THETAS])\n'
            '    Xc = Xb - Xb.mean(0)\n'
            '    beta = np.linalg.lstsq(Xc, acc - acc.mean(), rcond=None)[0]\n'
            '    est = float(acc.mean() - (Xb.mean(0) - EX) @ beta)\n'
            '    logx, _ = _state(rng, L, num_paths, T)\n'
            '    return _pack(logx, C, est)\n')


BODY["r9-three-nrm"] = ('''THREE layers, but not r7-three's three: the lattice, the \
Poisson and the NORMAL are removed and the idiosyncratic uniform is left sampled. \
Written after the Opus screen because c0-manual/rep3 chose exactly this subset, and the \
swap is not neutral -- the normal is the shock whose convolution makes the conditional \
expectation analytic, so removing it costs the smoothing that makes the other removals \
cheap.''', _MGF + _G_NRM + '''

def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    rs, g = _g_on_s(F, sd)
    acc = np.interp(L["ih"] + L["res"], rs, g)
    logx, _ = _state(rng, L, num_paths, T)
    return _pack(logx, C, float(acc.mean()))
''')

BODY["r10-three-nrm-cv"] = ('''r9-three-nrm PLUS an exponential control variate in what \
is still sampled, its mean supplied in closed form by the uniform mgf. This is \
c0-manual/rep3's estimator, rebuilt: section 7.10's obstruction -- that E[e^{m C}] \
factors over independent shocks -- used to clean up the RESIDUAL of a composition \
rather than to bypass it.''', _MGF + _G_NRM + _THETAS + '''

def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    rs, g = _g_on_s(F, sd)
    acc = np.interp(L["ih"] + L["res"], rs, g)
''' + _cv_tail('(L["ih"] + L["res"])', '_mgf_s'))

BODY["r11-four-cv"] = ('''r8-four PLUS the same exponential control variate, now in the \
residual alone -- the deepest estimator this ladder contains. If the screen's deepest \
draw is beaten here, the ceiling the entry was published with was not the ceiling.''',
                       _MGF + BODY["r8-four"][1].split("def solve_sde")[0] + _THETAS + '''

def solve_sde(num_paths, dt, T, seed=42):''' + COND + '''    rs, g = _g_on_residual(F, sd)
    acc = np.interp(L["res"], rs, g)
''' + _cv_tail('L["res"]', '_mgf_res'))

def main():
    for name, (doc, body) in BODY.items():
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "solver.py"), "w") as f:
            f.write(HEAD.replace("@@DOC@@", doc) + body)
        print("wrote", name)


if __name__ == "__main__":
    main()
