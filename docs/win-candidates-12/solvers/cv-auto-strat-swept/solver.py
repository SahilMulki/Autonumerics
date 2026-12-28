"""CV-AUTO-STRAT-SWEPT: the composition rung with the per-count degree chosen the same way the global bypass chooses its own -- two-fold cross-validation within each enumerated count, against that count's own exact moments. `cv-auto-strat` fixes the per-count degree at 3 and therefore bounds the composition from BELOW; this rung is what makes the comparison against `cv-auto` fair, because otherwise a composition that lost would only have lost a degree sweep."""
import math

import numpy as np

# The statement's parameters, verbatim.
MU, SIGMA, X0 = 0.03, 0.20, 1.0
LO, SCALE, A_SH, B_SH = 0.15, 0.65, 2.0, 5.0
LAM = 1.50
K_STRIKE, SHARP = 2.2, 2.0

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


def _m0(T):
    return (MU - 0.5 * SIGMA ** 2) * float(T)


def _klog():
    return math.log(K_STRIKE)


def _payoff(logx):
    """The graded payoff: a probit of the log-moneyness."""
    return _ncdf(SHARP * (np.asarray(logx, dtype=float) - _klog()))


def _s_eff(T):
    """``sqrt(sigma^2 T + 1/sharp^2)``.

    A probit of a Gaussian is a probit of the standardised mean with the two
    variances added, so at a FIXED jump sum the payoff's conditional expectation is
    closed form and the Brownian draw need never be sampled.
    """
    return math.sqrt(SIGMA ** 2 * float(T) + 1.0 / SHARP ** 2)


def _cond_probit(s, T):
    """``E[payoff | S_N = s]``, exactly."""
    z = (math.log(X0) + _m0(T) + np.asarray(s, dtype=float) - _klog()) / _s_eff(T)
    return _ncdf(z)


def _jump_sum(rng, n, counts=None):
    """``S_N``: the compound-Poisson jump sum, sampled exactly."""
    cnt = rng.poisson(LAM * 1.0, size=n) if counts is None else counts
    tot = np.zeros(n)
    mx = int(cnt.max()) if n else 0
    for k in range(1, mx + 1):
        m = cnt == k
        j = int(m.sum())
        if j:
            tot[m] = (LO + SCALE * rng.beta(A_SH, B_SH, size=(j, k))).sum(axis=1)
    return tot, cnt


def _state(n, T, rng):
    """The two graded state components, exact in law: ``(X(T), A(T))``."""
    s, _ = _jump_sum(rng, n)
    logx = (math.log(X0) + _m0(T) + s
            + SIGMA * math.sqrt(float(T)) * rng.standard_normal(n))
    return np.exp(logx), s


def _pack(x, a, val):
    tp = np.column_stack([x, a])
    return {"terminal_paths": tp,
            "empirical_mean": tp.mean(axis=0),
            "empirical_variance": tp.var(axis=0, ddof=1),
            "functionals": {"probit": float(val)}}


def _poisson_w(nmax, T):
    """Exact Poisson weights ``P(N = n)``, n = 0..nmax."""
    L = LAM * float(T)
    w = np.empty(int(nmax) + 1)
    t = math.exp(-L)
    for n in range(int(nmax) + 1):
        w[n] = t
        t *= L / (n + 1)
    return w


def _one_jump_moments(kmax):
    """``E[J^k]``, k = 0..kmax, for ``J = LO + SCALE B``, ``B ~ Beta(A_SH, B_SH)``.

    ``E[B^j]`` is the ascending-ratio product ``prod_i (a+i)/(a+b+i)`` -- exact, and
    no special function anywhere.
    """
    eb = np.ones(kmax + 1)
    for j in range(1, kmax + 1):
        eb[j] = eb[j - 1] * (A_SH + j - 1.0) / (A_SH + B_SH + j - 1.0)
    m = np.zeros(kmax + 1)
    for k in range(kmax + 1):
        acc = 0.0
        for j in range(k + 1):
            acc += math.comb(k, j) * LO ** (k - j) * SCALE ** j * eb[j]
        m[k] = acc
    return m


def _sum_moments(kmax, nmax, T):
    """``E[S_N^k]``, k = 0..kmax: the jump sum's exact raw moments.

    ``E[S_n^k]`` follows from ``E[S_{n-1}^j]`` by binomial convolution because the
    jumps are independent; the count is then summed out with its Poisson weights.
    This is the whole bypass: no density, no convolution, no law of ``S_N``.
    """
    m1 = _one_jump_moments(kmax)
    cur = np.zeros(kmax + 1)
    cur[0] = 1.0                      # S_0 = 0
    w = _poisson_w(nmax, T)
    tot = w[0] * cur.copy()
    for n in range(1, int(nmax) + 1):
        nxt = np.zeros(kmax + 1)
        for k in range(kmax + 1):
            acc = 0.0
            for j in range(k + 1):
                acc += math.comb(k, j) * cur[j] * m1[k - j]
            nxt[k] = acc
        cur = nxt
        tot += w[n] * cur
    return tot


def _leg_monomials(deg):
    """Monomial coefficients of the Legendre polynomials ``P_0..P_deg``."""
    polys = [np.array([1.0]), np.array([0.0, 1.0])]
    for k in range(1, deg):
        shifted = np.concatenate([[0.0], polys[k]])
        nxt = ((2 * k + 1) * shifted
               - k * np.concatenate([polys[k - 1],
                                     np.zeros(len(shifted) - len(polys[k - 1]))]))
        polys.append(nxt / (k + 1.0))
    return polys[: deg + 1]


def _basis_means(deg, s_hi, mom):
    """``E[P_k(2 S_N / s_hi - 1)]`` for k = 0..deg, from the raw moments.

    ``x = a s + b`` with ``a = 2/s_hi, b = -1``, so a monomial ``x^j`` expands
    binomially into powers of ``s`` and the expectation is a dot product with
    ``mom``. Exact.
    """
    a, b = 2.0 / s_hi, -1.0
    out = np.zeros(deg + 1)
    for k, c in enumerate(_leg_monomials(deg)):
        acc = 0.0
        for j, cj in enumerate(c):
            if cj == 0.0:
                continue
            for i in range(j + 1):
                acc += cj * math.comb(j, i) * a ** i * b ** (j - i) * mom[i]
        out[k] = acc
    return out


def _design(s, deg, s_hi):
    """Legendre design matrix in the scaled jump sum, columns 1..deg (no intercept
    column: the control variate is a MEAN-ZERO correction and the intercept would
    make the regression singular against it)."""
    x = np.clip(2.0 * np.asarray(s, dtype=float) / s_hi - 1.0, -1.0, 1.0)
    cols = [np.ones_like(x), x]
    for k in range(1, deg):
        cols.append(((2 * k + 1) * x * cols[k] - k * cols[k - 1]) / (k + 1.0))
    return np.column_stack(cols[: deg + 1])


# The jump sum reaches about 3.4 at 400k paths while the basis is scaled by 12.8 --
# the smallest multiple of (LO + SCALE) whose Poisson tail is under 1e-12, so that the
# Legendre argument never leaves [-1, 1] on the paths carrying the tail. The basis is
# therefore evaluated on a narrow slice of its own domain and its columns are nearly
# collinear: cond(A) runs 1.6e+09 at degree 8 and 7.5e+15 at degree 20.
#
# That is left alone ON PURPOSE, and the reasoning is the opposite of batch 11's.
# There an ill-conditioned solve had to be REFUSED, because it entered a GAIN RATIO
# and a singular fit reported 1.1e+07x it had not earned. Here the fitted coefficients
# enter an estimator whose correction has EXACT means, so the correction is unbiased
# for any coefficient vector whatsoever and a bad fit can only cost variance. What a
# bad fit does cost is a finite-sample bias through the coefficients' correlation with
# the sample they were fitted on -- and that bias IS the phenomenon this entry is built
# around, so suppressing it by refusing degrees would delete the measurement. The SVD
# truncation inside `lstsq` is the only guard, exactly as in the probe this ladder
# reproduces.
_RCOND = None


def _cv_estimate(s, g, deg, s_hi, mom):
    """Control-variate estimate of ``E[g(S_N)]`` at a fixed degree.

    ``mean(g) - c . (mean(basis) - E[basis])`` with the coefficients from an ordinary
    least squares fit of ``g`` on the basis. Every ``E[basis]`` is exact, so the
    correction is unbiased for any ``c``; the fit only controls the variance -- and,
    past the degree the fit can support, the BIAS in its own coefficients.
    """
    Phi = _design(s, deg, s_hi)
    exact = _basis_means(deg, s_hi, mom)
    A = Phi[:, 1:]
    if A.shape[1] == 0:
        return float(np.mean(g)), None
    c, *_ = np.linalg.lstsq(A - A.mean(axis=0), g - g.mean(), rcond=_RCOND)
    corr = (A.mean(axis=0) - exact[1:]) @ c
    return float(np.mean(g) - corr), c


def _strat_beta(rng, rows, cols):
    u = (np.arange(rows)[:, None] + rng.random((rows, cols))) / rows
    for c in range(cols):
        rng.shuffle(u[:, c])
    lo_, hi_ = np.zeros_like(u), np.ones_like(u)
    for _ in range(60):
        mid = 0.5 * (lo_ + hi_)
        cdf = mid ** 2 * (15.0 + mid * (-40.0 + mid * (45.0 + mid
                                                       * (-24.0 + 5.0 * mid))))
        gt = cdf > u
        hi_ = np.where(gt, mid, hi_)
        lo_ = np.where(gt, lo_, mid)
    return 0.5 * (lo_ + hi_)


def _count_moments(kmax, k):
    m1 = _one_jump_moments(kmax)
    cur = np.zeros(kmax + 1)
    cur[0] = 1.0
    for _ in range(k):
        nxt = np.zeros(kmax + 1)
        for m in range(kmax + 1):
            acc = 0.0
            for j in range(m + 1):
                acc += math.comb(m, j) * cur[j] * m1[m - j]
            nxt[m] = acc
        cur = nxt
    return cur


_DEGREES = (1, 2, 3, 5, 8, 12)


def _pick_degree(s, g):
    """Two-fold out-of-sample degree choice -- no reference value anywhere."""
    n = len(s)
    half = n // 2
    if half < 8:
        return 1
    best, best_score = 1, None
    for deg in _DEGREES:
        if deg + 2 > half:
            break
        score = 0.0
        for a_, b_ in ((slice(0, half), slice(half, n)),
                       (slice(half, n), slice(0, half))):
            A = _design(s[a_], deg, 12.8)[:, 1:]
            B = _design(s[b_], deg, 12.8)[:, 1:]
            c, *_ = np.linalg.lstsq(A - A.mean(axis=0), g[a_] - g[a_].mean(),
                                    rcond=_RCOND)
            resid = (g[b_] - g[b_].mean()) - (B - B.mean(axis=0)) @ c
            score += float(np.var(resid))
        if best_score is None or score < best_score:
            best, best_score = deg, score
    return best


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    n = int(num_paths)
    nmax = 16
    w = _poisson_w(nmax, T)
    mj = LO + SCALE * A_SH / (A_SH + B_SH)
    vj = SCALE ** 2 * A_SH * B_SH / ((A_SH + B_SH) ** 2 * (A_SH + B_SH + 1.0))
    spread = np.array([0.0] + [abs(float(_cond_probit(k * mj + math.sqrt(k * vj), T))
                                   - float(_cond_probit(k * mj - math.sqrt(k * vj), T)))
                               for k in range(1, nmax + 1)])
    share = w * spread
    if share.sum() <= 0.0:
        share = w.copy()
    share = share / share.sum()
    tot = w[0] * float(_cond_probit(0.0, T))
    for k in range(1, nmax + 1):
        per = int(max(64, round(n * share[k])))
        j = (LO + SCALE * _strat_beta(rng, per, k)).sum(axis=1)
        g = _cond_probit(j, T)
        deg = _pick_degree(j, g)
        mom = _count_moments(deg, k)
        v, _c = _cv_estimate(j, g, deg, 12.8, mom)
        tot += w[k] * (float(g.mean()) if v is None else v)
    tot += (1.0 - w.sum()) * float(_cond_probit(nmax * mj, T))
    xx, aa = _state(n, T, rng)
    return _pack(xx, aa, tot)
