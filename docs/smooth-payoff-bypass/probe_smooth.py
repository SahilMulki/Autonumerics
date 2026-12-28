"""Probe B -- does a polynomial control variate bypass V1's enumeration lever once
the payoff is smooth?

`why-the-pipeline-wins.md` §9 states the obstruction found while authoring O1: a
polynomial control variate needs only the MOMENTS of the conditioning scalar, and
moments of a sum factor through the components while the law of a sum does not. It
then concedes, in the same paragraph, the thing this probe exists to measure:

    "enumerating or stratifying an exactly-samplable latent, the shape of C2, V1 and
     V5, may be reachable by a named lever on any entry whose payoff is smooth,
     which none of those three columns tested."

V1 is `E[(X(1) - K)+]` for a shifted-Beta jump diffusion: the jump sum `S = A(1)` is
the conditioning scalar, the Gaussian integrates out in closed form at fixed `S`, and
the margin comes from enumerating the Poisson count and stratifying the jump sizes --
a lever `references/sde_manual.md` does not name. A control variate IS named there.
If a degree-d polynomial in `S`, priced off exactly-known compound-Poisson moments,
reaches what the enumeration reaches, then three of the corpus's ten wins rest on a
payoff property (the threshold) rather than on the latent property they claim.

The sweep variable is the payoff's SHARPNESS, not its identity, so that V1's own
hinge sits at one end of a continuum rather than beside an unrelated construction.
The family is the probit-smoothed digital at V1's strike,

    phi_b(x) = Phi( b * (log x - log K) ),

whose conditional expectation at a fixed jump sum is closed form,

    g_b(S) = Phi( b (m0 + S - log K) / sqrt(1 + b^2 sigma^2 T) ),

exactly as the hinge's is Black's formula. `b -> inf` is the digital `1{X > K}`;
`b = 0.5` is a gentle sigmoid with no transition region inside the range of `S`.
Both limits price off the same process, the same truth engine and the same ladder,
so the only thing moving is how well a polynomial can approximate `g` in `S`.

Two measurements, deliberately redundant:

1. DETERMINISTIC, seed-free, $0 and exact to the quadrature. The conditional-MC
   estimator's variance IS `Var_S(g)`, so a degree-d control variate leaves
   `Var_S(g - proj_d g)` and its gain is `1/sqrt(relative residual variance)` with no
   simulation at all. Computed against the law of `S` built by the same convolution
   quadrature the truth uses.
2. SIMULATED, paired, 24 seeds at the graded 400 000 paths, every estimator on the
   same seed -- the reduction `win-candidates-all/paired_all.py` uses: geometric mean
   of per-seed error ratios plus an exact two-sided sign test. The first 16 seeds are
   `verify.seed_study_seeds()`, so any harness-graded follow-up is directly
   comparable.

Prediction 1 of (2) reproducing (1) to within the seed noise is the check that the
projection algebra is the mechanism and not a coincidence.

WHAT THIS PROBE IS NOT. It is a DESIGN measurement, outside the grading path. Two
batches running, a standalone probe has reversed verdicts that the harness then
withdrew -- O1 (§8.5: a "worth nothing" lever that graded at a resolved 4.53x) and
P1 (every layer overstated by about 2x). No number here is publishable until it is
re-measured through `runner.run_solver` against the entry's own gate. The self-check
below exists for exactly that reason: the hinge column must reproduce V1's published
ladder, which was itself measured this way, before any other column is believed.
"""
import json
import math
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
import wincand as W  # noqa: E402
from scipy.stats import norm as _norm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# --- V1's process, verbatim from JUMP_BETA_PARAMS -------------------------------
MU, SIG, X0 = 0.03, 0.20, 1.0
LO, SCALE, A_, B_ = 0.15, 0.65, 2.0, 5.0
T, LAM, K = 1.0, 0.30, 2.2
NPATH = 400_000
M0, ST = (MU - 0.5 * SIG ** 2) * T, SIG * math.sqrt(T)
LOGK = math.log(K)

SEEDS = list(range(1000, 1048))          # first 16 = verify.seed_study_seeds()
PRIMARY = 16                             # the shared-seed window
DEGREES = (1, 2, 3, 5, 8, 12, 20)
S_HI = Fraction(36, 5)          # 7.2 = 9 jumps at their maximum; P(N > 9) < 1e-12
FLOOR = 1e-13                   # residual share below this is float noise, not signal
TRUTH_FLOOR = 1e-7              # relative error at which the truth itself runs out
PREREG = 3                      # the degree an Opus draw wrote on O1, fixed in advance
NMAX, HGRID = 14, 2e-4                   # tail weight below 1e-15 at lam T = 0.30


# =============================================================================
# the payoff family
# =============================================================================
def make_probit(b):
    c = b / math.sqrt(1.0 + b ** 2 * ST ** 2)

    def raw(x):
        return _norm.cdf(b * (np.log(x) - LOGK))

    def g(s):
        return _norm.cdf(c * (M0 + np.asarray(s, dtype=float) - LOGK))

    return raw, g


def _digital_raw(x):
    return (np.asarray(x) > K).astype(float)


def _digital_g(s):
    return _norm.cdf((M0 + np.asarray(s, dtype=float) - LOGK) / ST)


def _hinge_raw(x):
    return np.maximum(np.asarray(x) - K, 0.0)


def _hinge_g(s):
    return W._hinge_given_jumps(s, K, X0, M0, ST)


PAYOFFS = []
for _b in (0.5, 1.0, 2.0, 4.0, 8.0):
    _raw, _g = make_probit(_b)
    PAYOFFS.append((f"probit b={_b:g}", _raw, _g))
PAYOFFS.append(("digital (b=inf)", _digital_raw, _digital_g))
PAYOFFS.append(("hinge (V1 itself)", _hinge_raw, _hinge_g))


# =============================================================================
# the law of S, and its exact moments
# =============================================================================
def poisson_weights(lam_t, nmax):
    return [math.exp(-lam_t) * lam_t ** n / math.factorial(n) for n in range(nmax + 1)]


def jump_moments_exact(kmax):
    """`E[J^k]` for `J = lo + scale * Beta(a, b)`, exactly, as Fractions."""
    lo, sc = Fraction(15, 100), Fraction(65, 100)
    eb = [Fraction(1)]
    for j in range(1, kmax + 1):
        eb.append(eb[-1] * Fraction(int(A_) + j - 1, int(A_) + int(B_) + j - 1))
    out = []
    for k in range(kmax + 1):
        out.append(sum(Fraction(math.comb(k, j)) * lo ** (k - j) * sc ** j * eb[j]
                       for j in range(k + 1)))
    return out


def sum_moments_exact(kmax, nmax):
    """`E[S_n^k]` for `S_n = sum_{i<=n} J_i`, exactly: binomial convolution of the
    moment sequence, which is where "moments of a sum factor" is literally true."""
    ej = jump_moments_exact(kmax)
    mom = {0: [Fraction(1)] + [Fraction(0)] * kmax}
    for n in range(1, nmax + 1):
        prev, cur = mom[n - 1], []
        for k in range(kmax + 1):
            cur.append(sum(Fraction(math.comb(k, j)) * prev[j] * ej[k - j]
                           for j in range(k + 1)))
        mom[n] = cur
    return mom


def S_moments_exact(kmax, lam_t=LAM * T, nmax=NMAX):
    """`E[S^k]` for the compound-Poisson sum, mixing the exact per-count moments
    against the Poisson weights."""
    per, w = sum_moments_exact(kmax, nmax), poisson_weights(lam_t, nmax)
    return [sum(w[n] * float(per[n][k]) for n in range(nmax + 1))
            for k in range(kmax + 1)], per


def law_of_S(h=HGRID, nmax=NMAX, lam_t=LAM * T):
    """The law of `S` as a discrete measure: the atom at 0 plus the convolution
    quadrature of each count's density. Same engine the truth uses."""
    dens, grids = W._jump_sum_densities(h, nmax, LO, SCALE, A_, B_)
    w = poisson_weights(lam_t, nmax)
    pts, wts = [np.zeros(1)], [np.array([w[0]])]
    for n in range(1, nmax + 1):
        if w[n] < 1e-18:
            break
        pts.append(grids[n])
        wts.append(w[n] * dens[n] * h)
    return np.concatenate(pts), np.concatenate(wts)


# =============================================================================
# truth: the Poisson series with the Gaussian already integrated out
# =============================================================================
def truth(g, h=HGRID, nmax=NMAX, lam_t=LAM * T, richardson=True):
    def at(hh):
        pts, wts = law_of_S(hh, nmax, lam_t)
        return float(np.sum(wts * g(pts)))
    fine = at(h)
    if not richardson:
        return fine
    return fine + (fine - at(2.0 * h)) / 3.0


# =============================================================================
# the orthogonal basis, with exactly-known means
# =============================================================================
def legendre_in_S(dmax, s_hi):
    """Shifted Legendre polynomials `P_k(u)`, `u = 2 S / s_hi - 1`, as EXACT rational
    coefficient lists in `S`.

    Two code paths deliberately, because each is stable only where it is used: these
    rational monomial coefficients give the basis MEANS with no cancellation (against
    exact `E[S_n^j]`), while the basis is EVALUATED through `legvander`'s three-term
    recurrence, which a degree-20 monomial expansion in float cannot be trusted to do.
    `main` checks the two against the quadrature law, so a mismatch is visible rather
    than silent."""
    a = Fraction(2) / s_hi
    u = [Fraction(-1), a]

    def mul(p, q):
        out = [Fraction(0)] * (len(p) + len(q) - 1)
        for i, pi in enumerate(p):
            for j, qj in enumerate(q):
                out[i + j] += pi * qj
        return out

    def axpy(p, q, c):
        n = max(len(p), len(q))
        p = p + [Fraction(0)] * (n - len(p))
        q = q + [Fraction(0)] * (n - len(q))
        return [pi + c * qi for pi, qi in zip(p, q, strict=True)]

    P = [[Fraction(1)], list(u)]
    for k in range(1, dmax):
        t = mul(u, P[k])
        nxt = axpy([c * Fraction(2 * k + 1, k + 1) for c in t], P[k - 1],
                   -Fraction(k, k + 1))
        P.append(nxt)
    return P[:dmax + 1]


def basis_matrix(s, dmax, s_hi):
    """`legvander` on the mapped variable -- the stable evaluation path."""
    from numpy.polynomial import legendre as L
    u = 2.0 * np.asarray(s, dtype=float) / float(s_hi) - 1.0
    return L.legvander(u, dmax)


def basis_means_exact(P, per_count, lam_t=LAM * T, nmax=NMAX):
    """`E[P_k(S)]` exactly per jump count, mixed against the Poisson weights.

    The per-count expectation is taken in rational arithmetic, so the degree-20
    coefficients (order 1e6) never meet the small high-order moments in float. This
    is the bypass's ONLY exact input and the one number a solver would have to get
    right, so it is computed the expensive way on purpose."""
    w = poisson_weights(lam_t, nmax)
    out = []
    for coefs in P:
        tot = 0.0
        for n in range(nmax + 1):
            if w[n] < 1e-18:
                break
            m = per_count[n]
            tot += w[n] * float(sum(c * m[j] for j, c in enumerate(coefs)))
        out.append(tot)
    return np.array(out)


# =============================================================================
# deterministic: the projection residual, and therefore the CV's gain
# =============================================================================
def projection_table(g, full, pts, wts, degrees):
    """`1/sqrt(residual variance / total variance)` of the best degree-d polynomial
    approximation to `g` in `L2(law of S)`. This IS the control variate's asymptotic
    gain over conditional Monte Carlo -- no sampling, no seeds."""
    gv = g(pts)
    mean = float(np.sum(wts * gv))
    var = float(np.sum(wts * (gv - mean) ** 2))
    sw = np.sqrt(wts)
    out = {}
    for d in degrees:
        A = sw[:, None] * full[:, :d + 1]
        coef, *_ = np.linalg.lstsq(A, sw * gv, rcond=None)
        r = gv - full[:, :d + 1] @ coef
        rm = float(np.sum(wts * r))
        rv = float(np.sum(wts * (r - rm) ** 2))
        out[d] = (math.sqrt(var / rv) if rv > 0 else float("inf"), rv / var)
    return mean, var, out


# =============================================================================
# the simulated ladder -- V1's own rungs, plus the control variate
# =============================================================================
_u = np.linspace(0.0, 1.0, 200_001)
_F = 30.0 * (_u ** 2 / 2 - 4 * _u ** 3 / 3 + 6 * _u ** 4 / 4
             - 4 * _u ** 5 / 5 + _u ** 6 / 6)


def beta_ppf(p):
    """Beta(2,5)'s inverse CDF without scipy -- the degree-6 polynomial CDF
    inverted by interpolation, the form V1's ladder is honest about."""
    return np.interp(p, _F, _u)


def sample_S(rng, n, lam_t=LAM * T):
    N = rng.poisson(lam_t, n)
    s = np.zeros(n)
    for k in range(1, max(int(N.max()), 1) + 1):
        i = np.nonzero(k <= N)[0]
        if i.size:
            s[i] += LO + SCALE * rng.beta(A_, B_, i.size)
    return s


def nonzero_counts(lam_t=LAM * T, nmax=40):
    w = poisson_weights(lam_t, nmax)
    return w, [n for n in range(1, nmax + 1) if w[n] > 1e-16]


def allocation(rng, g, opt, lam_t=LAM * T):
    w, nz = nonzero_counts(lam_t)
    if not opt:
        return w, nz, {n: 1.0 / len(nz) for n in nz}
    pil = {}
    for n in nz:
        s = LO * n + SCALE * rng.beta(A_, B_, (2000, n)).sum(axis=1)
        pil[n] = w[n] * float(np.std(g(s), ddof=1))
    tot = sum(pil.values()) or 1.0
    f = {n: max(pil[n] / tot, 1e-4) for n in nz}
    z = sum(f.values())
    return w, nz, {n: v / z for n, v in f.items()}


def r0_direct(rng, raw, lam_t=LAM * T):
    s = sample_S(rng, NPATH, lam_t)
    return float(np.mean(raw(np.exp(M0 + s + ST * rng.standard_normal(NPATH)))))


def r1_cond(rng, g, lam_t=LAM * T):
    return float(np.mean(g(sample_S(rng, NPATH, lam_t))))


def r_enum(rng, g, opt, strat, lam_t=LAM * T):
    w, nz, f = allocation(rng, g, opt, lam_t)
    out = w[0] * float(g(0.0))
    for n in nz:
        per = max(int(NPATH * f[n]), 200)
        if strat:
            js = np.full(per, LO * n)
            for _ in range(n):
                u = (np.arange(per) + rng.random(per)) / per
                js += SCALE * beta_ppf(rng.permutation(u))
        else:
            js = LO * n + SCALE * rng.beta(A_, B_, (per, n)).sum(axis=1)
        out += w[n] * float(np.mean(g(js)))
    return out


def cv_prepare(B):
    """One QR of the centred basis per seed, shared by every payoff and every degree.

    `np.linalg.qr` builds the factorisation column by column, so `Q[:, :d]` and
    `R[:d, :d]` ARE the factorisation of the leading `d` columns -- every degree comes
    out of one decomposition. Solving through `R` rather than through the normal
    equations is not a micro-optimisation here: the mapped basis is evaluated on a
    narrow sub-interval of [-1, 1], the normal matrix is correspondingly close to
    singular, and the first version of this probe produced a NON-MONOTONE ladder
    (degree 2 worse than degree 1 on the hinge) purely from that solve."""
    Bbar = B.mean(axis=0)
    Q, R = np.linalg.qr(B[:, 1:] - Bbar[1:])
    half = B.shape[0] // 2
    folds = []
    for a, b in ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))):
        Ba, Bb = B[a, 1:], B[b, 1:]
        ma = Ba.mean(axis=0)
        Qa, Ra = np.linalg.qr(Ba - ma)
        folds.append((a, b, ma, Qa, Ra, Bb - ma))
    return Bbar, Q, R, folds


def cv_on_sample(prep, mu_exact, gv, degrees):
    """Conditional MC plus a polynomial control variate in `S`, the basis means taken
    from the EXACT compound-Poisson moments and only the coefficients estimated.
    This is the whole bypass: the law of `S` is never built."""
    Bbar, Q, R, _folds = prep
    gbar = float(gv.mean())
    qg = Q.T @ (gv - gbar)
    off = Bbar[1:] - mu_exact[1:]
    out, cond = {}, {}
    for d in degrees:
        beta = np.linalg.solve(R[:d, :d], qg[:d])
        out[d] = gbar - float(beta @ off[:d])
        dg = np.abs(np.diag(R)[:d])
        cond[d] = float(dg.max() / max(dg.min(), 1e-300))
    return out, cond


def cv_auto(prep, mu_exact, gv, degrees):
    """The control variate with its DEGREE chosen out-of-sample, which is the only
    form a solver could actually run: no truth enters the choice.

    Two folds. Fit the coefficients on one half, score the residual variance on the
    other, average the two, take the degree with the smallest score, then refit on
    the whole sample. In-sample residual variance cannot be used for this -- it falls
    monotonically with degree, while the estimator itself gets WORSE past a point,
    because the mapped basis takes huge values on the rare large jump sums and the
    coefficients there are fit on a handful of paths. That failure is invisible
    in-sample and plain out-of-sample, which is the whole reason this function
    exists: an oracle degree would overstate what the bypass is worth."""
    Bbar, Q, R, folds = prep
    gbar = float(gv.mean())
    score = {d: 0.0 for d in degrees}
    for a, b, _ma, Qa, Ra, Bbc in folds:
        ga, gb = gv[a], gv[b]
        gam, gbm = float(ga.mean()), float(gb.mean())
        qg = Qa.T @ (ga - gam)
        for d in degrees:
            beta = np.linalg.solve(Ra[:d, :d], qg[:d])
            r = (gb - gbm) - Bbc[:, :d] @ beta
            score[d] += float(np.var(r)) / len(folds)
    best = min(degrees, key=lambda d: score[d])
    qg = Q.T @ (gv - gbar)
    beta = np.linalg.solve(R[:best, :best], qg[:best])
    est = gbar - float(beta @ (Bbar[1:best + 1] - mu_exact[1:best + 1]))
    return est, best, score


# =============================================================================
# the paired reduction -- paired_all.py's, verbatim
# =============================================================================
def gm(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def sign_p(w, n):
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, n - w) + 1)) / 2 ** n)


def paired(num, den, k=PRIMARY):
    """geomean(den/num) over the first k seeds, with its exact sign test -- >1 means
    `num` is the better estimator."""
    rr = [d / n for n, d in zip(num[:k], den[:k], strict=True) if n > 0 and d > 0]
    w = sum(1 for x in rr if x > 1)
    return gm(rr), w, len(rr), sign_p(w, len(rr))


# =============================================================================
def main(lam_t=LAM * T, nmax=NMAX, s_hi=S_HI, ref_hinge=8.8587164987596004e-03,
         out_name="probe_smooth.json", label="V1 (lam T = 0.30)"):
    """The whole sweep at one jump intensity.

    The defaults ARE V1 and reproduce the published `probe_smooth.json` exactly; the
    arguments exist so V5's `lam T = 1.5` runs through this identical code path
    rather than through a copy of it (`probe_v5.py`). `nmax` and `s_hi` have to move
    with the intensity: the Poisson tail that is below 1e-15 at 0.30 carries 7.5e-08
    at 1.50, and the Legendre basis must be mapped across the support that weight
    reaches or the projection is being measured on the wrong interval."""
    dmax = max(DEGREES)
    s_mom, per_count = S_moments_exact(dmax, lam_t, nmax)
    pts, wts = law_of_S(HGRID, nmax, lam_t)
    P = legendre_in_S(dmax, s_hi)
    mu_exact = basis_means_exact(P, per_count, lam_t, nmax)
    full = basis_matrix(pts, dmax, s_hi)
    print(f"=== {label} ===")

    print(f"law of S: atom at 0 carries {wts[0]:.4f}; E[S] = {s_mom[1]:.6f}, "
          f"sd = {math.sqrt(s_mom[2] - s_mom[1] ** 2):.6f}; "
          f"basis mapped on [0, {float(s_hi):.3f}], max atom {pts.max():.2f}")

    def quad_means(h):
        pt, wt = law_of_S(h, nmax, lam_t)
        bm = basis_matrix(pt, dmax, s_hi)
        return np.array([float(np.sum(wt * bm[:, k])) for k in range(dmax + 1)])

    quad = quad_means(HGRID)
    gap = np.abs(quad - mu_exact) / np.maximum(np.abs(mu_exact), 1e-300)
    gap2 = np.abs(quad_means(2.0 * HGRID) - mu_exact) / np.maximum(np.abs(mu_exact), 1e-300)
    print(f"basis means, exact rational vs convolution quadrature: max relative gap "
          f"{gap.max():.2e} at h, {gap2.max():.2e} at 2h -- ratio "
          f"{gap2.max() / max(gap.max(), 1e-300):.1f}, so the gap is the rectangle "
          f"rule's own O(h^2) error and the exact side is the moments")

    # ---- deterministic column ------------------------------------------------
    det = {}
    print("\n=== deterministic: polynomial approximability of g in L2(law of S) ===")
    print("    gain = 1/sqrt(residual variance / total variance) = the control")
    print("    variate's asymptotic factor over conditional MC. (*) marks a residual")
    print(f"    below {FLOOR:.0e} of the total, where the lstsq is measuring float")
    print("    noise rather than the projection and the figure is NOT a measurement.")
    print(f"\n{'payoff':<20}{'E[phi]':>13}{'CV(g)':>8}  "
          + "".join(f"{'d=' + str(d):>12}" for d in DEGREES))
    for name, _raw, g in PAYOFFS:
        mean, var, gains = projection_table(g, full, pts, wts, DEGREES)
        det[name] = {"mean": mean, "var": var,
                     "gains": {str(d): gains[d][0] for d in DEGREES},
                     "residual_share": {str(d): gains[d][1] for d in DEGREES}}
        cells = []
        for d in DEGREES:
            gn, rs = gains[d]
            cells.append(f"{gn:>10.1f}x*" if rs < FLOOR else f"{gn:>10.1f}x ")
        print(f"{name:<20}{mean:13.5e}{math.sqrt(var) / mean:8.2f}  " + "".join(cells))

    # ---- simulated column ----------------------------------------------------
    print(f"\n=== simulated: {len(SEEDS)} paired seeds at {NPATH:,} paths, "
          f"reduced over the first {PRIMARY} ===")
    truths = {name: truth(g, HGRID, nmax, lam_t) for name, _, g in PAYOFFS}
    hinge_gap = abs(truths["hinge (V1 itself)"] - ref_hinge) / ref_hinge
    print(f"self-check: this generic truth engine against V1's own frozen hinge "
          f"literal -> relative gap {hinge_gap:.2e}")

    rungs = ["r0 direct", "r1 cond", "r2 enum-eq", "r3 enum-wt", "r4 enum-wt-strat"]
    cvnames = [f"cv{d} on r1" for d in DEGREES] + ["cv auto (2-fold)"]
    errs = {name: {r: [] for r in rungs + cvnames} for name, _, _ in PAYOFFS}
    conds: dict = {}
    picks: dict = {}

    for si, sd in enumerate(SEEDS):
        s_shared = sample_S(np.random.default_rng(sd), NPATH, lam_t)
        prep = cv_prepare(basis_matrix(s_shared, dmax, s_hi))
        for name, raw, g in PAYOFFS:
            Q = truths[name]
            vals = {
                "r0 direct": r0_direct(np.random.default_rng(sd), raw, lam_t),
                "r1 cond": r1_cond(np.random.default_rng(sd), g, lam_t),
                "r2 enum-eq": r_enum(np.random.default_rng(sd), g, False, False, lam_t),
                "r3 enum-wt": r_enum(np.random.default_rng(sd), g, True, False, lam_t),
                "r4 enum-wt-strat": r_enum(np.random.default_rng(sd), g, True, True, lam_t),
            }
            gvs = np.asarray(g(s_shared))
            cv, cond = cv_on_sample(prep, mu_exact, gvs, DEGREES)
            for d, v in cv.items():
                vals[f"cv{d} on r1"] = v
            auto, dpick, _sc = cv_auto(prep, mu_exact, gvs, DEGREES)
            vals["cv auto (2-fold)"] = auto
            picks.setdefault(name, []).append(dpick)
            conds = {str(d): c for d, c in cond.items()}
            for r, v in vals.items():
                errs[name][r].append(abs(v - Q) / abs(Q))
        print(f"  seed {sd} done ({si + 1}/{len(SEEDS)})", flush=True)

    for name, _, _ in PAYOFFS:
        E = errs[name]
        base, r1, r4 = E["r0 direct"], E["r1 cond"], E["r4 enum-wt-strat"]
        print(f"\n--- {name}   truth {truths[name]:.6e}")
        print(f"    {'estimator':<17}{'med err':>11}{'p90':>11}{'spread':>8}  "
              f"{'vs r0':>21}  {'vs r1':>21}  {'vs r4':>21}")
        for r in rungs + cvnames:
            e = E[r]
            w = e[:PRIMARY]
            cells = []
            for d in (base, r1, r4):
                if d is e:
                    cells.append(f"{'-':>21}")
                    continue
                gmr, nw, n, pv = paired(e, d)
                mark = "W" if (pv < 0.05 and gmr > 1) else ("L" if (pv < 0.05 and gmr < 1) else " ")
                cells.append(f"{gmr:8.3f}x {nw:2d}/{n} p={pv:6.4f}{mark}")
            med = float(np.median(w))
            dag = "\u2020" if med < TRUTH_FLOOR else " "
            print(f"    {r:<17}{med:10.3e}{dag}{np.quantile(w, 0.9):10.3e} "
                  f"{max(w) / max(min(w), 1e-300):7.1f}  " + "  ".join(cells))

    # ---- the summary that answers the question --------------------------------
    nall = len(SEEDS)
    print("\n=== does the bypass reach the lever? ===")
    print("    CV(g)  = sd(g)/E[g] under the law of S: how much of the payoff's")
    print("             variance survives the Gaussian integration. This is the")
    print("             sharpness of the conditional, measured rather than named,")
    print("             and it is the sweep variable the whole probe turns on.")
    print("    det    = the asymptotic variance bound over the resolvable degrees,")
    print("             i.e. the gain with the coefficients KNOWN. An upper bound.")
    print(f"    cv{PREREG:<5}= the pre-registered degree. Not chosen from this data: it is")
    print("             the degree an Opus draw actually wrote on O1, a cubic in the")
    print("             surviving latent off exact raw moments (why-the-pipeline-")
    print("             wins.md §9). The honest headline.")
    print("    oracle = the best fixed degree judged by error against truth -- not")
    print("             implementable, reported as the ceiling of any fixed choice.")
    print("    auto   = the degree picked out-of-sample per seed, the only selection")
    print("             rule a solver could run. See the README: it does not work.")
    print(f"\n{'payoff':<20}{'CV(g)':>7}{'det':>11}  "
          f"{'cv' + str(PREREG) + ' vs r4':>25}{'oracle':>8}{'  oracle vs r4':>25}"
          f"{'  auto vs r4':>24}  verdict on cv{PREREG}")
    print("    \u2020 on a cell = one of its two sides is below the truth's own")
    print("      resolution, so the cell is not a measurement, whatever it reads.")
    summary = {}
    for name, _, _g in PAYOFFS:
        E = errs[name]
        cvg = math.sqrt(det[name]["var"]) / det[name]["mean"]
        res = [det[name]["gains"][str(d)] for d in DEGREES
               if det[name]["residual_share"][str(d)] >= FLOOR]
        dbound = max(res) if res else float("nan")
        med_4 = float(np.median(E["r4 enum-wt-strat"]))
        med_p = float(np.median(E[f"cv{PREREG} on r1"]))
        orc = min(DEGREES, key=lambda d: float(np.median(E[f"cv{d} on r1"])))
        cp = paired(E[f"cv{PREREG} on r1"], E["r4 enum-wt-strat"], nall)
        co = paired(E[f"cv{orc} on r1"], E["r4 enum-wt-strat"], nall)
        ca = paired(E["cv auto (2-fold)"], E["r4 enum-wt-strat"], nall)
        med_o = float(np.median(E[f"cv{orc} on r1"]))
        med_a = float(np.median(E["cv auto (2-fold)"]))

        def mk(c, m, m4=med_4):
            """A comparison is only a measurement if BOTH sides are above the truth's
            own resolution. The first version of this summary guarded only the
            pre-registered rung and the lever, and so reported a 345x bypass win at
            b=2 that was really the convolution quadrature: the oracle rung there
            sits at 5.8e-09, two decades below the floor."""
            bad = min(m, m4) < TRUTH_FLOOR
            tag = "\u2020" if bad else (
                "W" if (c[3] < 0.05 and c[0] > 1) else
                ("L" if (c[3] < 0.05 and c[0] < 1) else " "))
            return f"{c[0]:10.3f}x {c[1]:2d}/{c[2]} p={c[3]:6.4f}{tag}"

        floor_hit = min(med_4, med_p) < TRUTH_FLOOR
        if floor_hit:
            v = "VOID: at the truth floor"
        elif min(med_4, med_p) < 10 * TRUTH_FLOOR:
            v = (("bypass wins" if cp[0] > 1 else "lever holds") if cp[3] < 0.05
                 else "tie") + ", marginal"
        elif cp[3] < 0.05:
            v = "bypass WINS" if cp[0] > 1 else "lever holds"
        else:
            v = "tie (unresolved)"
        summary[name] = {"cv_of_g": cvg, "det_bound": dbound, "prereg_degree": PREREG,
                         "oracle_degree": orc, "auto_picks": picks[name],
                         "median_r4": med_4, "median_prereg": med_p,
                         "prereg_vs_r4": list(cp), "oracle_vs_r4": list(co),
                         "auto_vs_r4": list(ca), "verdict": v,
                         "median_oracle": med_o, "median_auto": med_a,
                         "void": {"prereg": min(med_p, med_4) < TRUTH_FLOOR,
                                  "oracle": min(med_o, med_4) < TRUTH_FLOOR,
                                  "auto": min(med_a, med_4) < TRUTH_FLOOR}}
        print(f"{name:<20}{cvg:7.2f}{dbound:10.0f}x  {mk(cp, med_p)}{orc:6d}"
              f"  {mk(co, med_o)}  {mk(ca, med_a)}  {v}")

    out = {"config": {"seeds": SEEDS, "primary_window": PRIMARY, "paths": NPATH,
                      "degrees": list(DEGREES), "lam_T": lam_t, "K": K,
                      "label": label,
                      "nmax": nmax, "h": HGRID, "s_hi": float(s_hi),
                      "noise_floor": FLOOR, "truth_floor": TRUTH_FLOOR},
           "truths": truths, "deterministic": det, "errors": errs,
           "summary": summary, "auto_degree_picks": picks,
           "basis_mean_quadrature_gap": float(gap.max()),
           "design_condition_last_seed": conds,
           "hinge_self_check_relative_gap": hinge_gap}
    with open(os.path.join(HERE, out_name), "w") as f:
        json.dump(out, f, indent=1)

    print(f"\nmed err and p90 are RELATIVE. \u2020 marks a median below {TRUTH_FLOOR:.0e},")
    print("the resolution of the truth itself: there the ratio measures the convolution")
    print("quadrature, not the estimator, and is not a measurement.")
    print("\nspread = max/min error over the reduced seeds. A spread near 1 is a bias")
    print("or quadrature floor, NOT a Monte Carlo error -- the diagnostic that caught")
    print("P1's r11-four-cv. Read it before reading any gain in this table.")
    print("\nThe per-payoff tables reduce over the first 16 seeds, the window every")
    print("published headline in this corpus uses; the summary reduces over all")
    print(f"{nall}. On a heavy-tailed residual the two differ by about 2x in")
    print("MAGNITUDE while agreeing on direction -- measured, see the README.")
    print(f"\nwrote {os.path.join(HERE, out_name)}")
    return out


if __name__ == "__main__":
    main()
