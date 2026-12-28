"""Q2 feasibility: can a conditional expectation be made quadrature-resistant?

PROPOSAL UNDER TEST (docs/why-the-pipeline-wins.md, the Q2 bullet).  M1 won 10.102x
against the naked arm and died at 0.545x against the manual best-of-3 because ONE
one-shot draw integrated the second latent out by plain Gauss-Legendre.  Q2 proposes
to repair that: make the inner conditional an integrand "general-purpose quadrature
cannot shortcut -- a kink or an integrable singularity in the second variable, where
the exact route is a decomposition into pieces each of which has a closed form".

This probe asks whether such a construction EXISTS before any entry is authored, and
it is deliberately built on M1's own engine so the answer is in-family rather than
synthetic.  M1's process: GBM with sigma piecewise constant on four quarters,
sigma = s_lo + (s_hi - s_lo) * theta_k, theta ~ Kumaraswamy(2, 5) i.i.d. per quarter.
A = first-half integrated variance, B = second-half.

Three candidate non-smoothnesses, in increasing order of how much they should resist:

  FIXED    a jump at a known constant in ONE latent      1{theta_4 > t_c}
  SUM      a jump at a known constant in the SUM         1{B in [c_lo, c_hi]}
  SINGULAR an integrable algebraic singularity in B      |B - c|^(-1/4)

The point of SUM is geometric: a corridor on B = b(theta_3) + b(theta_4) is a pair of
DIAGONAL discontinuities in the (theta_3, theta_4) product domain, and a product rule
cannot split along a diagonal.  FIXED is the control -- an axis-aligned jump, which
splits for free -- and it is here to show the geometry is the mechanism rather than
the non-smoothness itself.

For each we measure, as a function of node count:

  generic   plain product-rule GL over the latents, indicator evaluated pointwise
  split     the same rule with the discontinuity located and the domain decomposed
  exact     the author's route (closed-form interval per outer node)

and we compare the generic rule's relative error against the gate a graded entry
could plausibly carry, to decide whether the shortcut M1 died to is actually blocked.

No model calls, no cost.  Run from anywhere:  uv run python <this file>
"""

import json
import os
import time

import numpy as np

T = 1.0
N_SEG = 4
S_LO, S_HI = 0.10, 0.60
KUM_A, KUM_B = 2.0, 5.0
MU, X0 = 0.03, 1.0
K_STRIKE = 1.45
A0 = 0.05
DSEG = T / N_SEG
F_FWD = X0 * np.exp(MU * T)


def _ndtr(x):
    from scipy.special import ndtr
    return ndtr(x)


def bs_call(v):
    """E[(F e^{vZ - v^2/2} - K)^+] elementwise; v = 0 allowed."""
    v = np.asarray(v, float)
    out = np.full(v.shape, max(F_FWD - K_STRIKE, 0.0), float)
    ok = v > 0.0
    if np.any(ok):
        d1 = (np.log(F_FWD / K_STRIKE) + 0.5 * v[ok] ** 2) / v[ok]
        out[ok] = F_FWD * _ndtr(d1) - K_STRIKE * _ndtr(d1 - v[ok])
    return out


def kum_pdf(th):
    return KUM_A * KUM_B * th ** (KUM_A - 1.0) * (1.0 - th ** KUM_A) ** (KUM_B - 1.0)


def kum_cdf(th):
    return 1.0 - (1.0 - np.clip(th, 0.0, 1.0) ** KUM_A) ** KUM_B


def kum_icdf(u):
    return (1.0 - (1.0 - u) ** (1.0 / KUM_B)) ** (1.0 / KUM_A)


def seg_var(th):
    """One quarter's variance contribution b(theta) = dseg * sigma(theta)^2."""
    return DSEG * (S_LO + (S_HI - S_LO) * np.asarray(th, float)) ** 2


def seg_var_inv(x):
    """theta such that b(theta) = x, for x in [b(0), b(1)]."""
    r = np.sqrt(np.clip(np.asarray(x, float) / DSEG, 0.0, None))
    return (r - S_LO) / (S_HI - S_LO)


B_MIN, B_MAX = float(seg_var(0.0)), float(seg_var(1.0))


def gl(n, lo=0.0, hi=1.0):
    x, w = np.polynomial.legendre.leggauss(int(n))
    half = 0.5 * (hi - lo)
    return lo + half * (x + 1.0), half * w


def theta_nodes(n):
    """GL nodes on (0,1) carrying the Kumaraswamy density as weight (M1's rule)."""
    th, w = gl(n)
    return th, w * kum_pdf(th)


def half_atoms(n):
    """Weighted atoms of a half-horizon variance (sum of two quarters)."""
    th, w = theta_nodes(n)
    s = seg_var(th)
    return (s[:, None] + s[None, :]).ravel(), (w[:, None] * w[None, :]).ravel()


# --------------------------------------------------------------------------
# The corridor construction: hinge = E[ 1{B in [c_lo, c_hi]} e^{-A/a0} BS(sqrt(A+B)) ]
#
# The A side is smooth and is treated identically by every route below, so the
# comparison isolates how each route handles the discontinuity in B.
# --------------------------------------------------------------------------

C_LO, C_HI = 0.030, 0.075


def a_side(n):
    """Weighted atoms of A with the damping already folded in."""
    at, wt = half_atoms(n)
    return at, wt * np.exp(-at / A0)


def _accum(a_at, a_wt, b_at, b_wt, chunk=4096):
    tot = 0.0
    for i in range(0, len(a_at), chunk):
        sl = slice(i, i + chunk)
        tot += float(a_wt[sl] @ bs_call(
            np.sqrt(a_at[sl][:, None] + b_at[None, :])) @ b_wt)
    return tot


def corridor_generic(n_a, n_b):
    """Plain product-rule GL over (theta_3, theta_4); indicator evaluated pointwise.

    This is the shortcut M1 died to, applied verbatim to the corridor payoff.
    """
    a_at, a_wt = a_side(n_a)
    b_at, b_wt = half_atoms(n_b)
    keep = (b_at >= C_LO) & (b_at <= C_HI)
    return _accum(a_at, a_wt, b_at[keep], b_wt[keep])


def _outer_breaks():
    """theta_3 values where the inner corridor interval changes which edge binds.

    For fixed b1 = b(theta_3) the inner interval is
    [max(C_LO - b1, B_MIN), min(C_HI - b1, B_MAX)], so the ACTIVE edge switches at
    b1 = C_LO - B_MIN and the interval empties at b1 = C_HI - B_MIN.  Those switches
    are kinks in theta_3; without splitting there the outer rule stalls near 1e-5,
    which is what a first version of this probe measured.
    """
    cand = [C_LO - B_MIN, C_HI - B_MAX, C_LO - B_MAX, C_HI - B_MIN]
    br = {0.0, 1.0}
    for b1 in cand:
        if B_MIN <= b1 <= B_MAX:
            br.add(float(seg_var_inv(b1)))
    return sorted(br)


def corridor_exact(n_a, n_b, n_in=None):
    """The author's route: solve the theta_4 interval in closed form per theta_3 node.

    For a fixed theta_3 the corridor {b(theta_3) + b(theta_4) in [C_LO, C_HI]} is an
    INTERVAL in theta_4 whose endpoints invert the monotone map b(.), so the inner
    rule integrates a smooth function over a smooth domain.  The outer theta_3 domain
    is split at :func:`_outer_breaks` so it, too, sees only smooth pieces -- both
    directions then converge spectrally.
    """
    n_in = n_b if n_in is None else n_in
    a_at, a_wt = a_side(n_a)
    br = _outer_breaks()
    at_all, wt_all = [], []
    for p0, p1 in zip(br[:-1], br[1:], strict=False):
        th3, x3 = gl(n_b, p0, p1)
        w3 = x3 * kum_pdf(th3)
        b1 = seg_var(th3)
        for j in range(len(th3)):
            lo_b = max(C_LO - b1[j], B_MIN)
            hi_b = min(C_HI - b1[j], B_MAX)
            if hi_b <= lo_b:
                continue
            t_lo, t_hi = float(seg_var_inv(lo_b)), float(seg_var_inv(hi_b))
            th4, x4 = gl(n_in, t_lo, t_hi)
            at_all.append(b1[j] + seg_var(th4))
            wt_all.append(w3[j] * x4 * kum_pdf(th4))
    b_at = np.concatenate(at_all)
    b_wt = np.concatenate(wt_all)
    return _accum(a_at, a_wt, b_at, b_wt)


def corridor_fixed_generic(n_a, n_b, t_c=0.5):
    """CONTROL: the same payoff with an AXIS-ALIGNED jump, 1{theta_4 > t_c}.

    Same amount of non-smoothness, different geometry: the discontinuity lies on a
    coordinate line, so a product rule meets it head-on but a solver splits it for
    free because the condition is written in the payoff itself.
    """
    a_at, a_wt = a_side(n_a)
    th, w = theta_nodes(n_b)
    s = seg_var(th)
    b_at = (s[:, None] + s[None, :]).ravel()
    b_wt = (w[:, None] * (w * (th > t_c))[None, :]).ravel()
    return _accum(a_at, a_wt, b_at, b_wt)


def corridor_fixed_split(n_a, n_b, t_c=0.5):
    """The free repair of the control: one subdivision at the known coordinate."""
    a_at, a_wt = a_side(n_a)
    th3, w3 = theta_nodes(n_b)
    th4, x4 = gl(n_b, t_c, 1.0)
    w4 = x4 * kum_pdf(th4)
    s3, s4 = seg_var(th3), seg_var(th4)
    b_at = (s3[:, None] + s4[None, :]).ravel()
    b_wt = (w3[:, None] * w4[None, :]).ravel()
    return _accum(a_at, a_wt, b_at, b_wt)


# --------------------------------------------------------------------------
# Variant SINGULAR: the spec's other named option, an integrable algebraic
# singularity in the second variable.  Weight |B - c|^(-1/4): the exponent is chosen
# so that E[|B - c|^(-1/2)] converges, i.e. a NAIVE Monte Carlo estimator still has
# finite variance.  At -1/2 the variance diverges and the entry is ungradable, which
# is itself a constraint on how hard this axis can be pushed.
# --------------------------------------------------------------------------

C_SING = 0.050
SING_P = 0.25


def _sing_w(b):
    return np.abs(np.asarray(b, float) - C_SING) ** (-SING_P)


def singular_generic(n_a, n_b):
    """Plain product rule, singular weight evaluated pointwise."""
    a_at, a_wt = a_side(n_a)
    b_at, b_wt = half_atoms(n_b)
    return _accum(a_at, a_wt, b_at, b_wt * _sing_w(b_at))


def singular_exact(n_a, n_b, n_in=None):
    """Author's route: per theta_3, split theta_4 at the singularity and substitute.

    On each side of the singular point the map b2 = C_SING -/+ u^(1/(1-p)) absorbs the
    algebraic blow-up exactly, leaving an analytic integrand for the inner rule.
    """
    n_in = n_b if n_in is None else n_in
    a_at, a_wt = a_side(n_a)
    th3, w3 = theta_nodes(n_b)
    b1 = seg_var(th3)
    q = 1.0 / (1.0 - SING_P)
    at_all, wt_all = [], []
    for j in range(len(th3)):
        b_star = C_SING - b1[j]                      # singular b2, if in support
        edges = [B_MIN, B_MAX]
        if B_MIN < b_star < B_MAX:
            edges = [B_MIN, b_star, B_MAX]
        for lo_b, hi_b in zip(edges[:-1], edges[1:], strict=False):
            if hi_b <= lo_b:
                continue
            # u-substitution anchored at whichever end carries the singularity
            if abs(hi_b - b_star) < abs(lo_b - b_star):
                u, wu = gl(n_in, 0.0, (hi_b - lo_b) ** (1.0 / q))
                b2 = hi_b - u ** q
            else:
                u, wu = gl(n_in, 0.0, (hi_b - lo_b) ** (1.0 / q))
                b2 = lo_b + u ** q
            jac = q * u ** (q - 1.0)
            th4 = seg_var_inv(b2)
            dth = 1.0 / (2.0 * (S_HI - S_LO) * np.sqrt(np.maximum(b2 * DSEG, 1e-300)))
            at_all.append(b1[j] + b2)
            wt_all.append(w3[j] * wu * jac * kum_pdf(th4) * dth
                          * _sing_w(b1[j] + b2))
    b_at = np.concatenate(at_all)
    b_wt = np.concatenate(wt_all)
    return _accum(a_at, a_wt, b_at, b_wt)


# --------------------------------------------------------------------------
# The dimension axis.  A discontinuity surface has codimension 1 whatever the
# dimension, so a product rule's error stays O(n^-1) -- but its NODE COUNT is n^k.
# If k is what defeats quadrature rather than the non-smoothness, then pushing k is
# the only way to instantiate the proposal, and the author's exact route pays the
# same n^(k-1) outer cost.  This measures both sides of that trade.
# --------------------------------------------------------------------------


def _corridor_nd_generic(n_a, n_b, k):
    """Corridor on B = b(theta_1) + ... + b(theta_k), plain product rule."""
    a_at, a_wt = a_side(n_a)
    th, w = theta_nodes(n_b)
    s = seg_var(th)
    b_at, b_wt = s.copy(), w.copy()
    for _ in range(k - 1):
        b_at = (b_at[:, None] + s[None, :]).ravel()
        b_wt = (b_wt[:, None] * w[None, :]).ravel()
    keep = (b_at >= C_LO) & (b_at <= C_HI)
    return _accum(a_at, a_wt, b_at[keep], b_wt[keep]), int(n_b) ** k


def _corridor_nd_exact(n_a, n_b, k, n_in=None):
    """The same corridor with the LAST coordinate's interval solved in closed form.

    The outer k-1 coordinates still use a product rule, so the node count is
    n^(k-1) * n_in: the exact route escapes the accuracy loss, not the dimension.
    """
    n_in = n_b if n_in is None else n_in
    a_at, a_wt = a_side(n_a)
    th, w = theta_nodes(n_b)
    s = seg_var(th)
    pre_at, pre_wt = np.zeros(1), np.ones(1)
    for _ in range(k - 1):
        pre_at = (pre_at[:, None] + s[None, :]).ravel()
        pre_wt = (pre_wt[:, None] * w[None, :]).ravel()
    at_all, wt_all = [], []
    for j in range(len(pre_at)):
        lo_b = max(C_LO - pre_at[j], B_MIN)
        hi_b = min(C_HI - pre_at[j], B_MAX)
        if hi_b <= lo_b:
            continue
        t_lo, t_hi = float(seg_var_inv(lo_b)), float(seg_var_inv(hi_b))
        tz, xz = gl(n_in, t_lo, t_hi)
        at_all.append(pre_at[j] + seg_var(tz))
        wt_all.append(pre_wt[j] * xz * kum_pdf(tz))
    b_at = np.concatenate(at_all)
    b_wt = np.concatenate(wt_all)
    return _accum(a_at, a_wt, b_at, b_wt), int(n_b) ** (k - 1) * int(n_in)


def b_law_fft(k, ng=1 << 20):
    """Cell masses and centroids of B = b(theta_1) + ... + b(theta_k), by FFT.

    Shares no step with any quadrature rule above: the segment CDF is transformed from
    the Kumaraswamy CDF on a uniform grid and the k-fold sum is a convolution in the
    Fourier domain.  Used as the independent reference for every k, following the
    programme's rule that a second route must share nothing with the first.
    """
    edges = np.linspace(B_MIN, B_MAX, int(ng) + 1)
    th = np.clip(seg_var_inv(edges), 0.0, 1.0)
    p1 = np.diff(kum_cdf(th))
    n = 1
    while n < k * int(ng):
        n <<= 1
    pb = np.fft.irfft(np.fft.rfft(p1, n) ** k, n)[: k * int(ng) - (k - 1)]
    pb = np.maximum(pb, 0.0)
    pb /= pb.sum()
    cent = k * B_MIN + (np.arange(len(pb)) + 1.0) * (B_MAX - B_MIN) / int(ng)
    return cent, pb


def corridor_reference(k, n_a=40, ng=1 << 20):
    """Reference value of the k-latent corridor hinge, via :func:`b_law_fft`."""
    cent, pb = b_law_fft(k, ng)
    keep = (cent >= C_LO) & (cent <= C_HI)
    a_at, a_wt = a_side(n_a)
    return _accum(a_at, a_wt, cent[keep], pb[keep], chunk=256)


def corridor_mc(num_paths, seed, k=2):
    """Direct Monte Carlo of the corridor hinge, sampling the EXACT terminal law.

    No time stepping: this is the best a sampling solver can do at the given path
    count, so it is the floor against which any gate must be calibrated.  A graded
    entry's gate has to sit a few multiples above this or no legitimate Monte Carlo
    solver passes.
    """
    rng = np.random.default_rng(seed)
    th = kum_icdf(rng.random((int(num_paths), 2 + k)))
    s = seg_var(th)
    a = s[:, :2].sum(axis=1)
    b = s[:, 2:].sum(axis=1)
    v = a + b
    z = rng.standard_normal(int(num_paths))
    x = X0 * np.exp(MU * T - 0.5 * v + np.sqrt(v) * z)
    pay = np.where((b >= C_LO) & (b <= C_HI),
                   np.exp(-a / A0) * np.maximum(x - K_STRIKE, 0.0), 0.0)
    return float(pay.mean())


def corridor_hybrid(num_paths, seed, n_b, k=2, chunk=20000):
    """The shortcut as a solver can actually SHIP it: sample A, quadrature over B.

    A pure quadrature answer is deterministic in the path count and the harness's
    two-count gate refuses it as a `constant` (`verify._sde_functional_levels`), so
    the realistic form of the shortcut is the hybrid M1's own draw wrote: Monte Carlo
    over the first-half latents, a product rule over the second-half ones.  Its error
    is then the SUM of a sampling error that conditioning has already shrunk and the
    quadrature error this probe is about -- and the point of measuring it is to see
    which of the two dominates.
    """
    rng = np.random.default_rng(seed)
    th = kum_icdf(rng.random((int(num_paths), 2)))
    a = seg_var(th).sum(axis=1)
    b_at, b_wt = half_atoms(n_b) if k == 2 else (None, None)
    if k != 2:
        tb, wb = theta_nodes(n_b)
        sb = seg_var(tb)
        b_at, b_wt = sb.copy(), wb.copy()
        for _ in range(k - 1):
            b_at = (b_at[:, None] + sb[None, :]).ravel()
            b_wt = (b_wt[:, None] * wb[None, :]).ravel()
    keep = (b_at >= C_LO) & (b_at <= C_HI)
    b_at, b_wt = b_at[keep], b_wt[keep]
    tot = 0.0
    for i in range(0, int(num_paths), chunk):
        aa = a[i:i + chunk]
        tot += float(np.exp(-aa / A0)
                     @ bs_call(np.sqrt(aa[:, None] + b_at[None, :])) @ b_wt)
    return tot / int(num_paths)


# --------------------------------------------------------------------------


def main():
    out = {"corridor": {"c_lo": C_LO, "c_hi": C_HI},
           "singular": {"c": C_SING, "p": SING_P},
           "params": {"T": T, "n_seg": N_SEG, "s_lo": S_LO, "s_hi": S_HI,
                      "kum_a": KUM_A, "kum_b": KUM_B, "mu": MU, "X0": X0,
                      "K": K_STRIKE, "a0": A0}}
    t0 = time.time()

    # --- 1. the author's exact route is spectral once its OWN kinks are split ----
    ex = {}
    prev = None
    for n in (20, 30, 40, 60):
        v = corridor_exact(n, n, n)
        ex[n] = {"value": v,
                 "rel_change": (abs(v / prev - 1) if prev else None)}
        prev = v
    ref2 = prev
    out["exact_convergence"] = ex
    out["reference_k2_exact"] = ref2
    out["outer_breaks"] = _outer_breaks()

    # --- 2. an independent reference that shares no step with any product rule --
    fft = {}
    for ng in (1 << 18, 1 << 20):
        r = corridor_reference(2, 40, ng)
        fft[ng] = {"value": r, "rel_vs_exact": abs(r / ref2 - 1)}
    out["reference_k2_fft"] = fft

    # --- 3. the shortcut M1 died to, applied to the corridor --------------------
    gen = {}
    for nb in (20, 40, 80, 160, 320, 640):
        v = corridor_generic(30, nb)
        gen[nb] = {"value": v, "rel_err": abs(v / ref2 - 1), "nodes": nb * nb}
    out["generic_corridor"] = gen

    # --- 4. the spec's other option: an integrable algebraic singularity --------
    sg_ex = {}
    prev = None
    for n in (30, 50, 80, 120):
        v = singular_exact(30, n, n)
        sg_ex[n] = {"value": v,
                    "rel_change": (abs(v / prev - 1) if prev else None)}
        prev = v
    refs = prev
    sg = {}
    for nb in (20, 40, 80, 160, 320):
        v = singular_generic(30, nb)
        sg[nb] = {"value": v, "rel_err": abs(v / refs - 1), "nodes": nb * nb}
    out["singular_exact_convergence"] = sg_ex
    out["singular_generic"] = sg

    # --- 5. the CONTROL: an axis-aligned jump, same non-smoothness -------------
    ctl = {}
    for nb in (40, 160):
        ctl[nb] = {"generic": corridor_fixed_generic(30, nb),
                   "split": corridor_fixed_split(30, nb)}
    out["control_axis_aligned"] = ctl
    out["control_axis_aligned_note"] = (
        "the split value is the converged one; the gap between them is what an "
        "axis-aligned discontinuity costs a product rule that does not subdivide")

    # --- 6. the dimension axis, and the Monte Carlo floor the gate must clear ---
    dim = {}
    for k, nbs in ((2, (10, 20, 40)), (3, (10, 20, 30)), (4, (16, 24, 32, 40))):
        rk = corridor_reference(k, 20 if k == 4 else 30, 1 << 18)
        rec = {"reference": rk, "generic": {}, "exact": {}, "mc": {}}
        for nb in nbs:
            v, nodes = _corridor_nd_generic(20 if k == 4 else 30, nb, k)
            rec["generic"][nb] = {"rel_err": abs(v / rk - 1), "nodes": nodes}
        v, nodes = _corridor_nd_exact(20 if k == 4 else 30, nbs[-1], k, 40)
        rec["exact"][nbs[-1]] = {"rel_err": abs(v / rk - 1), "nodes": nodes}
        for npth in (400_000, 4_000_000):
            e = [abs(corridor_mc(npth, s, k=k) / rk - 1) for s in range(1000, 1016)]
            rec["mc"][npth] = {"median_rel_err": float(np.median(e)),
                               "min": float(np.min(e)), "max": float(np.max(e))}
        dim[k] = rec
    out["dimension"] = dim

    # --- 7. the shortcut in the form a solver can actually ship ----------------
    hyb = {}
    ref2d = dim[2]["reference"]
    for nb in (10, 20, 30, 40):
        e = [abs(corridor_hybrid(400_000, sd, nb) / ref2d - 1)
             for sd in range(1000, 1016)]
        hyb[nb] = {"atoms": nb * nb, "median_rel_err": float(np.median(e)),
                   "worst_rel_err": float(np.max(e)),
                   "best_rel_err": float(np.min(e))}
    out["hybrid"] = hyb

    out["elapsed_s"] = time.time() - t0
    dest = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "feasibility.json")
    with open(dest, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print("wrote", dest, "in %.0f s" % out["elapsed_s"])

    # --- the verdict, printed so a reader need not open the JSON ----------------
    g3 = dim[3]["generic"][30]["rel_err"]
    m3 = dim[3]["mc"][400_000]["median_rel_err"]
    print("\nk=3: generic product rule %.3e at %d nodes" % (g3, 27000))
    print("k=3: Monte Carlo floor     %.3e at 400k paths" % m3)
    print("     shortcut is %.2fx %s than the graded sampling floor"
          % (max(m3 / g3, g3 / m3), "BETTER" if g3 < m3 else "worse"))
    mw = dim[2]["mc"][400_000]["max"]
    for nb, h in sorted(hyb.items()):
        tag = "BEATS" if h["worst_rel_err"] < mw else "loses to"
        print("hybrid n_b=%2d (%5d atoms): worst %.3e  %s plain MC's worst %.3e"
              % (nb, h["atoms"], h["worst_rel_err"], tag, mw))


if __name__ == "__main__":
    main()
