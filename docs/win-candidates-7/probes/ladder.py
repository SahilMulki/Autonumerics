"""Estimator ladder for the two-latent-conditional design. $0, no model calls.

The diagnostic the whole entry exists for: r3 is the L1-winning move done in ONE
dimension (stratify the half-variance whose law you can build). r4/r5 are the same
move done in two. If r3 is close to r4/r5 the conditional is not really 2-D and the
design is dead; if r3 stalls well short, the entry tests what it claims to.
"""
import sys
import math
from fractions import Fraction
import numpy as np
sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
import wincand as W  # noqa: E402

MU, X0, S_LO, S_HI, A_K, B_K, T, NSEG = 0.03, 1.0, 0.10, 0.60, 2.0, 5.0, 1.0, 4
H = T / NSEG
K = float(sys.argv[1]) if len(sys.argv) > 1 else 1.8
A0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
NPATH, NSEED = 400_000, 24
F = X0 * np.exp(MU * T)


def bs(v):
    return W._volmix_bs_call(F, K, np.sqrt(np.maximum(v, 0.0)))


# ---------- exact rational moments ----------
def theta_moment(m):
    """E[theta^m] for density 10 t (1-t^2)^4 -- 5*B(m/2+1,5), exact."""
    return Fraction(3840, (m + 2) * (m + 4) * (m + 6) * (m + 8) * (m + 10))


def x_moments(P):
    """E[x^p], p=0..P, x = H*s(theta)^2, as Fractions."""
    lo, d, h = Fraction(S_LO), Fraction(S_HI) - Fraction(S_LO), Fraction(H)
    out = []
    for p in range(P + 1):
        tot = Fraction(0)
        for j in range(2 * p + 1):                      # (lo + d theta)^(2p)
            c = Fraction(math.comb(2 * p, j))
            tm = Fraction(1) if j == 0 else theta_moment(j)
            tot += c * lo ** (2 * p - j) * d ** j * tm
        out.append(h ** p * tot)
    return out


def half_moments(P):
    """E[A^p] for A = x1 + x2, x iid."""
    xm = x_moments(P)
    return [sum(Fraction(math.comb(p, k)) * xm[k] * xm[p - k] for k in range(p + 1))
            for p in range(P + 1)]


# ---------- the law of A, by FFT convolution of the one-quarter law ----------
def half_law(ng=1 << 20):
    lo, hi = H * S_LO ** 2, H * S_HI ** 2
    e = np.linspace(lo, hi, ng + 1)
    th = (np.sqrt(e / H) - S_LO) / (S_HI - S_LO)          # invert x -> theta
    cdf1 = 1.0 - (1.0 - np.clip(th, 0, 1) ** A_K) ** B_K  # Kumaraswamy CDF
    p1 = np.diff(cdf1)                                    # cell masses, one quarter
    n = 1
    while n < 2 * ng:
        n <<= 1
    pa = np.fft.irfft(np.fft.rfft(p1, n) ** 2, n)[: 2 * ng - 1]
    pa = np.maximum(pa, 0.0); pa /= pa.sum()
    centres = 2 * lo + (np.arange(2 * ng - 1) + 1.0) * (hi - lo) / ng
    return centres, pa


def strat_sampler(centres, pw):
    """Inverse-CDF sampler on the atomised law, for stratified uniforms."""
    cum = np.cumsum(pw)
    return lambda u: centres[np.searchsorted(cum, np.clip(u, 0, 1 - 1e-15))]


CENT, PW = half_law()
SAMP = strat_sampler(CENT, PW)


def draw_thetas(rng, n):
    u = rng.random((n, NSEG))
    return (1.0 - (1.0 - u) ** (1.0 / B_K)) ** (1.0 / A_K)


def halves(th):
    s2 = H * (S_LO + (S_HI - S_LO) * th) ** 2
    return s2[:, :2].sum(1), s2[:, 2:].sum(1)


def r0(rng, n):
    th = draw_thetas(rng, n)
    a, b = halves(th)
    v = a + b
    z = rng.standard_normal(n)
    xT = F * np.exp(np.sqrt(v) * z - 0.5 * v)
    return float(np.mean(np.exp(-a / A0) * np.maximum(xT - K, 0.0)))


def r1(rng, n):
    th = draw_thetas(rng, n)
    a, b = halves(th)
    return float(np.mean(np.exp(-a / A0) * bs(a + b)))


def r2(rng, n):                                   # LHS on the four latents
    u = (np.arange(n)[:, None] + rng.random((n, NSEG))) / n
    for j in range(NSEG):
        u[:, j] = u[rng.permutation(n), j]
    th = (1.0 - (1.0 - u) ** (1.0 / B_K)) ** (1.0 / A_K)
    a, b = halves(th)
    return float(np.mean(np.exp(-a / A0) * bs(a + b)))


def r3(rng, n):                                   # 1-D: stratify A only
    ua = (np.arange(n) + rng.random(n)) / n
    a = SAMP(ua)
    th = draw_thetas(rng, n)
    _, b = halves(th)
    return float(np.mean(np.exp(-a / A0) * bs(a + b)))


def r4(rng, n):                                   # 2-D: stratify A and B
    m = int(np.sqrt(n)); n2 = m * m
    gi, gj = np.divmod(np.arange(n2), m)
    ua = (gi + rng.random(n2)) / m
    ub = (gj + rng.random(n2)) / m
    a, b = SAMP(ua), SAMP(ub)
    return float(np.mean(np.exp(-a / A0) * bs(a + b)))


def r5(rng, n, P=6):                              # conditional MC + 2-D polynomial CV
    th = draw_thetas(rng, n)
    a, b = halves(th)
    y = np.exp(-a / A0) * bs(a + b)
    hm = half_moments(P)
    cols, means = [], []
    for i in range(P + 1):
        for j in range(P + 1 - i):
            if i == 0 and j == 0:
                continue
            cols.append((a ** i) * (b ** j))
            means.append(float(hm[i] * hm[j]))     # A _||_ B, so the mean factors
    Mx = np.column_stack(cols) - np.array(means)
    beta, *_ = np.linalg.lstsq(Mx, y - y.mean(), rcond=None)
    return float(np.mean(y - Mx @ beta))


TRUTH = None
if __name__ == "__main__":
    from design import truth_tensor          # noqa
    import design
    design.K = K
    TRUTH = truth_tensor(50, A0)
    print(f"K={K} a0={A0}  truth={TRUTH:.12e}\n")
    est = {"r0 direct": r0, "r1 conditional": r1, "r2 LHS(4 theta)": r2,
           "r3 strat A (1-D)": r3, "r4 strat A,B (2-D)": r4, "r5 cond+CV (2-D)": r5}
    med = {}
    for name, fn in est.items():
        errs = []
        for s in range(NSEED):
            v = fn(np.random.default_rng(1000 + s), NPATH)
            errs.append(abs(v / TRUTH - 1.0))
        e = np.array(errs)
        med[name] = np.median(e)
        print(f"{name:22s} median {np.median(e):.4e}  p90 {np.percentile(e,90):.3e}  "
              f"worst {e.max():.3e}")
    print()
    for name in est:
        print(f"  {name:22s} vs r0 {med['r0 direct']/med[name]:9.2f}x   "
              f"vs r1 {med['r1 conditional']/med[name]:8.2f}x")
