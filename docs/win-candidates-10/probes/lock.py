"""Design-lock probe for the multi-layer entry (section 7.4), FINAL shock set.

Five independent mean-1 multiplicative shocks, ALL inside the cascade C:

  lat  24-atom integer lattice        a=0.25   relvar 2.00   exact finite sum
  poi  Poisson(2.6) count             a=0.50   relvar 1.99   exact series + truncation
  ih   U_1+U_2+U_3                    a=2.40   relvar 1.98   exact pw-polynomial density
  nrm  standard normal                t=1.05   relvar 2.01   exact normal integral
  res  a single uniform               a=0.49   relvar 0.02   the sampled residual

    X(1) = e^{mu T} e^{C} e^{sigma W_T - sigma^2 T/2}
    hinge = E[ 1{C >= cstar} (X(1) - K)^+ ]

Every estimator is a function of C alone, so each rung is a ONE-dimensional object:
removing a subset S means g_S(r) = E_{Z in S}[1{Z + r >= cstar} BS(F e^{Z+r})], a
cross-correlation computable once by FFT and then read per path.

Also tests the wc9 bypass: a degree-d polynomial control variate in C with EXACT
moments (they factor over independent shocks), properly conditioned this time.
"""
import math
import sys
from math import comb

import numpy as np
from scipy.special import ndtr

N_AT, W_OFF, W_MOD, LAM, NIH = 24, 3, 29, 2.6, 3
A = {"lat": 0.25, "poi": 0.50, "ih": 2.40, "nrm": 1.05, "res": 0.49}
MU, SIG, T, K, CSTAR, NPATH = 0.03, 0.20, 1.0, 1.15, 1.20, 1_000_000
KINDS = ["lat", "poi", "ih", "nrm", "res"]
BIG = ["lat", "poi", "ih", "nrm"]


def weights():
    j = np.arange(N_AT)
    return (W_OFF + (j ** 3) % W_MOD).astype(np.int64)


def lm(k, a):
    """log E[e^{a Z_k}] for the raw shock variable."""
    if k == "lat":
        w = weights().astype(float)
        z = a * np.arange(N_AT)
        m = z.max()
        return float(m + np.log((w / w.sum()) @ np.exp(z - m)))
    if k == "poi":
        return float(LAM * np.expm1(a))
    if k == "nrm":
        return float(0.5 * a * a)
    n = NIH if k == "ih" else 1
    if abs(a) < 1e-14:
        return 0.0
    return float(n * (a + np.log(-np.expm1(-a)) - np.log(a)))


def relvar(k):
    return float(np.expm1(lm(k, 2 * A[k]) - 2 * lm(k, A[k])))


def draw(k, rng, n):
    """One shock's log contribution a*Z - log E[e^{aZ}], mean-1 normalised."""
    a = A[k]
    if k == "lat":
        w = weights().astype(float)
        z = rng.choice(np.arange(N_AT), size=n, p=w / w.sum())
    elif k == "poi":
        z = rng.poisson(LAM, size=n)
    elif k == "nrm":
        z = rng.standard_normal(n)
    else:
        z = rng.random((n, NIH if k == "ih" else 1)).sum(1)
    return a * z - lm(k, a)


def mass(k, x, dx):
    """The shock's log-contribution binned on the grid x (spacing dx), exact CDF based."""
    a, m0 = A[k], lm(k, A[k])
    out = np.zeros(x.size)
    edges = np.concatenate([x - 0.5 * dx, [x[-1] + 0.5 * dx]])
    if k in ("lat", "poi"):
        if k == "lat":
            w = weights().astype(float)
            vals, p = a * np.arange(N_AT) - m0, w / w.sum()
        else:
            nmax = 50
            kk = np.arange(nmax)
            lw = -LAM + kk * np.log(LAM) - np.cumsum(
                np.concatenate([[0.0], np.log(np.arange(1, nmax))]))
            vals, p = a * kk - m0, np.exp(lw)
        idx = np.clip(np.searchsorted(edges, vals) - 1, 0, x.size - 1)
        np.add.at(out, idx, p)
        return out
    if k == "nrm":
        cdf = ndtr((edges + 0.5 * a * a) / a)
    else:                                            # sum of n uniforms, exact CDF
        n = NIH if k == "ih" else 1
        t = (edges + m0) / a
        cdf = np.zeros_like(t)
        for i in range(n + 1):
            cdf += (-1.0) ** i * comb(n, i) * np.maximum(t - i, 0.0) ** n
        cdf = np.clip(cdf / math.factorial(n), 0.0, 1.0)
    return np.diff(cdf)


def bs(F, Kx, v):
    F = np.asarray(F, float)
    d1 = (np.log(F / Kx) + 0.5 * v * v) / v
    return F * ndtr(d1) - Kx * ndtr(d1 - v)


def cmoments(d):
    """Exact raw moments E[C^n], n = 0..d, from each shock's exact moments."""
    def shock_moments(k):
        a, m0 = A[k], lm(k, A[k])
        if k == "lat":
            w = weights().astype(float)
            v, p = a * np.arange(N_AT) - m0, w / w.sum()
            return [float(p @ v ** n) for n in range(d + 1)]
        if k == "poi":
            nmax = 200
            kk = np.arange(nmax)
            lw = -LAM + kk * np.log(LAM) - np.cumsum(
                np.concatenate([[0.0], np.log(np.arange(1, nmax))]))
            v, p = a * kk - m0, np.exp(lw)
            return [float(p @ v ** n) for n in range(d + 1)]
        if k == "nrm":                               # N(-a^2/2, a^2) raw moments
            mu0, s = -0.5 * a * a, a
            return [float(sum(comb(n, i) * mu0 ** (n - i) * s ** i
                              * (0.0 if i % 2 else np.prod(np.arange(1, i, 2)) or 1.0)
                              for i in range(n + 1))) for n in range(d + 1)]
        n_u = NIH if k == "ih" else 1                # sum of n uniforms, by quadrature
        xs, ws = np.polynomial.legendre.leggauss(400)
        lo, hi = 0.0, float(n_u)
        s = 0.5 * (lo + hi) + 0.5 * (hi - lo) * xs
        den = np.zeros_like(s)
        for i in range(n_u + 1):                     # 0**0 is 1 in numpy: mask instead
            den += ((-1.0) ** i * comb(n_u, i)
                    * np.where(s > i, np.maximum(s - i, 0.0) ** (n_u - 1), 0.0))
        den = den / math.factorial(n_u - 1)
        wq = ws * 0.5 * (hi - lo) * den
        v = a * s - m0
        return [float(wq @ v ** n) for n in range(d + 1)]
    mom = [1.0] + [0.0] * d
    for k in KINDS:                                  # convolve raw moments
        sm = shock_moments(k)
        mom = [sum(comb(n, i) * mom[n - i] * sm[i] for i in range(n + 1))
               for n in range(d + 1)]
    return np.array(mom)


def ladder(nseeds=16, N=200_000, dx=0.002, half=26.0, deg=6, verbose=True):
    F = np.exp(MU * T)
    sv = SIG * np.sqrt(T)
    ngrid = int(2 * half / dx) + 1
    x = -half + dx * np.arange(ngrid)
    M = {k: mass(k, x, dx) for k in KINDS}

    tot = M[KINDS[0]]
    for k in KINDS[1:]:
        tot = np.convolve(tot, M[k])
    del tot
    # the k-fold convolution of masses on a grid starting at -half sits at
    # offset (k-1)*half; rebuild its support explicitly
    truth = None                                     # filled once LAW exists

    # Each shock's law trimmed to its own support, so no rung's grid ever reaches a
    # region where BS(F e^x) is astronomically large: mixing e^{50} with e^{0} in one
    # FFT loses every digit of the small part, which is what broke the first version.
    LAW = {}
    for k in KINDS:
        nz = np.nonzero(M[k] > 1e-20)[0]
        LAW[k] = (x[int(nz[0])], M[k][int(nz[0]): int(nz[-1]) + 1].copy())

    def law_of(keys):
        z0, m = 0.0, np.array([1.0])
        for k in keys:
            z0 += LAW[k][0]
            m = np.convolve(m, LAW[k][1])
        return z0, m

    def gfun(sub):
        """g_S on a grid spanning exactly the SAMPLED shocks' support."""
        z0, m = law_of(sub)
        zs = z0 + dx * np.arange(m.size)
        keep = [k for k in KINDS if k not in sub]
        r0, rm = law_of(keep) if keep else (0.0, np.array([1.0]))
        rs = r0 + dx * np.arange(rm.size)
        g = np.zeros(rs.size)
        for t in range(0, zs.size, 512):
            zz, ww = zs[t:t + 512], m[t:t + 512]
            cc = rs[None, :] + zz[:, None]
            g += ww @ np.where(cc >= CSTAR, bs(F * np.exp(cc), K, sv), 0.0)
        return rs, g

    GC = {}
    for sub in (["lat"], ["poi"], ["ih"], ["nrm"], ["res"],
                ["lat", "poi"], ["lat", "poi", "ih"], BIG, KINDS):
        GC[tuple(sub)] = gfun(sub)
        print(f"    g_S built for {'+'.join(sub):22s} grid {GC[tuple(sub)][0].size:7d}",
              flush=True)

    z0t, mt = law_of(KINDS)
    xs_tot = z0t + dx * np.arange(mt.size)
    truth = float(np.where(xs_tot >= CSTAR, bs(F * np.exp(xs_tot), K, sv), 0.0) @ mt)
    ptrig = float(mt[xs_tot >= CSTAR].sum())
    mom = cmoments(deg)
    sd = np.sqrt(mom[2] - mom[1] ** 2)
    names = (["r0 direct", "r1 conditional"] + ["  +" + k for k in KINDS]
             + ["2 lat+poi", "3 lat+poi+ih", "4 all big", "5 all (HAZARD)",
                f"cv deg{deg}"])
    err = {n: [] for n in names}
    for s in range(nseeds):
        rng = np.random.default_rng(1000 + s)
        L = {k: draw(k, rng, N) for k in KINDS}
        C = sum(L.values())
        trig = C >= CSTAR
        z = rng.standard_normal(N)
        err["r0 direct"].append(np.where(trig, np.maximum(
            F * np.exp(C + sv * z - 0.5 * sv * sv) - K, 0.0), 0.0).mean())
        p1 = np.where(trig, bs(F * np.exp(C), K, sv), 0.0)
        err["r1 conditional"].append(p1.mean())
        for sub in (["lat"], ["poi"], ["ih"], ["nrm"], ["res"], ["lat", "poi"],
                    ["lat", "poi", "ih"], BIG, KINDS):
            r = sum(L[k] for k in KINDS if k not in sub)
            if not isinstance(r, np.ndarray):
                r = np.zeros(N)
            rs, gg = GC[tuple(sub)]
            v = np.interp(r, rs, gg) if rs.size > 1 else np.full(N, gg[0])
            nm = {1: "  +" + sub[0], 2: "2 lat+poi", 3: "3 lat+poi+ih",
                  4: "4 all big", 5: "5 all (HAZARD)"}[len(sub)]
            err[nm].append(float(v.mean()))
        # control variate: standardised polynomial in C with exact means
        u = (C - mom[1]) / sd
        B = np.stack([u ** m - float(sum(comb(m, i) * mom[m - i] * (-mom[1]) ** i
                                         for i in range(m + 1))) / sd ** m
                      for m in range(1, deg + 1)], 1)
        beta = np.linalg.lstsq(B - B.mean(0), p1 - p1.mean(), rcond=None)[0]
        err[f"cv deg{deg}"].append(float((p1 - B @ beta).mean()))

    sc = np.sqrt(N / NPATH)
    out = {n: np.abs(np.array(v) / truth - 1.0) * sc for n, v in err.items()}
    if verbose:
        print(f"truth(grid) = {truth:.8e}   P(trig) = {ptrig:.4f}"
              f"   step/hinge = {bs(np.array([F*np.exp(CSTAR)]), K, sv)[0]/truth:.3f}")
        base = out["r1 conditional"]
        print(f"  {'rung':16s} {'median relerr@1e6':>18s} {'p10':>10s} {'p90':>10s} "
              f"{'gain vs r1':>24s}")
        for n in names:
            a = out[n]
            r = float(np.exp(np.mean(np.log(np.maximum(base, 1e-300)
                                            / np.maximum(a, 1e-300)))))
            kk = int(np.sum(base > a))
            p = min(1.0, sum(comb(nseeds, i) for i in range(min(kk, nseeds - kk) + 1))
                    * 2 / 2 ** nseeds)
            print(f"  {n:16s} {np.median(a):18.3e} {np.percentile(a,10):10.3e} "
                  f"{np.percentile(a,90):10.3e} {r:10.2f}x {kk:2d}/{nseeds} p={p:.5f}")
    return out


if __name__ == "__main__":
    print("relvars:", {k: round(relvar(k), 4) for k in KINDS})
    ladder(N=int(sys.argv[1]) if len(sys.argv) > 1 else 200_000)
