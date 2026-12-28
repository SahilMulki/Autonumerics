"""Is Q3 authorable?  Measure the truth's own resolution on a SMOOTH payoff at V5's
intensity, by two routes that share nothing, before any entry is written.

Q3 was proposed as the corpus's first pre-registered *negative*: V5's engine
(`sde_jump_series_common`, lam T = 1.5) with the threshold replaced by a smooth
payoff, predicted to be bypassed by a polynomial control variate.  Probe B's V5
sweep (docs/smooth-payoff-bypass/probe_v5.json) appears to confirm that
spectacularly -- at `probit b = 0.5` the implementable two-fold degree rule reads a
median relative error of 1.0e-14 against the author's deepest lever at 6.5e-07, a
bypass of 65 million.  But probe B declares its own truth floor at 1e-7, so every
one of those cells is marked void in its section 1 and measures probe B's
convolution quadrature rather than an estimator.

The entry stands or falls on which of those two readings is right, and that is a
question about the TRUTH, not about any solver.  This probe answers it at $0, at BOTH
intensities: V5's sweep (`probe_v5.json`) is where the entry comes from, and V1's
(`probe_smooth.json`) is where probe B's bias diagnostic and its "the diagnostic
inverts below the truth floor" finding were measured, so both rest on the same
unmeasured floor.

Route A  Poisson enumeration + convolution quadrature + Richardson -- the benchmark's
         own `jump_beta_hinge` machinery, with the inner Gaussian integral replaced
         by the smooth payoff's closed form.

Route B  Gil-Pelaez inversion of the closed-form characteristic function, via an
         exact identity that turns a probit payoff into a digital on an
         inflated-variance process:

             E[Phi(b (log X(T) - log K))] = P(log Xtilde(T) > log K),
             sigmatilde^2 T = sigma^2 T + 1/b^2

         because Phi(y) = P(W <= y) for an independent W ~ N(0,1), so
         E[Phi(b(log X - k))] = P(log X - W/b >= k) and `sigma sqrt(T) Z - W/b` is
         one Gaussian.  Route B shares no grid, no convolution and no code path with
         route A: it integrates a damped characteristic function along the real line.

The identity is the probe's own derivation and is itself checked three ways below.
"""

import json
import math
import os
import time

import numpy as np
from scipy.integrate import quad
from scipy.special import hyp1f1, ndtr
from scipy.stats import beta as _beta

HERE = os.path.dirname(os.path.abspath(__file__))

# V5's process, verbatim from problems.JUMP_BETA_PARAMS.
MU, SIGMA, X0 = 0.03, 0.20, 1.0
LO, SCALE, A_SH, B_SH = 0.15, 0.65, 2.0, 5.0
T, K_STRIKE = 1.0, 2.2
LAM = 1.50                      # V5's intensity; V1 is 0.30
NMAX = 24                       # probe B's own truncation at this intensity
HINGE_COMMON = 2.9337076730347006e-01   # problems._JUMP_HINGE_COMMON

M0 = (MU - 0.5 * SIGMA ** 2) * T
KLOG = math.log(K_STRIKE)


# --------------------------------------------------------------------------- #
# route A: Poisson series over an exactly-convolved jump-sum density            #
# --------------------------------------------------------------------------- #

_CACHE = {}


def jump_sum_densities(h, nmax):
    """n-fold convolution of the shifted Beta jump on a uniform grid of step `h`.

    Identical in construction to `wincand._jump_sum_densities`, including the
    renormalisation of the one-jump density so the *quadrature* integrates to one.
    """
    key = (h, nmax)
    if key in _CACHE:
        return _CACHE[key]
    g1 = np.arange(LO, LO + SCALE + h / 2, h)
    d1 = _beta.pdf((g1 - LO) / SCALE, A_SH, B_SH) / SCALE
    d1 = d1 / (d1.sum() * h)
    dens, grids = {1: d1}, {1: g1}
    for n in range(2, int(nmax) + 1):
        dens[n] = np.convolve(dens[n - 1], d1) * h
        grids[n] = np.arange(dens[n].size) * h + n * LO
    _CACHE[key] = (dens, grids)
    return dens, grids


def inner_probit(shift, b):
    """`E[Phi(b (log X(T) - log K)) | S_N = shift]`, in closed form.

    At a fixed jump sum the log-price is Gaussian, and a probit of a Gaussian is a
    probit of the standardised mean -- the same reduction the identity above uses,
    applied conditionally.
    """
    s2 = SIGMA ** 2 * T + 1.0 / b ** 2
    return ndtr((M0 + np.asarray(shift, dtype=float) - KLOG) / math.sqrt(s2))


def inner_hinge(shift):
    """`E[(X(T) - K)+ | S_N = shift]` -- the hinge, for the methodology check."""
    sT = SIGMA * math.sqrt(T)
    F = X0 * np.exp(M0 + np.asarray(shift, dtype=float) + 0.5 * sT ** 2)
    d1 = (np.log(F / K_STRIKE) + 0.5 * sT ** 2) / sT
    return F * ndtr(d1) - K_STRIKE * ndtr(d1 - sT)


def series_at(h, inner, nmax=NMAX):
    dens, grids = jump_sum_densities(h, nmax)
    L = LAM * T
    tot = math.exp(-L) * float(inner(0.0))
    for n in range(1, int(nmax) + 1):
        w = math.exp(-L) * L ** n / math.factorial(n)
        if w < 1e-18:
            break
        tot += w * float(np.sum(dens[n] * inner(grids[n])) * h)
    return tot


def series(h, inner, nmax=NMAX, richardson=True):
    fine = series_at(h, inner, nmax)
    if not richardson:
        return fine
    coarse = series_at(2.0 * h, inner, nmax)
    return fine + (fine - coarse) / 3.0


# --------------------------------------------------------------------------- #
# route B: Gil-Pelaez inversion of the closed-form characteristic function      #
# --------------------------------------------------------------------------- #

def logchf(u, sigma_eff, lam=LAM):
    """`E[exp(i u log X(T))]` with the Brownian variance replaced by `sigma_eff^2 T`.

    Same Levy-Khintchine exponent as `wincand.jump_beta_logchf`; `sigma_eff` is the
    only thing the identity changes.
    """
    u = np.asarray(u, dtype=complex)
    pj = np.exp(1j * u * LO) * hyp1f1(A_SH, A_SH + B_SH, 1j * u * SCALE)
    return np.exp(1j * u * (math.log(X0) + M0)
                  - 0.5 * sigma_eff ** 2 * T * u ** 2
                  + lam * T * (pj - 1.0))


def _gil_pelaez_at(b, lam, cuts=(0.0, 5.0, 20.0, 80.0, 400.0, 2000.0)):
    """`P(log Xtilde(T) > log K)` = `E[Phi(b (log X(T) - log K))]` by inversion, at an
    arbitrary intensity so that V1's sweep can be checked with the same code."""
    s_eff = math.sqrt(SIGMA ** 2 * T + 1.0 / b ** 2) / math.sqrt(T)

    def integrand(v):
        if v == 0.0:
            return 0.0
        return float(np.real(np.exp(-1j * v * KLOG) * logchf(v, s_eff, lam) / (1j * v)))

    tot = 0.0
    for a_, b_ in zip(cuts[:-1], cuts[1:], strict=True):
        tot += quad(integrand, a_, b_, limit=400, epsabs=1e-17, epsrel=1e-13)[0]
    return 0.5 + tot / math.pi


def gil_pelaez(b, cuts=(0.0, 5.0, 20.0, 80.0, 400.0, 2000.0)):
    """The same at this probe's own intensity, V5's."""
    return _gil_pelaez_at(b, LAM, cuts)


def carr_madan_hinge(alpha=1.5, cuts=(0.0, 5.0, 20.0, 80.0, 400.0)):
    """`E[(X(T) - K)+]` by Carr-Madan, for the methodology check against the
    frozen literal `problems._JUMP_HINGE_COMMON`."""
    def integrand(v):
        u = v - 1j * (alpha + 1.0)
        den = alpha ** 2 + alpha - v ** 2 + 1j * (2.0 * alpha + 1.0) * v
        return float(np.real(np.exp(-1j * v * KLOG) * logchf(u, SIGMA) / den))

    tot = 0.0
    for a_, b_ in zip(cuts[:-1], cuts[1:], strict=True):
        tot += quad(integrand, a_, b_, limit=400, epsabs=1e-16, epsrel=1e-13)[0]
    return math.exp(-alpha * KLOG) / math.pi * tot


# --------------------------------------------------------------------------- #

def main():
    t0 = time.time()
    out = {"params": {"lam_T": LAM * T, "K": K_STRIKE, "nmax": NMAX,
                      "sigma": SIGMA, "T": T, "mu": MU,
                      "lo": LO, "scale": SCALE, "a": A_SH, "b": B_SH}}

    # ---- methodology check: both routes on the HINGE, vs the frozen literal ----
    ser_h = series(2e-4, inner_hinge)
    cm_h = carr_madan_hinge()
    out["methodology"] = {
        "frozen_literal": HINGE_COMMON,
        "series_h2e-4_richardson": ser_h,
        "carr_madan": cm_h,
        "series_vs_literal": abs(ser_h - HINGE_COMMON) / HINGE_COMMON,
        "carr_madan_vs_literal": abs(cm_h - HINGE_COMMON) / HINGE_COMMON,
    }
    print("methodology  series vs literal %.3e   carr-madan vs literal %.3e"
          % (out["methodology"]["series_vs_literal"],
             out["methodology"]["carr_madan_vs_literal"]))

    # ---- the identity itself, checked against brute-force quadrature ----------
    # E[Phi(b(logX - k))] computed by integrating the probit against the series
    # density of logX directly is route A; here we check the identity's Gaussian
    # algebra on the n = 0 term alone, where everything is closed form.
    ident = {}
    for b in (0.5, 1.0, 2.0, 8.0):
        s2 = SIGMA ** 2 * T + 1.0 / b ** 2
        direct = float(ndtr((M0 - KLOG) / math.sqrt(s2)))
        # independent: numerically integrate Phi(b(m0 + sigma sqrt(T) z - k)) phi(z)
        f = quad(lambda z, b=b: ndtr(b * (M0 + SIGMA * math.sqrt(T) * z - KLOG))
                 * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi),
                 -12.0, 12.0, limit=400, epsabs=1e-17, epsrel=1e-14)[0]
        ident[f"b={b}"] = {"identity": direct, "quadrature": f,
                           "rel_gap": abs(direct - f) / abs(f)}
        print("identity b=%-5s rel gap %.3e" % (b, ident[f"b={b}"]["rel_gap"]))
    out["identity_check"] = ident

    # ---- the resolution question ---------------------------------------------
    hs = [1.6e-3, 8e-4, 4e-4, 2e-4, 1e-4, 5e-5]
    res = {}
    for b in (0.5, 1.0, 2.0, 4.0, 8.0):
        def inner(s, b=b):
            return inner_probit(s, b)
        vals_raw = {h: series_at(h, inner) for h in hs}
        vals_rich = {h: vals_raw[h] + (vals_raw[h] - vals_raw[2 * h]) / 3.0
                     for h in hs if 2 * h in vals_raw}
        gp = gil_pelaez(b)
        best_h = min(vals_rich)
        entry = {
            "gil_pelaez": gp,
            "series_raw": {f"{h:g}": v for h, v in vals_raw.items()},
            "series_richardson": {f"{h:g}": v for h, v in vals_rich.items()},
            "raw_vs_gp": {f"{h:g}": abs(v - gp) / abs(gp) for h, v in vals_raw.items()},
            "rich_vs_gp": {f"{h:g}": abs(v - gp) / abs(gp) for h, v in vals_rich.items()},
            "best_rich_h": best_h,
            "best_rich_vs_gp": abs(vals_rich[best_h] - gp) / abs(gp),
        }
        # observed order of the raw rule
        ords = {}
        for h in hs:
            if 2 * h in vals_raw and 4 * h in vals_raw:
                num = vals_raw[4 * h] - vals_raw[2 * h]
                den = vals_raw[2 * h] - vals_raw[h]
                if den != 0.0:
                    ords[f"{h:g}"] = math.log2(abs(num / den))
        entry["observed_order"] = ords
        res[f"probit b={b}"] = entry
        print("b=%-5s  GP %.16f   best Richardson vs GP %.3e   raw(2e-4) vs GP %.3e"
              % (b, gp, entry["best_rich_vs_gp"], entry["raw_vs_gp"]["0.0002"]))
    out["resolution"] = res

    # ---- probe B's truth, re-measured against route B -------------------------
    # This is the decisive comparison: probe B declared `truth_floor: 1e-07` and marked
    # every cell below it void. If its truths agree with an independent inversion far
    # below 1e-7, those cells are real measurements and the family is buildable.
    pb = os.path.join(HERE, "..", "..", "smooth-payoff-bypass", "probe_v5.json")
    if os.path.exists(pb):
        with open(pb) as fh:
            d = json.load(fh)
        cmp_ = {}
        for name, tv in d["truths"].items():
            if not name.startswith("probit"):
                continue
            b = float(name.split("=")[1])
            gp = gil_pelaez(b)
            cmp_[name] = {"probe_b_truth": tv, "gil_pelaez": gp,
                          "rel_gap": abs(tv - gp) / abs(gp)}
            print("probe B truth %-16s vs GP  rel gap %.3e" % (name, cmp_[name]["rel_gap"]))
        out["probe_b_truth_vs_route_b"] = cmp_

    # ---- and the same at V1's intensity ---------------------------------------
    # probe_smooth.json is the V1 sweep, and it is where probe B's §5 bias diagnostic
    # and §8.4 "the diagnostic inverts below the truth floor" were measured. Those read
    # a mean signed error of 1.7e-12 as the REFERENCE's error; whether that is right
    # depends on V1's truth resolution, which was never measured either.
    pb1 = os.path.join(HERE, "..", "..", "smooth-payoff-bypass", "probe_smooth.json")
    if os.path.exists(pb1):
        with open(pb1) as fh:
            d1 = json.load(fh)
        cmp1 = {}
        for name, tv in d1["truths"].items():
            if not name.startswith("probit"):
                continue
            b = float(name.split("=")[1])
            gp = _gil_pelaez_at(b, 0.30)
            cmp1[name] = {"probe_b_truth": tv, "gil_pelaez": gp,
                          "rel_gap": abs(tv - gp) / abs(gp)}
            print("V1 probe truth %-15s vs GP  rel gap %.3e" % (name, cmp1[name]["rel_gap"]))
        out["probe_b_v1_truth_vs_route_b"] = cmp1
        out["probe_b_v1_declared_floor"] = d1["config"]["truth_floor"]

    out["elapsed_s"] = time.time() - t0
    with open(os.path.join(HERE, "authorability.json"), "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print("\nwrote authorability.json in %.1f s" % out["elapsed_s"])


if __name__ == "__main__":
    main()
