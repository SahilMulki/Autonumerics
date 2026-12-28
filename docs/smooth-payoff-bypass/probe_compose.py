"""Follow-up 1 of probe B -- does the polynomial control variate COMPOSE with the
enumeration lever, or does it replace it?

`probe_smooth.py` answered a different question: a global control variate in the
jump sum `S`, priced off exact compound-Poisson moments, does NOT reach what V1's
enumerate-weight-stratify ladder reaches (0.579x at the pre-registered cubic,
0.638x at the oracle degree, both resolved losses for the bypass). That leaves the
composition question open, and it is the one that decides whether the two things are
the same lever seen twice or two levers:

    is `r4 + cv` better than `r4`, and is it better than `cv` alone?

The construction is a PER-STRATUM control variate. Once the Poisson count is
enumerated, the conditional law inside stratum `n` is the `n`-fold jump convolution,
whose moments `E[S_n^k]` are exactly known -- `sum_moments_exact` already returns
them per count, which is the input `probe_smooth` mixes against the Poisson weights
and then throws the per-count structure away. Keeping it gives a separate degree-d
polynomial control variate inside each count, each with its own exact mean, mapped
to that count's own support `[n*lo, n*(lo+scale)]` so the basis is conditioned on
the interval it is actually evaluated on.

Four estimators, so the 2x2 closes:

    r3            enumerate + weight                  (no stratifying, no CV)
    r4            enumerate + weight + stratify       (V1's deepest authored rung)
    r3 + cv_d     enumerate + weight + per-stratum CV (CV instead of stratifying)
    r4 + cv_d     everything                          (CV on top of the lever)

and the global `cv_d on r1` from `probe_smooth`, which is the bypass as that probe
measured it. `r4 + cv` vs `r4` asks whether the CV adds anything the lever did not
already take; `r4 + cv` vs `cv` asks the reverse; `r3 + cv` vs `r4` asks whether the
CV is a SUBSTITUTE for stratifying, which is the form a solver would most plausibly
reach for, since a control variate is named in `references/sde_manual.md` and
stratified sampling is not.

Two measurements again, deliberately redundant. The deterministic one covers the
UNSTRATIFIED composition only -- the stratified sampler has no closed-form variance
-- and is stated as such rather than extended by assumption:

    Var(r1)       = Var_S(g) / N
    Var(r3)       = (sum_n w_n sqrt(V_n))^2 / N          at the optimal allocation
    Var(r3+cv_d)  = (sum_n w_n sqrt(V_n)) * (sum_n w_n R_n(d)/sqrt(V_n)) / N

with `V_n = Var(g(S_n))` and `R_n(d)` the degree-d L2 projection residual inside
stratum `n`, both against the same convolution densities the truth uses. The second
line is the standard stratified variance; the third keeps the allocation FIXED at
the one the lever chose, because a solver adding a control variate to a working
estimator does not re-optimise the allocation against the residual -- and stating
it that way makes the deterministic column a prediction about the code that follows
rather than a restatement of it.

Run at both intensities: V1's `lam T = 0.30` and V5's `lam T = 1.5`. Nothing here is
publishable as a harness figure -- see `probe_smooth.py`'s closing note and §8 of the
README; a standalone probe has twice reversed verdicts this corpus then withdrew.
"""
import json
import math
import os
import sys
from fractions import Fraction

import numpy as np
from numpy.polynomial import legendre as L

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_smooth as PB  # noqa: E402

sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
import wincand as W  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

DEG_STRAT = (1, 2, 3, 5)     # a narrow stratum cannot support probe_smooth's d=20
PREREG = PB.PREREG           # 3, fixed in advance, unchanged from probe_smooth
TRUTH_FLOOR = PB.TRUTH_FLOOR


# =============================================================================
# the per-stratum basis: exact means from the per-count moments
# =============================================================================
def legendre_affine(dmax, a, b):
    """Shifted Legendre `P_k(a S + b)` as EXACT rational coefficient lists in `S`.

    `probe_smooth.legendre_in_S` is the special case `b = -1`; a stratum needs the
    general affine map because its support starts at `n*lo`, not at 0."""
    u = [Fraction(b), Fraction(a)]

    def mul(p, q):
        out = [Fraction(0)] * (len(p) + len(q) - 1)
        for i, pi in enumerate(p):
            for j, qj in enumerate(q):
                out[i + j] += pi * qj
        return out

    P = [[Fraction(1)], list(u)]
    for k in range(1, dmax):
        t = [c * Fraction(2 * k + 1, k + 1) for c in mul(u, P[k])]
        q = P[k - 1]
        n = max(len(t), len(q))
        t = t + [Fraction(0)] * (n - len(t))
        q = q + [Fraction(0)] * (n - len(q))
        P.append([ti - Fraction(k, k + 1) * qi for ti, qi in zip(t, q, strict=True)])
    return P[:dmax + 1]


def stratum_map(n, lo=PB.LO, scale=PB.SCALE):
    """`u = a S + b` taking `[n lo, n (lo + scale)]` onto `[-1, 1]`."""
    return Fraction(2, 1) / (n * Fraction(scale).limit_denominator(100)), \
        -(Fraction(2, 1) * Fraction(lo).limit_denominator(100)
          / Fraction(scale).limit_denominator(100) + 1)


def stratum_basis_means(n, dmax, per_count):
    """`E[P_k(S_n)]` exactly, from the exact per-count moments `E[S_n^j]`."""
    a, b = stratum_map(n)
    P = legendre_affine(dmax, a, b)
    m = per_count[n]
    return np.array([float(sum(c * m[j] for j, c in enumerate(coefs)))
                     for coefs in P]), (float(a), float(b))


def stratum_vander(n, s, dmax):
    a, b = stratum_map(n)
    return L.legvander(float(a) * np.asarray(s, dtype=float) + float(b), dmax)


# =============================================================================
# the simulated estimators: plain and CV-corrected off ONE sample
# =============================================================================
def r_enum_cv(rng, g, opt, strat, degrees, per_count, lam_t, nmax_alloc=40):
    """V1's enumerate-weight(-stratify) rung AND its per-stratum control variate,
    from the same draws, so the pair is exactly paired rather than merely seeded
    alike.

    The plain value returned here must equal `probe_smooth.r_enum` at the same seed
    -- the control variate consumes no randomness and the sampling order is
    untouched. `main` asserts that rather than trusting it."""
    dmax = max(degrees)
    w, nz, f = PB.allocation(rng, g, opt, lam_t)
    plain = w[0] * float(g(0.0))
    cv = {d: w[0] * float(g(0.0)) for d in degrees}
    conds = {}
    for n in nz:
        per = max(int(PB.NPATH * f[n]), 200)
        if strat:
            js = np.full(per, PB.LO * n)
            for _ in range(n):
                u = (np.arange(per) + rng.random(per)) / per
                js += PB.SCALE * PB.beta_ppf(rng.permutation(u))
        else:
            js = PB.LO * n + PB.SCALE * rng.beta(PB.A_, PB.B_, (per, n)).sum(axis=1)
        gv = np.asarray(g(js), dtype=float)
        gbar = float(gv.mean())
        plain += w[n] * gbar

        mu, _ab = stratum_basis_means(n, dmax, per_count)
        B = stratum_vander(n, js, dmax)
        Bbar = B.mean(axis=0)
        Q, R = np.linalg.qr(B[:, 1:] - Bbar[1:])
        qg = Q.T @ (gv - gbar)
        off = Bbar[1:] - mu[1:]
        dg = np.abs(np.diag(R))
        conds[n] = float(dg.max() / max(dg.min(), 1e-300))
        for d in degrees:
            beta = np.linalg.solve(R[:d, :d], qg[:d])
            cv[d] += w[n] * (gbar - float(beta @ off[:d]))
    return plain, cv, conds


# =============================================================================
# the deterministic column -- unstratified composition only
# =============================================================================
def per_stratum_variances(g, degrees, lam_t, nmax, h=PB.HGRID):
    """`V_n` and `R_n(d)` inside every count that carries weight, against the same
    convolution densities the truth integrates."""
    dens, grids = W._jump_sum_densities(h, nmax, PB.LO, PB.SCALE, PB.A_, PB.B_)
    w = PB.poisson_weights(lam_t, nmax)
    dmax = max(degrees)
    out, clamped = {}, []
    for n in range(1, nmax + 1):
        if w[n] < 1e-18:
            break
        pts = grids[n]
        wts = dens[n] * h
        wts = wts / wts.sum()
        gv = np.asarray(g(pts), dtype=float)
        mean = float(np.sum(wts * gv))
        var = float(np.sum(wts * (gv - mean) ** 2))
        B = stratum_vander(n, pts, dmax)
        sw = np.sqrt(wts)
        res = {}
        for d in degrees:
            A = sw[:, None] * B[:, :d + 1]
            coef, *_ = np.linalg.lstsq(A, sw * gv, rcond=None)
            r = gv - B[:, :d + 1] @ coef
            rm = float(np.sum(wts * r))
            rv = float(np.sum(wts * (r - rm) ** 2))
            # A projection residual cannot exceed the variance it is a residual OF.
            # In the far count tail `g(S_n)` is constant to float precision -- at
            # V5 the digital's stratum 16 has variance 2.1e-84 while the lstsq
            # returns 1.2e-32 of residual, pure cancellation noise, and the
            # unclamped `res / sqrt(var)` term in `deterministic_composition` then
            # contributes 5.8e-02 against the real strata's 1e-04 and crushes the
            # predicted gain from 23x to 1.3x. The clamp is exact arithmetic, not a
            # cutoff; `clamped` counts where it bound so it is visible, not silent.
            if rv > var:
                clamped.append((n, d, rv / var if var > 0 else float("inf")))
                rv = var
            res[d] = rv
        out[n] = (w[n], var, res)
    return out, clamped


def deterministic_composition(g, degrees, lam_t, nmax, global_var, global_resid):
    """The three variance lines of the docstring, as gain factors over `r1`."""
    per, clamped = per_stratum_variances(g, degrees, lam_t, nmax)
    sw = sum(wn * math.sqrt(vn) for wn, vn, _ in per.values())
    var_r3 = sw ** 2
    rows = {}
    for d in degrees:
        tail = sum(wn * res[d] / math.sqrt(vn) if vn > 0 else 0.0
                   for wn, vn, res in per.values())
        var_c = sw * tail
        rows[d] = {
            "var_r3_plus_cv": var_c,
            "gain_vs_r1": math.sqrt(global_var / var_c) if var_c > 0 else float("inf"),
            "gain_vs_r3": math.sqrt(var_r3 / var_c) if var_c > 0 else float("inf"),
            "gain_vs_global_cv": (math.sqrt(global_resid[d] / var_c)
                                  if var_c > 0 else float("inf")),
        }
    return {"var_r1": global_var, "var_r3": var_r3,
            "float_clamped_strata": [[int(n), int(d), float(x)] for n, d, x in clamped],
            "gain_r3_vs_r1": math.sqrt(global_var / var_r3) if var_r3 > 0 else 0.0,
            "per_degree": rows,
            "strata": {str(n): {"w": wn, "var": vn,
                                "resid": {str(d): res[d] for d in degrees}}
                       for n, (wn, vn, res) in per.items()}}


def validate_stratum_means(degrees, lam_t, nmax):
    """The exact per-stratum basis means against the convolution quadrature, at `h`
    and `2h`.

    This is the composed estimator's ONLY exact input and the one thing a solver
    would have to get right, so it is checked the same way `probe_smooth` checks the
    global means: if the gap falls by 4 when `h` halves it is the rectangle rule's
    own O(h^2) error and the exact side is the moments. Anything else would mean the
    rational arithmetic is wrong and every gain below is fiction."""
    dmax = max(degrees)
    _m, per_count = PB.S_moments_exact(dmax, lam_t, nmax)
    w = PB.poisson_weights(lam_t, nmax)
    gaps = {}
    for h in (PB.HGRID, 2.0 * PB.HGRID):
        dens, grids = W._jump_sum_densities(h, nmax, PB.LO, PB.SCALE, PB.A_, PB.B_)
        worst = 0.0
        for n in range(1, nmax + 1):
            if w[n] < 1e-18:
                break
            mu, _ab = stratum_basis_means(n, dmax, per_count)
            wt = dens[n] * h
            wt = wt / wt.sum()
            B = stratum_vander(n, grids[n], dmax)
            q = np.array([float(np.sum(wt * B[:, k])) for k in range(dmax + 1)])
            rel = np.abs(q - mu) / np.maximum(np.abs(mu), 1e-12)
            worst = max(worst, float(rel.max()))
        gaps[h] = worst
    return gaps


# =============================================================================
def run(lam_t, nmax, s_hi, ref_hinge, label, tag):
    dmax_g = max(PB.DEGREES)
    _s_mom, per_count = PB.S_moments_exact(max(dmax_g, max(DEG_STRAT)), lam_t, nmax)
    pts, wts = PB.law_of_S(PB.HGRID, nmax, lam_t)
    Pg = PB.legendre_in_S(dmax_g, s_hi)
    mu_global = PB.basis_means_exact(Pg, per_count, lam_t, nmax)
    full = PB.basis_matrix(pts, dmax_g, s_hi)

    print(f"\n{'=' * 78}\n=== {label} ===\n{'=' * 78}")
    truths = {name: PB.truth(g, PB.HGRID, nmax, lam_t) for name, _, g in PB.PAYOFFS}
    hg = abs(truths["hinge (V1 itself)"] - ref_hinge) / ref_hinge
    print(f"self-check: generic truth engine vs this entry's frozen hinge literal "
          f"-> relative gap {hg:.2e}")
    smgap = validate_stratum_means(DEG_STRAT, lam_t, nmax)
    hs = sorted(smgap)
    print(f"self-check: EXACT per-stratum basis means vs the convolution quadrature "
          f"-> {smgap[hs[0]]:.2e} at h, {smgap[hs[1]]:.2e} at 2h, ratio "
          f"{smgap[hs[1]] / max(smgap[hs[0]], 1e-300):.1f}")

    # ---- deterministic -------------------------------------------------------
    det = {}
    print("\n--- deterministic: does the per-stratum residual beat the lever's own "
          "variance? ---")
    print("    (unstratified composition only -- the stratified sampler has no "
          "closed-form variance)")
    print(f"\n{'payoff':<20}{'r3 vs r1':>11}  "
          + "".join(f"{'+cv' + str(d) + ' vs r3':>14}" for d in DEG_STRAT))
    for name, _raw, g in PB.PAYOFFS:
        mean, var, gains = PB.projection_table(g, full, pts, wts, PB.DEGREES)
        gres = {d: gains[d][1] * var for d in PB.DEGREES}
        gres_s = {d: (gres[d] if d in gres else
                      gains[min(PB.DEGREES, key=lambda x: abs(x - d))][1] * var)
                  for d in DEG_STRAT}
        dc = deterministic_composition(g, DEG_STRAT, lam_t, nmax, var, gres_s)
        dc["global_mean"], dc["global_var"] = mean, var
        det[name] = dc
        print(f"{name:<20}{dc['gain_r3_vs_r1']:10.1f}x  "
              + "".join(f"{dc['per_degree'][d]['gain_vs_r3']:12.1f}x "
                        for d in DEG_STRAT))

    # ---- simulated -----------------------------------------------------------
    print(f"\n--- simulated: {len(PB.SEEDS)} paired seeds at {PB.NPATH:,} paths ---")
    rungs = ["r1 cond", "r3 enum-wt", "r4 enum-wt-strat"]
    rungs += [f"r3+cv{d}" for d in DEG_STRAT] + [f"r4+cv{d}" for d in DEG_STRAT]
    rungs += [f"cv{d} on r1" for d in DEG_STRAT]
    errs = {name: {r: [] for r in rungs} for name, _, _ in PB.PAYOFFS}
    signed = {name: {r: [] for r in rungs} for name, _, _ in PB.PAYOFFS}
    conds: dict = {}

    for si, sd in enumerate(PB.SEEDS):
        s_shared = PB.sample_S(np.random.default_rng(sd), PB.NPATH, lam_t)
        prep = PB.cv_prepare(PB.basis_matrix(s_shared, dmax_g, s_hi))
        for name, _raw, g in PB.PAYOFFS:
            Q = truths[name]
            p3, c3, k3 = r_enum_cv(np.random.default_rng(sd), g, True, False,
                                   DEG_STRAT, per_count, lam_t)
            p4, c4, k4 = r_enum_cv(np.random.default_rng(sd), g, True, True,
                                   DEG_STRAT, per_count, lam_t)
            ref3 = PB.r_enum(np.random.default_rng(sd), g, True, False, lam_t)
            ref4 = PB.r_enum(np.random.default_rng(sd), g, True, True, lam_t)
            assert abs(p3 - ref3) < 1e-14 * max(abs(ref3), 1e-30), (name, p3, ref3)
            assert abs(p4 - ref4) < 1e-14 * max(abs(ref4), 1e-30), (name, p4, ref4)
            gvs = np.asarray(g(s_shared))
            gcv, _cond = PB.cv_on_sample(prep, mu_global, gvs, DEG_STRAT)
            vals = {"r1 cond": PB.r1_cond(np.random.default_rng(sd), g, lam_t),
                    "r3 enum-wt": p3, "r4 enum-wt-strat": p4}
            for d in DEG_STRAT:
                vals[f"r3+cv{d}"] = c3[d]
                vals[f"r4+cv{d}"] = c4[d]
                vals[f"cv{d} on r1"] = gcv[d]
            for r, v in vals.items():
                errs[name][r].append(abs(v - Q) / abs(Q))
                signed[name][r].append((v - Q) / abs(Q))
            conds[name] = {"r3": k3, "r4": k4}
        print(f"  seed {sd} done ({si + 1}/{len(PB.SEEDS)})", flush=True)

    # ---- the 2x2 that answers the question -----------------------------------
    nall = len(PB.SEEDS)
    print(f"\n--- the composition 2x2 at the pre-registered degree {PREREG}, "
          f"reduced over all {nall} seeds ---")
    print("    † = one side of the cell is below the truth's own 1e-7 resolution,")
    print("      so the cell is not a measurement whatever it reads.")
    print(f"\n{'payoff':<20}{'med r4':>11}{'med r4+cv':>11}  "
          f"{'r4+cv vs r4':>25}{'  r4+cv vs cv (global)':>25}"
          f"{'  r3+cv vs r4':>25}  verdict")
    summary = {}
    for name, _, _g in PB.PAYOFFS:
        E = errs[name]
        m4 = float(np.median(E["r4 enum-wt-strat"]))
        m4c = float(np.median(E[f"r4+cv{PREREG}"]))
        mg = float(np.median(E[f"cv{PREREG} on r1"]))
        m3c = float(np.median(E[f"r3+cv{PREREG}"]))
        a = PB.paired(E[f"r4+cv{PREREG}"], E["r4 enum-wt-strat"], nall)
        b = PB.paired(E[f"r4+cv{PREREG}"], E[f"cv{PREREG} on r1"], nall)
        c = PB.paired(E[f"r3+cv{PREREG}"], E["r4 enum-wt-strat"], nall)

        def mk(cell, lo, hi):
            bad = min(lo, hi) < TRUTH_FLOOR
            tag_ = "†" if bad else (
                "W" if (cell[3] < 0.05 and cell[0] > 1) else
                ("L" if (cell[3] < 0.05 and cell[0] < 1) else " "))
            return f"{cell[0]:10.3f}x {cell[1]:2d}/{cell[2]} p={cell[3]:6.4f}{tag_}"

        if min(m4, m4c) < TRUTH_FLOOR:
            v = "VOID: at the truth floor"
        elif a[3] >= 0.05:
            v = "CV adds nothing on top (tie)"
        elif a[0] > 1:
            v = ("COMPOSES" if (b[3] < 0.05 and b[0] > 1) else
                 "adds, but not beyond the CV alone")
        else:
            v = "CV on top HURTS"
        summary[name] = {
            "median_r4": m4, "median_r4_cv": m4c, "median_global_cv": mg,
            "median_r3_cv": m3c, "prereg_degree": PREREG,
            "r4cv_vs_r4": list(a), "r4cv_vs_globalcv": list(b),
            "r3cv_vs_r4": list(c), "verdict": v,
            "det_gain_r3_vs_r1": det[name]["gain_r3_vs_r1"],
            "det_gain_cv_vs_r3": det[name]["per_degree"][PREREG]["gain_vs_r3"],
            "void": min(m4, m4c) < TRUTH_FLOOR,
        }
        print(f"{name:<20}{m4:10.3e} {m4c:10.3e}  {mk(a, m4, m4c)}"
              f"  {mk(b, m4c, mg)}  {mk(c, m3c, m4)}  {v}")

    print(f"\n--- is the COMPOSED estimator biased? signed relative error over "
          f"{nall} seeds ---")
    print("    probe_bias.py found the GLOBAL exact-moment control variate biased in")
    print("    its own estimated coefficients at high degree (t = 9.5 on the hinge at")
    print("    d = 8). The per-stratum form fits its coefficients on as few as 200")
    print("    draws inside the small counts, so it is the more exposed construction")
    print("    and the gains above mean nothing if it is biased: a bias does not")
    print("    shrink with the path count the way the variance does.")
    print(f"\n{'payoff':<20}{'estimator':<12}{'mean':>12}{'sd':>12}"
          f"{'sigma(mean)':>13}{'t':>8}{'one-sign':>10}")
    bias = {}
    for name, _, _ in PB.PAYOFFS:
        for r in ("r4 enum-wt-strat", f"r4+cv{PREREG}", f"r3+cv{PREREG}", "r4+cv5"):
            a = np.array(signed[name][r])
            sd = float(a.std(ddof=1))
            sem = sd / math.sqrt(len(a))
            t = float(a.mean()) / sem if sem > 0 else 0.0
            frac = max(float((a > 0).mean()), float((a < 0).mean()))
            bias[f"{name}|{r}"] = {"mean": float(a.mean()), "sd": sd,
                                   "sem": sem, "t": t, "one_sign_fraction": frac}
            print(f"{name:<20}{r:<12}{a.mean():12.3e}{sd:12.3e}{sem:13.3e}"
                  f"{t:8.2f}{frac:10.3f}")

    print(f"\n--- the full ladder, all {nall} seeds, vs r1 and vs r4 ---")
    for name, _, _ in PB.PAYOFFS:
        E = errs[name]
        print(f"\n  {name}   truth {truths[name]:.6e}")
        print(f"    {'estimator':<17}{'med err':>11}{'spread':>9}  "
              f"{'vs r1':>22}  {'vs r4':>22}")
        for r in rungs:
            e = E[r]
            cells = []
            for dref in (E["r1 cond"], E["r4 enum-wt-strat"]):
                if dref is e:
                    cells.append(f"{'-':>22}")
                    continue
                gmr, nw, n, pv = PB.paired(e, dref, nall)
                mk2 = "W" if (pv < 0.05 and gmr > 1) else (
                    "L" if (pv < 0.05 and gmr < 1) else " ")
                cells.append(f"{gmr:9.3f}x {nw:2d}/{n} p={pv:6.4f}{mk2}")
            med = float(np.median(e))
            dag = "†" if med < TRUTH_FLOOR else " "
            print(f"    {r:<17}{med:10.3e}{dag}{max(e) / max(min(e), 1e-300):8.1f}  "
                  + "  ".join(cells))

    out = {"config": {"lam_T": lam_t, "nmax": nmax, "s_hi": float(s_hi),
                      "label": label, "seeds": PB.SEEDS, "paths": PB.NPATH,
                      "stratum_degrees": list(DEG_STRAT), "prereg_degree": PREREG,
                      "truth_floor": TRUTH_FLOOR},
           "truths": truths, "hinge_self_check_relative_gap": hg,
           "deterministic": det, "errors": errs, "signed_errors": signed,
           "bias": bias,
           "stratum_mean_quadrature_gap": {str(k): v for k, v in smgap.items()},
           "summary": summary,
           "stratum_basis_condition_last_seed": conds}
    path = os.path.join(HERE, f"probe_compose_{tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {path}")
    return out


def main():
    run(PB.LAM * PB.T, PB.NMAX, PB.S_HI, 8.8587164987596004e-03,
        "V1  lam T = 0.30  (sde_jump_series_moderate)", "lam030")
    run(1.50, 24, Fraction(64, 5), 2.9337076730347006e-01,
        "V5  lam T = 1.50  (sde_jump_series_common)", "lam150")


if __name__ == "__main__":
    main()
