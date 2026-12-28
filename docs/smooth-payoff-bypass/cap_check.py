"""Is §7.11's removal cap consistent with the 606x that V1's two levers reach?

§7.11 (and `win-candidates-10/BUILD.md` §6) publishes a quantitative ceiling on
composition depth:

    naive relative error    = sqrt(prod(1+v_k)/N) * CV_payoff
    deepest removal's error = sqrt(w/N) * CV_payoff        (`w` = residual share)
    removal gain            = sqrt(prod(1+v_k)/w)
    and, since a correct naive solver must pass the gate,
    sqrt(prod(1+v_k)) <= gate*sqrt(N)/CV_payoff            ( = 150.3 on P1 )

giving "**~87x for a flat ladder**" and ~1065x for P1's unequal one. Probe B then
measured V1's enumeration lever composed with a per-stratum control variate at
**606x** over conditional Monte Carlo. Either the cap's `CV_payoff` term is doing
work I am not accounting for, or the cap is narrower than its wording suggests.

This script decides it at $0, in three parts:

  A. Reproduce P1's published arithmetic (150.3, ~87x, ~1065x, 64.23x) from P1's
     own stated inputs. If that does not come back, the formula as published is
     not self-consistent and nothing downstream of it can be trusted.
  B. Instantiate the SAME cap on V1 and V5 from exactly-computed variances --
     their own gate, path count and payoff -- rather than reusing P1's 87x, which
     is specific to P1's gate, N and CV_payoff.
  C. Split the composed gain into its removal half and its projection half and
     ask which half, if either, needs §7.11's control-variate exemption.

Everything here is EXACT quadrature against the same law of `S` the probe's truth
uses, plus the per-path variances `probe_compose_*.json` already recorded. Two
cross-checks guard it: the conditional variance must reproduce the compose
probe's `global_var`, and the predicted naive error must reproduce `r0 direct`'s
measured median. Nothing is graded through the harness, so -- per §8.4 -- these
are design numbers; the published headlines they bear on are not restated here.
"""

import json
import math
import os

import numpy as np
import probe_smooth as PB
from scipy.stats import norm as _norm

HERE = os.path.dirname(os.path.abspath(__file__))

HINGE = "hinge (V1 itself)"

# --- the two entries, from benchmark/problems.py --------------------------------
ENTRIES = {
    "V1": dict(slug="sde_jump_series_moderate", lam_t=0.30, gate=0.08, N=400_000,
               nmax=14, s_hi=7.2, tag="lam030",
               frozen=8.8587164987596004e-03),
    "V5": dict(slug="sde_jump_series_common", lam_t=1.50, gate=0.025, N=400_000,
               nmax=24, s_hi=12.8, tag="lam150",
               frozen=2.9337076730347006e-01),
}

# --- P1's stated inputs, from win-candidates-10/BUILD.md §6 ---------------------
P1 = dict(gate=0.12, N=1_000_000,
          v=(2.0048, 1.9867, 1.9825, 2.0117),
          w=0.0199,
          naive_err=7.2383e-03,
          published_cv_payoff=0.798,
          published_bound=150.3,
          published_flat=87.0,
          published_unequal=1065.0,
          published_prediction=64.23,
          measured_composition=65.773)


# =============================================================================
# exact conditional moments of the hinge
# =============================================================================
def hinge_g(s):
    """`E[(X0 e^{m0+s+sT Z} - K)+]` -- the probe's own Rao-Blackwellised value."""
    return np.asarray(PB._hinge_g(s), dtype=float)


def hinge_h2(s):
    """`E[(X0 e^{m0+s+sT Z} - K)+^2]`, the conditional SECOND moment, in closed form.

    With `A = X0 e^{m0+s}` and `d = ln(K/A)/sT` the option pays when `Z > d`, and
    each of the three terms of `(X-K)^2` is a shifted normal tail:
        E[X^2 1] = A^2 e^{2 sT^2} Phi(2 sT - d),  E[X 1] = A e^{sT^2/2} Phi(sT - d).
    """
    s = np.asarray(s, dtype=float)
    sT, Kk = PB.ST, PB.K
    A = PB.X0 * np.exp(PB.M0 + s)
    d = (np.log(Kk / A)) / sT
    e2 = A ** 2 * math.exp(2.0 * sT ** 2) * _norm.cdf(2.0 * sT - d)
    e1 = A * math.exp(0.5 * sT ** 2) * _norm.cdf(sT - d)
    return e2 - 2.0 * Kk * e1 + Kk ** 2 * _norm.cdf(-d)


def moments_under_S(fn, lam_t, nmax, h=PB.HGRID, richardson=True):
    """`E[fn(S)]` by the probe's own convolution quadrature, Richardson-extrapolated."""
    def at(hh):
        pts, wts = PB.law_of_S(hh, nmax, lam_t)
        return float(np.sum(wts * np.asarray(fn(pts), dtype=float)))
    fine = at(h)
    if not richardson:
        return fine
    return fine + (fine - at(2.0 * h)) / 3.0


# =============================================================================
# part A -- reproduce P1's published cap arithmetic
# =============================================================================
def part_a():
    prod = 1.0
    for v in P1["v"]:
        prod *= (1.0 + v)
    sqrt_prod = math.sqrt(prod)
    # CV_payoff implied by the naive rung's own measured error
    cv_payoff = P1["naive_err"] * math.sqrt(P1["N"]) / sqrt_prod
    bound = P1["gate"] * math.sqrt(P1["N"]) / cv_payoff
    v_bar = sum(P1["v"]) / len(P1["v"])
    flat = bound / math.sqrt(1.0 + v_bar)       # deepest removal leaves one full layer
    unequal = bound / math.sqrt(P1["w"])        # P1's own 2% residual
    prediction = math.sqrt(prod / P1["w"])
    # the same cap in the assumption-free form, for comparison with V1 / V5
    slack = P1["gate"] / P1["naive_err"]
    flat_w = (1.0 + v_bar) / prod
    flat_from_slack = slack / math.sqrt(flat_w)
    out = dict(prod_one_plus_v=prod, sqrt_prod=sqrt_prod,
               cv_payoff=cv_payoff, bound=bound, v_bar=v_bar,
               flat_ceiling=flat, unequal_ceiling=unequal,
               removal_gain_prediction=prediction,
               slack=slack, flat_w=flat_w, flat_ceiling_from_slack=flat_from_slack,
               measured_composition=P1["measured_composition"],
               reproduces={k: abs(mine - pub) / pub < 0.02 for k, mine, pub in (
                   ("cv_payoff", cv_payoff, P1["published_cv_payoff"]),
                   ("bound", bound, P1["published_bound"]),
                   ("flat", flat, P1["published_flat"]),
                   ("unequal", unequal, P1["published_unequal"]),
                   ("prediction", prediction, P1["published_prediction"]))})
    return out


# =============================================================================
# part B -- instantiate the same cap on V1 / V5
# =============================================================================
def part_b(name):
    e = ENTRIES[name]
    lam_t, nmax, N, gate = e["lam_t"], e["nmax"], e["N"], e["gate"]

    truth = moments_under_S(hinge_g, lam_t, nmax)
    eg2 = moments_under_S(lambda s: hinge_g(s) ** 2, lam_t, nmax)
    eh2 = moments_under_S(hinge_h2, lam_t, nmax)

    v_total = eh2 - truth ** 2            # per-path variance, direct sampling
    v_cond = eg2 - truth ** 2             # per-path variance, Gaussian integrated out
    # the no-jump payoff, for the factorised reading of CV_payoff
    v_base = float(hinge_h2(0.0)) - float(hinge_g(0.0)) ** 2

    cv_total = math.sqrt(v_total) / truth
    cv_cond = math.sqrt(v_cond) / truth
    err_naive = cv_total / math.sqrt(N)   # the i.i.d. direct sampler's relative SE

    with open(os.path.join(HERE, f"probe_compose_{e['tag']}.json")) as fh:
        comp = json.load(fh)
    det = comp["deterministic"][HINGE]
    summ = comp["summary"][HINGE]
    smooth_name = "probe_smooth.json" if name == "V1" else "probe_v5.json"
    with open(os.path.join(HERE, smooth_name)) as fh:
        sm = json.load(fh)

    def rms(d, rung):
        """RMS relative error over the 48 seeds -- an estimate of the rung's own
        standard error. The probes store `abs(v - Q)/abs(Q)`, already RELATIVE,
        so nothing is divided by the truth here. The median is ~0.67 of a normal
        standard error; RMS estimates the variance directly, which is what a
        variance SHARE needs."""
        e = np.asarray(d["errors"][HINGE][rung], dtype=float)
        return float(np.sqrt(np.mean(e ** 2)))

    def median(d, rung):
        return float(np.median(np.asarray(d["errors"][HINGE][rung], dtype=float)))

    # Only RATIOS of measured rungs are used, anchored on `r3`'s DETERMINISTIC
    # per-path variance, so one consistent scale carries the whole ladder:
    #     v(rung) = var_r3 * (rms(rung) / rms(r3))^2 .
    rms_r3 = rms(comp, "r3 enum-wt")

    def veff(rung):
        return det["var_r3"] * (rms(comp, rung) / rms_r3) ** 2

    rungs = {
        "r0 direct": dict(v=v_total, source="exact"),
        "r1 cond": dict(v=v_cond, source="exact"),
        "r3 enum-wt": dict(v=det["var_r3"], source="deterministic"),
        "r4 enum-wt-strat": dict(v=veff("r4 enum-wt-strat"), source="rms, 48 seeds"),
        "r4+cv3": dict(v=veff("r4+cv3"), source="rms, 48 seeds"),
        "r4+cv5": dict(v=veff("r4+cv5"), source="rms, 48 seeds"),
        "cv3 on r1": dict(v=veff("cv3 on r1"), source="rms, 48 seeds"),
    }
    for r in rungs.values():
        r["share_w"] = r["v"] / v_total
        r["rel_err_at_N"] = math.sqrt(r["v"] / N) / truth
        r["gain_vs_r0"] = math.sqrt(v_total / r["v"])
        r["gain_vs_r1"] = math.sqrt(v_cond / r["v"])
        # the cap, in its assumption-free form: gain <= gate / err(rung)
        r["ceiling_at_its_own_w"] = gate / r["rel_err_at_N"]

    slack = gate / err_naive              # how far inside its gate the naive rung sits
    # §7.11's cap, rearranged into the form that needs no factorisation at all:
    #     ceiling(w) = slack / sqrt(w),   slack = gate / err_naive .
    # (On P1: slack 16.58x and a flat w of (1+v)/prod = 0.0372 give 86.0x, which
    # is the published ~87x. The two forms are algebraically the same thing.)
    # The factorised reading, for comparison: V1/V5 have exactly ONE removable
    # jump layer, so "the deepest removal leaves one full layer sampled" means
    # leaving the whole of it -- the naive estimator -- and the flat ceiling
    # DEGENERATES to the slack identically. It is reported to make that visible,
    # not because it is an independent number.
    v_jump_layer = v_total / v_base - 1.0
    cv_payoff_factorised = math.sqrt(v_base) / truth
    bound_factorised = gate * math.sqrt(N) / cv_payoff_factorised
    flat_ceiling = bound_factorised / math.sqrt(1.0 + v_jump_layer)

    # cross-checks -- the two rungs whose variance is known exactly also have a
    # measured column, so the RMS scale can be validated rather than assumed.
    checks = dict(
        rms_vs_exact_se=dict(
            r0=dict(rms=rms(sm, "r0 direct"),
                    predicted_se=math.sqrt(v_total / N) / truth,
                    ratio=rms(sm, "r0 direct") / (math.sqrt(v_total / N) / truth)),
            r1=dict(rms=rms(comp, "r1 cond"),
                    predicted_se=math.sqrt(v_cond / N) / truth,
                    ratio=rms(comp, "r1 cond") / (math.sqrt(v_cond / N) / truth)),
            r3=dict(rms=rms_r3,
                    predicted_se=math.sqrt(det["var_r3"] / N) / truth,
                    ratio=rms_r3 / (math.sqrt(det["var_r3"] / N) / truth))),
        median_over_rms=dict(
            r0=median(sm, "r0 direct") / rms(sm, "r0 direct"),
            r1=median(comp, "r1 cond") / rms(comp, "r1 cond"),
            r4=median(comp, "r4 enum-wt-strat") / rms(comp, "r4 enum-wt-strat")),
        cond_var_vs_probe=dict(mine=v_cond, probe=det["global_var"],
                               rel_gap=abs(v_cond - det["global_var"]) / det["global_var"]),
        truth_vs_frozen=dict(mine=truth, frozen=e["frozen"],
                             rel_gap=abs(truth - e["frozen"]) / e["frozen"]),
        naive_err_predicted_vs_measured=dict(
            predicted=err_naive,
            measured_rms=rms(sm, "r0 direct"),
            measured_median=median(sm, "r0 direct")),
        bypass_cv3_measured_vs_deterministic=dict(
            measured=rungs["cv3 on r1"]["gain_vs_r1"],
            deterministic=sm["deterministic"][HINGE]["gains"]["3"],
            residual_share=sm["deterministic"][HINGE]["residual_share"]["3"]),
        cv_cond_vs_published=dict(mine=cv_cond,
                                  published=8.19 if name == "V1" else 2.77),
    )

    return dict(entry=name, slug=e["slug"], gate=gate, N=N, lam_t=lam_t,
                truth=truth, v_total=v_total, v_cond=v_cond, v_base=v_base,
                cv_total=cv_total, cv_cond=cv_cond, err_naive_rel=err_naive,
                naive_passes=bool(err_naive <= gate), slack=slack,
                gaussian_share_removed=(v_total - v_cond) / v_total,
                factorised=dict(v_jump_layer=v_jump_layer,
                                cv_payoff=cv_payoff_factorised,
                                bound=bound_factorised,
                                flat_ceiling_one_layer_left=flat_ceiling),
                rungs=rungs, checks=checks,
                published_r4cv_vs_r4=summ["r4cv_vs_r4"][0])


# =============================================================================
# part C -- which half needs the exemption?
# =============================================================================
def part_c(b):
    """Which half, if either, needs §7.11's exemption?

    `composed = removal x projection` is an ALGEBRAIC IDENTITY when the
    projection half is read off the composed rung, so it is not reported as a
    measurement. The testable statement is whether the control variate's
    STANDALONE value -- its gain in the bypass position, on `r1`, where it does
    not see the enumeration at all -- multiplies with the removal's.
    """
    r = b["rungs"]
    removal = r["r4 enum-wt-strat"]["gain_vs_r1"]
    bypass = r["cv3 on r1"]["gain_vs_r1"]
    # The standalone CV has TWO defensible values and the multiplicativity verdict
    # moves with the choice, so both are reported. The measured column fits the
    # cubic's coefficients on the same sample it corrects, which flatters it
    # in-sample; the deterministic column is the asymptotic L2 factor at exact
    # coefficients. On V1 they are 34% apart.
    bypass_det = b["checks"]["bypass_cv3_measured_vs_deterministic"]["deterministic"]
    composed = r["r4+cv3"]["gain_vs_r1"]
    flat = b["factorised"]["flat_ceiling_one_layer_left"]
    floor_ceiling = b["err_naive_rel"] / PB.TRUTH_FLOOR
    return dict(
        removal_half=removal,
        bypass_cv_standalone=bypass,
        product_removal_x_bypass=removal * bypass,
        composed=composed,
        composed_over_product=composed / (removal * bypass),
        bypass_cv_deterministic=bypass_det,
        product_with_deterministic_bypass=removal * bypass_det,
        composed_over_product_deterministic=composed / (removal * bypass_det),
        in_sample_inflation=bypass / bypass_det,
        deepest_measured=r["r4+cv5"]["gain_vs_r1"],
        flat_ceiling=flat,
        removal_over_flat_ceiling=removal / flat,
        composed_over_flat_ceiling=composed / flat,
        removal_inside_flat_ceiling=bool(removal <= flat),
        composed_inside_flat_ceiling=bool(composed <= flat),
        truth_floor_ceiling=floor_ceiling,
        deepest_over_truth_floor_ceiling=r["r4+cv5"]["gain_vs_r0"] / floor_ceiling,
        headroom_left_to_truth_floor=floor_ceiling / r["r4+cv5"]["gain_vs_r0"])


def main():
    out = dict(part_a=part_a(), part_b={}, part_c={})
    a = out["part_a"]
    print("=" * 78)
    print("A. P1's published cap arithmetic, re-derived from its own inputs")
    print("=" * 78)
    print(f"  prod(1+v_k)              {a['prod_one_plus_v']:.4f}  "
          f"(sqrt {a['sqrt_prod']:.4f})")
    print(f"  CV_payoff implied        {a['cv_payoff']:.4f}   published 0.798")
    print(f"  bound on sqrt(prod)      {a['bound']:.2f}     published 150.3")
    print(f"  flat-ladder ceiling      {a['flat_ceiling']:.2f}      published ~87")
    print(f"  P1's unequal ceiling     {a['unequal_ceiling']:.1f}    published ~1065")
    print(f"  removal-gain prediction  {a['removal_gain_prediction']:.3f}    "
          f"published 64.23, measured {a['measured_composition']}")
    print(f"  slack gate/err_naive     {a['slack']:.2f}x    flat w "
          f"{a['flat_w']:.5f}  ->  slack/sqrt(w) = "
          f"{a['flat_ceiling_from_slack']:.2f}x  (same number, no factorisation)")
    print(f"  reproduces: {a['reproduces']}")

    for name in ("V1", "V5"):
        b = part_b(name)
        c = part_c(b)
        out["part_b"][name] = b
        out["part_c"][name] = c
        print()
        print("=" * 78)
        print(f"B. {name} ({b['slug']}), gate {b['gate']}, N {b['N']:,}")
        print("=" * 78)
        ch = b["checks"]
        print(f"  truth {b['truth']:.10e} vs frozen literal  "
              f"rel gap {ch['truth_vs_frozen']['rel_gap']:.2e}")
        print(f"  Var(g) {b['v_cond']:.6e} vs probe global_var  "
              f"rel gap {ch['cond_var_vs_probe']['rel_gap']:.2e}")
        print(f"  CV(g) {b['cv_cond']:.3f} vs published "
              f"{ch['cv_cond_vs_published']['published']}")
        nv = ch["naive_err_predicted_vs_measured"]
        print(f"  naive rel err predicted {nv['predicted']:.5f}  measured rms "
              f"{nv['measured_rms']:.5f}  median {nv['measured_median']:.5f}")
        rv = ch["rms_vs_exact_se"]
        print("  rms / exact SE:  " + "  ".join(
            f"{k} {rv[k]['ratio']:.3f}" for k in ("r0", "r1", "r3")))
        print("  median / rms:    " + "  ".join(
            f"{k} {v:.3f}" for k, v in ch["median_over_rms"].items()))
        print(f"  CV_total {b['cv_total']:.3f}   naive passes gate: {b['naive_passes']}"
              f"   slack gate/err = {b['slack']:.2f}x")
        print(f"  Gaussian share of the total variance: "
              f"{100*b['gaussian_share_removed']:.2f}%")
        print()
        print(f"  {'rung':<18} {'share w':>11} {'rel err @N':>11} {'vs r0':>9} "
              f"{'vs r1':>9} {'gate/err':>10}")
        for k, r in b["rungs"].items():
            print(f"  {k:<18} {r['share_w']:>11.3e} {r['rel_err_at_N']:>11.3e} "
                  f"{r['gain_vs_r0']:>9.2f} {r['gain_vs_r1']:>9.2f} "
                  f"{r['ceiling_at_its_own_w']:>10.1f}")
        print()
        bc = ch["bypass_cv3_measured_vs_deterministic"]
        print(f"  bypass cv3: measured {bc['measured']:.2f}x vs deterministic "
              f"{bc['deterministic']:.2f}x  (residual share "
              f"{bc['residual_share']:.3e})")
        print(f"  factorised reading: one removable jump layer at relative variance "
              f"{b['factorised']['v_jump_layer']:.4f}")
        print(f"    CV_payoff (no-jump payoff) {b['factorised']['cv_payoff']:.4f}"
              f"   bound on sqrt(prod) {b['factorised']['bound']:.2f}")
        print(f"    flat-ladder ceiling, one full layer left sampled: "
              f"{b['factorised']['flat_ceiling_one_layer_left']:.2f}x"
              f"   (= the slack, identically: ONE layer, so leaving it sampled"
              f" IS the naive estimator)")
        print()
        print(f"C. {name}")
        print(f"   removal alone (r4 vs r1)        {c['removal_half']:10.2f}x")
        print(f"   CV alone, bypass position      {c['bypass_cv_standalone']:10.2f}x")
        print(f"   their product                  "
              f"{c['product_removal_x_bypass']:10.2f}x")
        print(f"   composed (r4+cv3 vs r1)        {c['composed']:10.2f}x   "
              f"composed/product {c['composed_over_product']:.3f}")
        print(f"   same, with the DETERMINISTIC standalone CV "
              f"({c['bypass_cv_deterministic']:.2f}x): product "
              f"{c['product_with_deterministic_bypass']:.2f}x, ratio "
              f"{c['composed_over_product_deterministic']:.3f}  "
              f"(in-sample inflation {c['in_sample_inflation']:.3f})")
        print(f"   deepest measured (r4+cv5)      {c['deepest_measured']:10.2f}x")
        print(f"   §7.11 flat ceiling, this entry {c['flat_ceiling']:10.2f}x   "
              f"removal is {c['removal_over_flat_ceiling']:.1f}x past it, "
              f"composed {c['composed_over_flat_ceiling']:.1f}x")
        print(f"   truth-floor ceiling            "
              f"{c['truth_floor_ceiling']:10.0f}x   "
              f"headroom left {c['headroom_left_to_truth_floor']:.1f}x")

    with open(os.path.join(HERE, "cap_check.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print()
    print("wrote cap_check.json")


if __name__ == "__main__":
    main()
