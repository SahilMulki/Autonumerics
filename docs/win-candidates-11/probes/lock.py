"""Exact variance shares for the regime-occupation ladder -- DESIGN PROBE ONLY.

Every number here is an EXACT per-path variance computed by quadrature against the
occupation-time law, not a sampled one, so the rung ordering carries no Monte Carlo noise
of its own.  It is still not publishable: the published ladder has to be re-measured
through `runner.run_solver`, per `wc9-publish-only-harness-graded-ladders`.

The conditional second moment of a call is closed form, which is what makes the shares
exact:  with forward F, total variance S, sd = sqrt(S), d1 = (ln(F/K) + S/2)/sd,

    E[(X - K)^+^2 | F, S] = F^2 e^{S} Phi(d1 + sd) - 2 K F Phi(d1) + K^2 Phi(d1 - sd).

Rungs, each one a legal estimator of the same functional:

  r0  direct            sample the chain, the Brownian motion and the residual shock
  r1  cond-bs           sample the chain and the shock; integrate the Brownian part exactly
  r2  exact-tau         sample the shock only; integrate tau against its own law (atom
                        included) and the Brownian part exactly
  r3  exact-both        deterministic -- shown for the ceiling, NOT a legal rung: the
                        two-count anti-hardcoding gate fails a constant functional
  cv0 cv-on-direct      degree-d polynomial control variate in tau on r0, exact moments
  cv1 cv-on-cond        the same control variate on r1 -- the bypass this entry survives
                        or does not
"""

import json
import os

import numpy as np
import truth as Tt
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
NQ, NU, PANELS = 240, 120, 10


def _nodes(**kw):
    """Quadrature over the TRIGGERED region in tau (atom included) and over the shock's U.

    Returned as four SEPARATE one-dimensional arrays rather than a ravelled outer product.
    The ravelled form is what produced this probe's first two wrong answers: the tau weights
    sum to the triggered mass (0.3158) while the uniform's sum to 1, and collapsing the two
    axes makes it easy to divide a conditional expectation by the wrong normaliser or to
    leave a `wu` factor inside it.  Keeping the axes apart makes each sum say which variable
    it is averaging over.
    """
    P = {**Tt.Q1, **kw}
    T, tstar = P["T"], P["tstar"]
    tcap = float(P.get("tcap", T))           # upper edge of the corridor; T = one-sided
    uu, wu = Tt._gl(NU, 0.0, 1.0)
    if tcap >= T:
        edges = [tstar] + [T - (T - tstar) * 0.5 ** k for k in range(1, PANELS)] + [T]
    else:
        edges = list(np.linspace(tstar, tcap, PANELS + 1))
    tq, wt = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        x, w = Tt._gl(NQ, lo, hi)
        tq.append(x)
        wt.append(w * Tt.occ_density(x, **kw))
    if tcap >= T:                            # the atom at tau = T is inside the corridor
        tq = np.concatenate(tq + [np.array([T])])
        wt = np.concatenate(wt + [np.array([Tt.occ_atom(**kw)])])
    else:
        tq, wt = np.concatenate(tq), np.concatenate(wt)
    return tq, wt, uu, wu


def _cond(tt, uu, **kw):
    """(first moment, second moment) of the payoff given (tau, U), both exact."""
    P = {**Tt.Q1, **kw}
    F = P["X0"] * np.exp(P["mu"] * P["T"] + Tt.res_logshock(uu, **kw))
    S = Tt.sigma_total(tt, **kw)
    sd = np.sqrt(S)
    K = P["K"]
    d1 = (np.log(F / K) + 0.5 * S) / sd
    m1 = F * ndtr(d1) - K * ndtr(d1 - sd)
    m2 = F ** 2 * np.exp(S) * ndtr(d1 + sd) - 2.0 * K * F * ndtr(d1) + K ** 2 * ndtr(d1 - sd)
    return m1, m2


def shares(deg_max=6, **kw):
    tq, wt, uu, wu = _nodes(**kw)
    m1, m2 = _cond(tq[:, None], uu[None, :], **kw)   # both (n_tau, n_u)
    h = float(wt @ m1 @ wu)                  # the functional
    e_g2 = float(wt @ m2 @ wu)               # E[payoff^2] over the whole space
    v0 = e_g2 - h * h                        # r0: direct
    v1 = float(wt @ (m1 ** 2) @ wu) - h * h   # r1: conditional BS
    cu = wt @ m1                             # E[payoff | U], tau integrated out exactly
    v2 = float(wu @ (cu ** 2)) - h * h        # r2: exact tau, shock still sampled
    ct = m1 @ wu                             # E[payoff | tau], the shock integrated out
    v2b = float(wt @ (ct ** 2)) - h * h       # r2b: exact shock, tau still sampled
    out = {
        "hinge": h, "E_g2": e_g2,
        "var_r0_direct": v0, "var_r1_cond_bs": v1, "var_r2_exact_tau": v2,
        "var_r2b_exact_shock": v2b, "var_r3_exact_both": 0.0,
        "share_r1": v1 / v0, "share_r2": v2 / v0, "share_r2b": v2b / v0,
        "gain_r1": float(np.sqrt(v0 / v1)), "gain_r2": float(np.sqrt(v0 / v2)),
        "gain_r2b": float(np.sqrt(v0 / v2b)),
        "gain_r2_over_r1": float(np.sqrt(v1 / v2)),
    }
    # --- the control-variate bypass: polynomial in tau with moments from the generator
    mom = Tt.occ_moments(2 * deg_max, **kw)
    # Cov(payoff, tau^k) = E[ E[payoff|tau,U] tau^k ] - h E[tau^k] is the SAME vector for
    # every base below, because a control variate in tau can only remove the tau-explained
    # part; what differs is the variance it is removed from.
    cov_t = np.array([float((wt * tq ** k) @ m1 @ wu) - h * mom[k]
                      for k in range(1, deg_max + 1)])
    # and the same in the shock's U, whose moments are elementary
    mu_u = [float(wu @ uu ** k) for k in range(0, 2 * deg_max + 1)]
    cov_u = np.array([float(wt @ m1 @ (wu * uu ** k)) - h * mu_u[k]
                      for k in range(1, deg_max + 1)])
    cv = {}
    for var_base, mom_v, cov, label in (
            (v0, mom, cov_t, "cv_tau_on_direct"),
            (v1, mom, cov_t, "cv_tau_on_cond"),
            (v2, mu_u, cov_u, "cv_shock_on_exact_tau")):
        row = {}
        for d in range(1, deg_max + 1):
            G = np.array([[mom_v[i + j] - mom_v[i] * mom_v[j] for j in range(1, d + 1)]
                          for i in range(1, d + 1)])
            # The monomial Gram matrix in a variable supported on (0, 1) is a Hilbert-like
            # matrix: by degree 10 it is numerically singular and the "residual" it returns
            # goes negative, which reads as a gain of 1e7x.  One corridor in the first sweep
            # reported exactly that.  A degree whose solve is past float resolution is not a
            # bypass a solver could write, so it is REFUSED rather than clamped -- clamping
            # to a floor is what hid the breakdown behind a finite-looking number.
            cond = float(np.linalg.cond(G))
            resid = var_base - float(cov[:d] @ np.linalg.solve(G, cov[:d]))
            ok = cond < 1e12 and resid > 0.0
            row[f"deg{d}"] = {
                "var": resid if ok else None, "cond": cond,
                "gain_vs_base": float(np.sqrt(var_base / resid)) if ok else None,
                "refused": not ok,
            }
        cv[label] = row
    out["cv"] = cv
    out["params"] = {k: float(v) for k, v in {**Tt.Q1, **kw}.items()}
    out["cv_shock_moments"] = mu_u[:5]
    out["occ_moments"] = mom[:5]
    out["atom"] = Tt.occ_atom(**kw)
    return out


def main():
    r = shares(deg_max=12)
    print(f"hinge                     {r['hinge']:.10e}   atom mass {r['atom']:.6f}")
    print(f"var r0  direct            {r['var_r0_direct']:.6e}   share 1.000e+00")
    print(f"var r1  cond-bs           {r['var_r1_cond_bs']:.6e}   share {r['share_r1']:.3e}"
          f"   gain {r['gain_r1']:9.3f}x")
    print(f"var r2b exact-shock       {r['var_r2b_exact_shock']:.6e}   share "
          f"{r['share_r2b']:.3e}   gain {r['gain_r2b']:9.3f}x")
    print(f"var r2  exact-tau         {r['var_r2_exact_tau']:.6e}   share {r['share_r2']:.3e}"
          f"   gain {r['gain_r2']:9.3f}x   (over r1: {r['gain_r2_over_r1']:.3f}x)")
    print("\ncontrol variates with exact moments:")
    for lab, row in r["cv"].items():
        print(f"  {lab:<24s} " + "  ".join(
            f"{k}:{'refused' if v['refused'] else format(v['gain_vs_base'], '.3f') + 'x'}"
            for k, v in row.items()))
    with open(os.path.join(HERE, "lock.json"), "w") as fh:
        json.dump(r, fh, indent=1)
    print("\nwrote", os.path.join(HERE, "lock.json"))


if __name__ == "__main__":
    main()
