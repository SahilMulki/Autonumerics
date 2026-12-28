"""Gate calibration for the regime-occupation entry -- DESIGN PROBE ONLY.

`references/sde_manual.md` is not what sets the gate; the WORST LEGAL NAIVE SOLVER is, and
wc7 established that measuring the median instead is how a gate ends up failing correct
solutions.  Two naive routes are legal here and they are not equally accurate:

  exact-in-law   simulate the chain's sojourns exactly, read tau off them, draw ONE normal
                 for log X(T) with variance Sigma(tau) -- no discretisation error at all,
                 so its whole error is Monte Carlo;

  euler-grid     step the chain on the graded grid as a Bernoulli switch with probability
                 r dt and Euler-step X at the same dt -- the route a solver writes if it
                 reads "simulate the SDE" literally.  Carries a dt bias ON TOP of the same
                 Monte Carlo error, and the bias does not average out over seeds.

The gate has to pass the second one at its worst seed.
"""

import json
import os

import numpy as np
import truth as Tt

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = range(1000, 1024)


def naive_exact(n, rng, **kw):
    """Exact in law: tau from the sojourns, one normal for the terminal log price."""
    P = {**Tt.Q1, **kw}
    tau = Tt.occ_sample(n, rng, **kw)
    S = Tt.sigma_total(tau, **kw)
    z = rng.standard_normal(n)
    u = rng.random(n)
    logx = (np.log(P["X0"]) + P["mu"] * P["T"] - 0.5 * S + np.sqrt(S) * z
            + Tt.res_logshock(u, **kw))
    pay = np.maximum(np.exp(logx) - P["K"], 0.0)
    lo, hi = P["tstar"], float(P.get("tcap", P["T"]))
    return float(np.mean(np.where((tau >= lo) & (tau <= hi), pay, 0.0)))


def naive_euler(n, rng, dt=0.01, **kw):
    """The graded grid taken literally: Bernoulli regime switch and an Euler step."""
    P = {**Tt.Q1, **kw}
    nstep = int(round(P["T"] / dt))
    x = np.full(n, float(P["X0"]))
    hi = np.ones(n, dtype=bool)
    tau = np.zeros(n)
    p_hi, p_lo = P["r_hi"] * dt, P["r_lo"] * dt
    for _ in range(nstep):
        sig = np.where(hi, P["sig_hi"], P["sig_lo"])
        dw = rng.standard_normal(n) * np.sqrt(dt)
        x = x * (1.0 + P["mu"] * dt + sig * dw)
        tau += np.where(hi, dt, 0.0)
        flip = rng.random(n) < np.where(hi, p_hi, p_lo)
        hi = np.where(flip, ~hi, hi)
    x = x * np.exp(Tt.res_logshock(rng.random(n), **kw))
    pay = np.maximum(x - P["K"], 0.0)
    lo, hi_e = P["tstar"], float(P.get("tcap", P["T"]))
    return float(np.mean(np.where((tau >= lo) & (tau <= hi_e), pay, 0.0)))


def run(n=1000000, **kw):
    truth = _truth(**kw)
    out = {"truth": truth, "num_paths": n, "params": {**Tt.Q1, **kw}}
    for name, fn in (("exact-in-law", naive_exact), ("euler-grid", naive_euler)):
        errs = []
        for sd in SEEDS:
            v = fn(n, np.random.default_rng(sd), **kw)
            errs.append(abs(v - truth) / abs(truth))
        e = np.array(errs)
        out[name] = {
            "errors": errs, "median": float(np.median(e)), "worst": float(e.max()),
            "p10": float(np.quantile(e, 0.10)), "p90": float(np.quantile(e, 0.90)),
        }
        out[name]["spread_p90_p10"] = out[name]["p90"] / out[name]["p10"]
    return out


def _truth(**kw):
    tq, wt, uu, wu = __import__("lock")._nodes(**kw)
    m1, _ = __import__("lock")._cond(tq[:, None], uu[None, :], **kw)
    return float(wt @ m1 @ wu)


def main():
    kw = dict(a_res=0.08, tstar=0.50, tcap=0.70, K=1.25)
    r = run(1000000, **kw)
    print(f"truth {r['truth']:.10e}   num_paths {r['num_paths']}")
    for k in ("exact-in-law", "euler-grid"):
        d = r[k]
        print(f"  {k:<13s} median {d['median']:.4e}  worst {d['worst']:.4e}"
              f"  p90/p10 {d['spread_p90_p10']:.2f}")
    worst = max(r[k]["worst"] for k in ("exact-in-law", "euler-grid"))
    print(f"\nworst of 48 runs {worst:.4e}  ->  3x margin needs a gate of {3*worst:.4f}")
    with open(os.path.join(HERE, "gate.json"), "w") as fh:
        json.dump(r, fh, indent=1)


if __name__ == "__main__":
    main()
