"""Calibrate `sde_shock_cascade_call`'s functional gate against the WORST legal naive
solver, the way wc7 established, and record what the threshold level costs.

Two naive solvers are run at 24 seeds each: the direct average with the exactly-samplable
law, and Euler-Maruyama on the graded 100-step grid with the shocks applied at their
dates.  The gate is then set well above the worst of the 48, because the quantity this
entry measures is an error RATIO -- a looser gate costs nothing and a tighter one starts
failing correct solutions.

Also scans the threshold: a LOWER cstar fires the trigger more often and tames the naive
spread, but shrinks the step that is the entry's only defence against a polynomial
control variate.
"""
import sys

import numpy as np

sys.path.insert(0, "benchmark")
import wincand as W  # noqa: E402

T, K, N, NSEED = 1.0, 1.15, 1_000_000, 24
P = W.CASCADE_PARAMS


def draw(rng, n):
    m = W.cascade_lognorms()
    w = W.cascade_weights(P["n_at"], P["w_off"], P["w_mod"]).astype(float)
    return (P["a_lat"] * rng.choice(np.arange(P["n_at"]), size=n, p=w / w.sum())
            - m["lat"]
            + P["a_poi"] * rng.poisson(P["lam"], size=n) - m["poi"]
            + P["a_ih"] * rng.random((n, P["n_ih"])).sum(1) - m["ih"]
            + P["tau"] * rng.standard_normal(n) - m["nrm"]
            + P["a_res"] * rng.random(n) - m["res"])


def naive(seed, cstar, scheme, nstep=100):
    rng = np.random.default_rng(seed)
    C = draw(rng, N)
    sv, F = P["sigma"] * np.sqrt(T), P["X0"] * np.exp(P["mu"] * T)
    if scheme == "exact":
        X = F * np.exp(C + sv * rng.standard_normal(N) - 0.5 * sv * sv)
    else:                                  # Euler-Maruyama on the graded grid
        h = T / nstep
        X = np.full(N, float(P["X0"]))
        for _ in range(nstep):
            X *= 1.0 + P["mu"] * h + P["sigma"] * np.sqrt(h) * rng.standard_normal(N)
        X = np.maximum(X, 0.0) * np.exp(C)
    return float(np.where(cstar <= C, np.maximum(X - K, 0.0), 0.0).mean())


def main():
    print("threshold scan: step = BS(F e^cstar) is the jump a polynomial CV cannot fit")
    sv, F = P["sigma"] * np.sqrt(T), P["X0"] * np.exp(P["mu"] * T)
    rng = np.random.default_rng(7)
    Cs = draw(rng, 2_000_000)
    for cs in (0.0, 0.60, 0.90, 1.20, 1.50):
        h = W.cascade_hinge(T, K, cs, nq=28, nq_in=28)
        step = float(W._volmix_bs_call(np.array([F * np.exp(cs)]), K, sv)[0])
        e = np.array([abs(naive(1000 + s, cs, "exact") / h - 1) for s in range(8)])
        print(f"  cstar={cs:5.2f}  P(trig)={np.mean(Cs >= cs):7.4f}  hinge={h:.6e}  "
              f"step/hinge={step / h:6.3f}  naive med={np.median(e):.3e} "
              f"p90={np.percentile(e, 90):.3e}")

    cstar = 1.20
    truth = W.cascade_hinge(T, K, cstar, nq=36, nq_in=36)
    print(f"\n{NSEED} seeds at the entry's cstar={cstar}, N={N:,}, truth={truth:.9e}")
    rows = {}
    for scheme in ("exact", "euler"):
        e = np.array([abs(naive(1000 + s, cstar, scheme) / truth - 1)
                      for s in range(NSEED)])
        rows[scheme] = e
        print(f"  {scheme:6s} median {np.median(e):.4e}  p90 {np.percentile(e, 90):.4e}"
              f"  WORST {e.max():.4e}  spread {np.percentile(e, 90) / np.percentile(e, 10):.1f}")
    worst = max(r.max() for r in rows.values())
    print(f"\n  worst of {2 * NSEED} correct naive runs: {worst:.4e}")
    for g in (0.08, 0.12, 0.15, 0.20):
        print(f"    gate {g:.2f} -> margin {g / worst:5.2f}x on the worst, "
              f"{g / max(np.median(r) for r in rows.values()):6.2f}x on the median")


if __name__ == "__main__":
    main()
