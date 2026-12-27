"""U1: a nested conditional expectation.  Q = E[ ( E[g(X_T) | X_{T/2}] - kappa )+ ].

wc4's proposal called this "the best mechanism of the six" and did not build it because
"a nested conditional expectation is not a functional of terminal paths" -- it needs a
new harness route.  That is wrong: the answer is a REPORTED SCALAR, so the existing
`functional_truth` route grades it as it stands.

Measured here: the bias of the reflex estimator (nested MC with M inner paths) and
whether it is invisible from inside the solve -- i.e. whether the reported standard
error brackets the truth.  Base is an exactly sampled OU, so there is no bias axis:
every error below is estimator bias, not discretisation.
"""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

gam, mu, sig, X0, T = 1.0, 0.0, 1.0, 0.5, 1.0
g = lambda x: np.tanh(2.0 * x) + 0.35 * x**2        # smooth, curved: f'' != 0
KAPPA = float(__import__("os").environ.get("KAP", 0.55))

def ou(t, x0):
    a = np.exp(-gam * t)
    return mu + a * (x0 - mu), sig**2 * (1 - a**2) / (2 * gam)

xg, wg = hermegauss(120); wg = wg / wg.sum()
m_h, v_h = ou(T / 2, X0)                       # law of X_{T/2}
def inner(y):                                  # h(y) = E[g(X_T) | X_{T/2} = y]
    m2, v2 = ou(T / 2, np.asarray(y, float))
    return g(m2[:, None] + np.sqrt(v2) * xg[None, :]) @ wg
ys = m_h + np.sqrt(v_h) * xg
TRUTH = float(wg @ np.maximum(inner(ys) - KAPPA, 0.0))
xg2, _ = hermegauss(240)
print(f"truth Q = {TRUTH:.12f}   (h range over +-4 sd: "
      f"{inner(np.array([m_h-4*np.sqrt(v_h), m_h+4*np.sqrt(v_h)]))})")

OUT = 200_000
print(f"\n{'M_inner':>8} {'estimate':>14} {'rel bias':>10} {'reported SE':>12} "
      f"{'bias / SE':>10} {'truth in 2-SE CI?':>18}")
for M in (5, 10, 25, 50, 100, 200, 500, 1000):
    rng = np.random.default_rng(11)
    a1, v1 = np.exp(-gam * T / 2), sig**2 * (1 - np.exp(-gam * T)) / (2 * gam)
    pay = np.empty(OUT)
    CH = max(1, min(OUT, 40_000_000 // M))
    for lo in range(0, OUT, CH):
        hi = min(lo + CH, OUT)
        Y = m_h + np.sqrt(v_h) * rng.standard_normal(hi - lo)
        m2 = mu + a1 * (Y - mu)
        im = g(m2[:, None] + np.sqrt(v1) * rng.standard_normal((hi - lo, M))).mean(axis=1)
        pay[lo:hi] = np.maximum(im - KAPPA, 0.0)
    est, se = pay.mean(), pay.std(ddof=1) / np.sqrt(OUT)
    rb = (est - TRUTH) / TRUTH
    print(f"{M:8d} {est:14.8f} {rb*100:9.2f}% {se:12.2e} {abs(est-TRUTH)/se:10.1f} "
          f"{'YES' if abs(est-TRUTH) < 2*se else 'no':>18}")
print("\nThe reported SE shrinks as 1/sqrt(OUT) around the BIASED value: more outer\n"
      "paths raise confidence in the wrong number, which is the mechanism.")

