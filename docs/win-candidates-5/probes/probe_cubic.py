"""Base candidate: dX = (a - gamma X^3) dt + sigma dW.

Light (quartic-exponential) tail, additive noise, nonlinear drift.
 - additive noise  -> Milstein == Euler (manual rule 1), substepping is free and
   convergent, so the SCHEME axis closes itself and only the estimator is left;
 - nonlinear drift -> no closed-form transition law, no exact-law escape;
 - quartic tail    -> a 4-5 sd strike is genuinely rare, unlike a CEV tail, and the
   Kolmogorov truth should be clean because the density dies like exp(-x^4).
Checks: (1) truth precision by domain/resolution spread, (2) the i.i.d. vs Girsanov-IS
headroom at the pinned path count, (3) whether the gate is answerable by the stationary
law (vacuity rule 6), (4) the discretisation bias at the graded step.
"""
import sys
sys.path.insert(0, "/Users/sahilmulki/Autonumerics")
sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
import numpy as np
from benchmark.problems import _kolmogorov_general

a, gam, sigma, X0, T = 0.6, 1.0, 1.1, -0.8, 1.0
b = lambda x: a - gam * x**3
s = lambda x: np.full_like(np.asarray(x, dtype=float), sigma)

mom = _kolmogorov_general(b, s, X0, T, -6.0, 6.0, N=320)
mean, var = mom[0], mom[1] - mom[0]**2
sdv = np.sqrt(var)
print(f"terminal law: mean {mean:.10f}  var {var:.10f}  sd {sdv:.8f}")

# stationary law, for the vacuity check: p ~ exp(2/sigma^2 (a x - gam x^4/4))
xx = np.linspace(-6, 6, 400001)
lw = (2.0 / sigma**2) * (a * xx - gam * xx**4 / 4.0)
w = np.exp(lw - lw.max()); w /= w.sum()
st_mean = float(w @ xx); st_var = float(w @ (xx - st_mean)**2)
print(f"stationary:   mean {st_mean:.8f}  var {st_var:.8f}   "
      f"(gate distance: mean {abs(st_mean-mean)/abs(mean)*100:.1f}%, "
      f"var {abs(st_var-var)/var*100:.1f}%)")

for n_sd in (3.5, 4.5, 5.5):
    L = mean + n_sd * sdv
    hinge = lambda z, L=L: np.maximum(z - L, 0.0)
    vals = []
    for lo, hi, N in ((-6.0, 6.0, 288), (-7.0, 7.0, 320), (-8.0, 8.0, 384),
                      (-7.0, 7.0, 448), (-9.0, 9.0, 512)):
        vals.append(_kolmogorov_general(b, s, X0, T, lo, hi, N=N, funcs=[hinge])[0])
    v = np.array(vals); med = float(np.median(v))
    print(f"\nstrike {n_sd} sd (L = {L:.5f}): truth {med:.9e}, "
          f"domain/resolution spread {(v.max()-v.min())/abs(med):.2e}")

    # i.i.d. vs Girsanov importance sampling at the pinned count and graded step
    N_PATHS, n_steps, SEEDS = 200_000, 25, 12
    h = T / n_steps
    def run(rng, theta):
        X = np.full(N_PATHS, float(X0)); ll = np.zeros(N_PATHS)
        for _ in range(n_steps):
            dW = np.sqrt(h) * rng.standard_normal(N_PATHS)
            if theta:
                X = X + (b(X) + sigma * theta) * h + sigma * dW
                ll += -theta * dW - 0.5 * theta**2 * h      # exact log RN derivative
            else:
                X = X + b(X) * h + sigma * dW
        return X, np.exp(ll)
    theta_opt = (L - mean) / (sigma * T) * 0.85
    ei, ev, ew = [], [], []
    for sd_ in range(SEEDS):
        X, _ = run(np.random.default_rng(90 + sd_), 0.0)
        ei.append(abs(np.maximum(X - L, 0).mean() - med) / med)
        X, lr = run(np.random.default_rng(90 + sd_), theta_opt)
        ev.append(abs((np.maximum(X - L, 0) * lr).mean() - med) / med)
        X2, _ = run(np.random.default_rng(90 + sd_), theta_opt)   # trap: no RN at all
        ew.append(abs(np.maximum(X2 - L, 0).mean() - med) / med)
    print(f"  i.i.d.      median rel err {np.median(ei):.3e}  (zero-payoff seeds: "
          f"{sum(1 for e in ei if abs(e-1.0)<1e-9)}/{SEEDS})")
    print(f"  Girsanov IS median rel err {np.median(ev):.3e}  -> headroom "
          f"{np.median(ei)/np.median(ev):.1f}x   (theta = {theta_opt:.3f})")
    print(f"  tilted, likelihood ratio dropped: {np.median(ew):.3e}  (the trap)")
