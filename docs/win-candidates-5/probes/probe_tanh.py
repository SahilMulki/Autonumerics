"""Base candidate 2: dX = (a - gamma X - delta tanh(k X)) dt + sigma dW.

Asymptotically linear drift -> Gaussian-like tail (the window the lognormal probe sat
in, truth ~1e-5 and headroom 127x), bounded nonlinear term -> no closed-form law,
additive noise -> Milstein == Euler, so substepping is free and the scheme axis closes
itself.  Measures: truth precision, the stationary-law vacuity distance, the
discretisation bias at the graded step, and the i.i.d.-vs-IS headroom.
"""
import sys
sys.path.insert(0, "/Users/sahilmulki/Autonumerics")
sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
import numpy as np
from benchmark.problems import _kolmogorov_general

a, gam, delta, k, sigma, X0, T = 0.4, 1.3, 1.6, 2.0, 0.9, -0.6, 1.0
b = lambda x: a - gam * x - delta * np.tanh(k * x)
s = lambda x: np.full_like(np.asarray(x, dtype=float), sigma)

mom = _kolmogorov_general(b, s, X0, T, -8.0, 8.0, N=320)
mean, var = mom[0], mom[1] - mom[0]**2
sdv = np.sqrt(var)
print(f"terminal law: mean {mean:.10f}  var {var:.10f}  sd {sdv:.8f}")
xx = np.linspace(-8, 8, 400001)
lw = (2.0/sigma**2) * (a*xx - gam*xx**2/2 - (delta/k)*np.log(np.cosh(k*xx)))
w = np.exp(lw - lw.max()); w /= w.sum()
st_mean = float(w @ xx); st_var = float(w @ (xx-st_mean)**2)
print(f"stationary:   mean {st_mean:.8f} var {st_var:.8f}  (distance: mean "
      f"{abs(st_mean-mean)/abs(mean)*100:.1f}%, var {abs(st_var-var)/var*100:.1f}%)")

N_PATHS, SEEDS = 200_000, 12
for n_sd in (3.0, 3.75, 4.5):
    L = mean + n_sd * sdv
    hinge = lambda z, L=L: np.maximum(z - L, 0.0)
    vals = [_kolmogorov_general(b, s, X0, T, lo, hi, N=N, funcs=[hinge])[0]
            for lo, hi, N in ((-8.,8.,288), (-9.,9.,320), (-10.,10.,384),
                              (-9.,9.,448), (-11.,11.,512))]
    v = np.array(vals); med = float(np.median(v))
    print(f"\nstrike {n_sd} sd (L={L:.5f}): truth {med:.10e}  spread "
          f"{(v.max()-v.min())/abs(med):.2e}")
    for n_steps in (25, 200):
        h = T/n_steps
        def run(rng, theta):
            X = np.full(N_PATHS, float(X0)); ll = np.zeros(N_PATHS)
            for _ in range(n_steps):
                dW = np.sqrt(h)*rng.standard_normal(N_PATHS)
                X = X + (b(X) + sigma*theta)*h + sigma*dW
                if theta: ll += -theta*dW - 0.5*theta**2*h
            return X, np.exp(ll)
        th = 0.9*(L-mean)/(sigma*T)
        ei, ev, ew = [], [], []
        for sd_ in range(SEEDS):
            X,_ = run(np.random.default_rng(90+sd_), 0.0)
            ei.append(abs(np.maximum(X-L,0).mean()-med)/med)
            X,lr = run(np.random.default_rng(90+sd_), th)
            ev.append(abs((np.maximum(X-L,0)*lr).mean()-med)/med)
            ew.append(abs(np.maximum(X-L,0).mean()-med)/med)   # trap: RN dropped
        print(f"  steps={n_steps:4d}  i.i.d. {np.median(ei):.3e}   IS "
              f"{np.median(ev):.3e}  -> headroom {np.median(ei)/np.median(ev):6.1f}x"
              f"   trap(no RN) {np.median(ew):.3e}")
