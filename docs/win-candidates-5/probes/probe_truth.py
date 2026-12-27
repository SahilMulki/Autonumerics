"""Can a deep-tail hinge on a NON-AFFINE scalar diffusion be graded?

Truth engine: benchmark.problems._kolmogorov_general (Chebyshev collocation + dense
expm, machine precision on smooth payoffs).  The hinge is only C^0 at the strike and
the quantity is ~1e-6 of the state scale, so the domain/resolution spread is measured
the way validate_ground_truth.py measures it, rather than assumed.

Process (not in the corpus): dX = kappa (theta - X) dt + sigma X^p dW, p = 1.3, which
is super-linear in the noise -- no closed-form transition density, and the Lamperti
integral int dx / x^1.3 is elementary but the transformed drift is not integrable, so
no exact-law escape.
"""
import sys
sys.path.insert(0, "/Users/sahilmulki/Autonumerics"); sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
import numpy as np
from benchmark.problems import _kolmogorov_general

kappa, theta, sigma, p, X0, T = 1.2, 1.0, 0.55, 1.3, 1.0, 1.0
b = lambda x: kappa * (theta - x)
s = lambda x: sigma * np.maximum(x, 0.0) ** p

# a reference spread of the terminal law, to place the strike in sd units
mom = _kolmogorov_general(b, s, X0, T, 1e-6, 14.0, N=400)
mean, var = mom[0], mom[1] - mom[0] ** 2
sd = np.sqrt(var)
print(f"terminal law: mean {mean:.8f}  sd {sd:.8f}")

for n_sd in (3.0, 4.0, 5.0):
    L = mean + n_sd * sd
    hinge = lambda z, L=L: np.maximum(z - L, 0.0)
    vals = {}
    for lo, hi, N in ((1e-6, 12.0, 320), (1e-6, 14.0, 384), (1e-6, 16.0, 448),
                      (1e-7, 20.0, 512), (1e-6, 14.0, 576)):
        v = _kolmogorov_general(b, s, X0, T, lo, hi, N=N, funcs=[hinge])[0]
        vals[(lo, hi, N)] = v
    v = np.array(list(vals.values()))
    spread = (v.max() - v.min()) / abs(np.median(v))
    print(f"\nstrike {n_sd} sd (L = {L:.4f}): truth ~ {np.median(v):.9e}, "
          f"domain/resolution spread {spread:.2e}")
    for k, val in vals.items():
        print(f"    lo={k[0]:g} hi={k[1]:g} N={k[2]:4d} -> {val:.12e}")
