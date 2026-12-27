"""Independent cross-check of the Poisson-series/convolution truth engine by
Carr-Madan inversion of the closed-form characteristic function.  Two
deterministic routes sharing no code path and no quadrature."""
import math, sys, numpy as np
sys.path.insert(0, '/Users/sahilmulki/Autonumerics/benchmark')
from scipy.special import hyp1f1
from scipy.integrate import quad
import wincand as W
X0, mu, sigma, T = 1.0, 0.03, 0.20, 1.0
LO, SCALE, A_, B_ = 0.15, 0.65, 2.0, 5.0
m0 = (mu-0.5*sigma**2)*T

def phi_logS(u, L):
    """E[exp(i u log X_T)] -- u may be complex."""
    pj = np.exp(1j*u*LO)*hyp1f1(A_, A_+B_, 1j*u*SCALE)
    return np.exp(1j*u*(math.log(X0)+m0) - 0.5*sigma**2*T*u**2 + L*(pj-1.0))

def carr_madan(K, L, alpha=1.5, lim=400.0):
    k = math.log(K)
    def f(v):
        u = v - 1j*(alpha+1.0)
        den = alpha**2 + alpha - v**2 + 1j*(2.0*alpha+1.0)*v
        return float(np.real(np.exp(-1j*v*k)*phi_logS(u, L)/den))
    tot, err = 0.0, 0.0
    cuts = [0.0, 5.0, 20.0, 80.0, lim]
    for a, b in zip(cuts[:-1], cuts[1:]):
        val, e = quad(f, a, b, limit=400, epsabs=1e-16, epsrel=1e-13)
        tot += val; err += e
    return math.exp(-alpha*k)/math.pi*tot, math.exp(-alpha*k)/math.pi*err

print(f"{'L':>5}{'K':>6} {'series (Richardson)':>22} {'Carr-Madan':>22} "
      f"{'rel diff':>10} {'quad err':>10}")
for L in (0.30, 1.50):
    for K in (1.6, 2.2, 4.0, 7.0, 12.0):
        Q = W.jump_beta_hinge(T, K, lam=L)
        for al in (1.25, 1.5, 2.5):
            C, e = carr_madan(K, L, alpha=al)
            if al == 1.5:
                keep = (C, e)
        C, e = keep
        print(f"{L:5.2f}{K:6.1f} {Q:22.14e} {C:22.14e} {abs(C-Q)/Q:10.1e} {e/C:10.1e}")
# alpha-independence: the inversion is only trustworthy if the damping drops out
print("\nalpha-independence at L=0.30, K=2.2:")
for al in (0.75, 1.25, 1.5, 2.5, 4.0):
    C, e = carr_madan(2.2, 0.30, alpha=al)
    print(f"  alpha={al:4.2f}: {C:.14e}")
