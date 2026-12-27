"""Exact i.i.d. path requirement for the hinge, by enumerating the first TWO
moments of the payoff in closed form.  No simulation: the only question U2 lives or
dies by is whether brute force can reach its gate."""
import math, sys, numpy as np
sys.path.insert(0, '/Users/sahilmulki/Autonumerics/benchmark')
from scipy.stats import norm
import wincand as W

X0, mu, sigma, T = 1.0, 0.03, 0.20, 1.0
LO, SCALE, A_, B_ = 0.15, 0.65, 2.0, 5.0
m0, sT = (mu-0.5*sigma**2)*T, sigma*math.sqrt(T)
NMAX, H = 24, 2e-4
dens, grids = W._jump_sum_densities(H, NMAX, LO, SCALE, A_, B_)

def hinge2(shift, K):
    """E[((X0 e^{m0+shift+sT Z} - K)+)^2]."""
    F = X0*np.exp(m0 + np.asarray(shift, float) + 0.5*sT**2)
    d1 = (np.log(F/K) + 0.5*sT**2)/sT
    return (F**2*np.exp(sT**2)*norm.cdf(d1+sT) - 2*K*F*norm.cdf(d1)
            + K**2*norm.cdf(d1-sT))

def series(fn, K, L):
    tot = math.exp(-L)*float(fn(0.0, K))
    for n in range(1, NMAX+1):
        w = math.exp(-L)*L**n/math.factorial(n)
        if w < 1e-20: break
        tot += w*float(np.sum(dens[n]*fn(grids[n], K))*H)
    return tot

print(f"{'L':>5}{'K':>7} {'truth Q':>13} {'P(pay>0)':>10} {'SE/Q at 4e5':>12} "
      f"{'paths for 2%':>14} {'paths for 3%':>14}")
for L in (0.30, 1.5):
    for K in (2.2, 2.8, 4.0, 5.5, 7.0, 9.0, 12.0, 16.0):
        Q = series(W._hinge_given_jumps.__wrapped__ if False else
                   (lambda s, k: W._hinge_given_jumps(s, k, X0, m0, sT)), K, L)
        Q2 = series(hinge2, K, L)
        P = series(lambda s, k: norm.cdf((np.log(X0*np.exp(m0+np.asarray(s,float))/k)
                                          + 0.0)/sT), K, L)
        var = Q2 - Q*Q
        se4e5 = math.sqrt(var/4e5)/Q
        print(f"{L:5.2f}{K:7.1f} {Q:13.5e} {P:10.2e} {se4e5:12.2%} "
              f"{var/(0.02*Q)**2:14.3e} {var/(0.03*Q)**2:14.3e}")
