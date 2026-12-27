import math
import numpy as np
from scipy.stats import norm, beta as beta_dist

X0, mu, sigma, T, lam = 1.0, 0.03, 0.20, 1.0, 0.30
A, B, LO, SCALE = 2.0, 5.0, 0.15, 0.65
NMAX = 16
m0, sT = (mu - 0.5 * sigma**2) * T, sigma * np.sqrt(T)

def bs(shift, K):
    """E[(X0 exp(m0 + shift + sT Z) - K)+],  Z ~ N(0,1)."""
    F = X0 * np.exp(m0 + np.asarray(shift, dtype=float) + 0.5 * sT**2)
    d1 = (np.log(F / K) + 0.5 * sT**2) / sT
    return F * norm.cdf(d1) - K * norm.cdf(d1 - sT)

pois = np.array([math.exp(-lam * T) * (lam * T) ** k / math.factorial(k)
                 for k in range(NMAX + 1)])

# jump-sum densities by stable direct convolution
H = 2e-4
g1 = np.arange(LO, LO + SCALE + H / 2, H)
d1 = beta_dist.pdf((g1 - LO) / SCALE, A, B) / SCALE
d1 /= d1.sum() * H
dens, grids = {1: d1}, {1: g1}
for n in range(2, NMAX + 1):
    dens[n] = np.convolve(dens[n - 1], d1) * H
    grids[n] = np.arange(dens[n].size) * H + n * LO
for n in (1, 2, 8, 16):
    print(f"  check: int dens[{n:2d}] dj = {dens[n].sum()*H:.12f}  "
          f"mean {float(grids[n] @ dens[n])*H:.8f} (exact {n*(LO+SCALE*A/(A+B)):.8f})")

def truth(K):
    tot = pois[0] * float(bs(0.0, K))
    for n in range(1, NMAX + 1):
        tot += pois[n] * float(np.sum(dens[n] * bs(grids[n], K)) * H)
    return tot

for K in (1.6, 2.2, 2.8):
    Q = truth(K)
    rng = np.random.default_rng(1)
    tot, M, CH = 0.0, 20_000_000, 2_000_000
    for _ in range(M // CH):
        N = rng.poisson(lam * T, CH); S = np.zeros(CH)
        for n in range(1, N.max() + 1):
            i = np.where(N >= n)[0]
            S[i] += LO + SCALE * rng.beta(A, B, i.size)
        tot += np.maximum(X0*np.exp(m0+S+sT*rng.standard_normal(CH)) - K, 0).sum()
    mc = tot / M
    print(f"K={K}: series truth {Q:.10e}   {M//10**6}e6-path MC {mc:.10e}   "
          f"rel diff {abs(mc-Q)/Q:.2e}")
