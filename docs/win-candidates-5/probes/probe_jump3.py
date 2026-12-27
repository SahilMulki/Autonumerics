import math
import numpy as np
from scipy.stats import norm, beta as beta_dist

X0, mu, sigma, T, lam = 1.0, 0.03, 0.20, 1.0, 0.30
A, B, LO, SCALE, NMAX = 2.0, 5.0, 0.15, 0.65, 16
m0, sT = (mu - 0.5*sigma**2)*T, sigma*np.sqrt(T)
def bs(shift, K):
    F = X0*np.exp(m0 + np.asarray(shift, float) + 0.5*sT**2)
    d1 = (np.log(F/K) + 0.5*sT**2)/sT
    return F*norm.cdf(d1) - K*norm.cdf(d1-sT)
pois = np.array([math.exp(-lam*T)*(lam*T)**k/math.factorial(k) for k in range(NMAX+1)])
H = 2e-4
g1 = np.arange(LO, LO+SCALE+H/2, H)
d1 = beta_dist.pdf((g1-LO)/SCALE, A, B)/SCALE; d1 /= d1.sum()*H
dens, grids = {1: d1}, {1: g1}
for n in range(2, NMAX+1):
    dens[n] = np.convolve(dens[n-1], d1)*H
    grids[n] = np.arange(dens[n].size)*H + n*LO
def truth(K):
    return pois[0]*float(bs(0.0,K)) + sum(
        pois[n]*float(np.sum(dens[n]*bs(grids[n],K))*H) for n in range(1, NMAX+1))

N_PATHS, SEEDS = 200_000, 16
print(f"{'K':>5} {'truth':>14} {'P(pay>0)':>10} {'reflex':>11} {'cond+strat':>12} "
      f"{'headroom':>10} {'ratio-of-paths':>15}")
for K in (1.6, 2.2, 2.8, 3.4, 4.0):
    Q = truth(K); ei, ev, pp = [], [], []
    for sd in range(SEEDS):
        rng = np.random.default_rng(300+sd)
        N = rng.poisson(lam*T, N_PATHS); S = np.zeros(N_PATHS)
        for n in range(1, max(N.max(),1)+1):
            i = np.where(N >= n)[0]
            S[i] += LO + SCALE*rng.beta(A, B, i.size)
        pay = np.maximum(X0*np.exp(m0+S+sT*rng.standard_normal(N_PATHS)) - K, 0)
        ei.append(abs(pay.mean()-Q)/Q); pp.append((pay > 0).mean())
        # enumerate N exactly, integrate the Gaussian out, stratify the jump sum
        est, per = pois[0]*float(bs(0.0,K)), max(N_PATHS//NMAX, 1)
        for n in range(1, NMAX+1):
            if pois[n] < 1e-15: continue
            js = np.zeros(per)
            for _ in range(n):
                u = (np.arange(per) + rng.random(per))/per
                js += LO + SCALE*beta_dist.ppf(rng.permutation(u), A, B)
            est += pois[n]*float(np.mean(bs(js, K)))
        ev.append(abs(est-Q)/Q)
    ri, rv = np.median(ei), np.median(ev)
    print(f"{K:5.1f} {Q:14.6e} {np.mean(pp):10.2e} {ri:11.3e} {rv:12.3e} "
          f"{ri/rv:9.1f}x {N_PATHS*(ri/rv)**2:15,.0f}")
