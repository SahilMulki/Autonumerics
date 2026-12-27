import math, numpy as np
from scipy.stats import norm, beta as beta_dist
from scipy.special import hyp1f1

X0, mu, sigma, T = 1.0, 0.03, 0.20, 1.0
A_, B_, LO, SCALE = 2.0, 5.0, 0.15, 0.65
m0, sT = (mu - 0.5*sigma**2)*T, sigma*math.sqrt(T)
NMAX = 28

def bs(shift, K):
    F = X0*np.exp(m0 + np.asarray(shift, float) + 0.5*sT**2)
    d1 = (np.log(F/K) + 0.5*sT**2)/sT
    return F*norm.cdf(d1) - K*norm.cdf(d1-sT)

def build(H):
    g1 = np.arange(LO, LO+SCALE+H/2, H)
    d1 = beta_dist.pdf((g1-LO)/SCALE, A_, B_)/SCALE; d1 /= d1.sum()*H
    dens, grids = {1: d1}, {1: g1}
    for n in range(2, NMAX+1):
        dens[n] = np.convolve(dens[n-1], d1)*H
        grids[n] = np.arange(dens[n].size)*H + n*LO
    return dens, grids

_C = {}
def truth(K, L, H):
    if H not in _C: _C[H] = build(H)
    dens, grids = _C[H]
    pois = [math.exp(-L)*L**k/math.factorial(k) for k in range(NMAX+1)]
    return pois[0]*float(bs(0.0, K)) + sum(
        pois[n]*float(np.sum(dens[n]*bs(grids[n], K))*H) for n in range(1, NMAX+1))

def truth_rich(K, L):
    a, b = truth(K, L, 1e-4), truth(K, L, 5e-5)
    return b + (b-a)/3.0

NP, SEEDS = 400_000, 16

def reflex(rng, L, K):
    N = rng.poisson(L, NP); S = np.zeros(NP)
    for n in range(1, max(N.max(), 1)+1):
        i = np.where(N >= n)[0]
        S[i] += LO + SCALE*rng.beta(A_, B_, i.size)
    pay = np.maximum(X0*np.exp(m0 + S + sT*rng.standard_normal(NP)) - K, 0.0)
    return pay.mean(), (pay > 0).mean()

def smart(rng, L, K):
    """Enumerate N, integrate the Gaussian in closed form, stratify each jump."""
    pois = [math.exp(-L)*L**k/math.factorial(k) for k in range(NMAX+1)]
    nz = [n for n in range(1, NMAX+1) if pois[n] > 1e-15]
    per = max(NP // max(len(nz), 1), 1)
    est = pois[0]*float(bs(0.0, K))
    for n in nz:
        js = np.zeros(per)
        for _ in range(n):
            u = (np.arange(per) + rng.random(per))/per
            js += LO + SCALE*beta_dist.ppf(rng.permutation(u), A_, B_)
        est += pois[n]*float(np.mean(bs(js, K)))
    return est

def euler_bias(L, K, steps, seed=7, npath=2_000_000):
    """Euler-Maruyama with jumps assigned to steps, vs the exact law."""
    rng = np.random.default_rng(seed)
    h = T/steps; X = np.full(npath, X0)
    for _ in range(steps):
        dW = rng.standard_normal(npath)*math.sqrt(h)
        nj = rng.poisson(L*h, npath)
        S = np.zeros(npath)
        for n in range(1, max(nj.max(), 1)+1):
            i = np.where(nj >= n)[0]
            S[i] += LO + SCALE*rng.beta(A_, B_, i.size)
        X = X*(1.0 + mu*h + sigma*dW) * np.exp(S)
    return np.maximum(X - K, 0.0).mean()

print(f"{'L':>5}{'K':>6} {'truth':>14} {'P>0':>8} "
      f"{'refl med':>10}{'refl p90':>10}{'refl p10':>10} "
      f"{'smart med':>10}{'smart p90':>10} {'headroom':>9}")
rows = []
for L, K in ((0.30, 2.2), (0.30, 4.0), (0.30, 1.6), (0.30, 2.8),
             (1.5, 2.2), (1.5, 2.8), (1.5, 3.4), (1.5, 4.0)):
    Q = truth_rich(K, L)
    er, es, pp = [], [], []
    for sd in range(SEEDS):
        rng = np.random.default_rng(900+sd)
        v, p = reflex(rng, L, K); er.append(abs(v-Q)/Q); pp.append(p)
        es.append(abs(smart(np.random.default_rng(5000+sd), L, K)-Q)/Q)
    er, es = np.array(er), np.array(es)
    rows.append((L, K, Q, er, es))
    print(f"{L:5.2f}{K:6.1f} {Q:14.8e} {np.mean(pp):8.1e} "
          f"{np.median(er):10.2%}{np.quantile(er,0.9):10.2%}{np.quantile(er,0.1):10.2%} "
          f"{np.median(es):10.3%}{np.quantile(es,0.9):10.3%} "
          f"{np.median(er)/np.median(es):8.1f}x")
import os
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rows.npy'),
        np.array([(L,K,Q)+tuple(er)+tuple(es) for L,K,Q,er,es in rows]))
print("\n=== Euler bias on the hinge (vs exact law), 2e6 paths ===")
for L, K in ((0.30, 2.2), (0.30, 4.0), (1.5, 2.2)):
    Q = truth_rich(K, L)
    for steps in (25, 100):
        v = euler_bias(L, K, steps)
        print(f" L={L} K={K} steps={steps}: {v:.6e} vs {Q:.6e}  rel {abs(v-Q)/Q:.3%}")
