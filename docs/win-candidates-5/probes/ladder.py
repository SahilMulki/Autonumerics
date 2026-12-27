"""Which step of the estimator earns the margin?

  r0  reflex                : sample N, sample jumps, sample Z, average the payoff
  r1  + Gaussian integrated : sample N, sample jumps, hinge in closed form   (manual rule 0b)
  r2  + N enumerated        : exact Poisson weights, jumps still i.i.d.
  r3  + jumps stratified    : the full estimator
"""
import math, sys, numpy as np
sys.path.insert(0, '/Users/sahilmulki/Autonumerics/benchmark')
from scipy.stats import beta as beta_dist
import wincand as W

X0, mu, sigma, T = 1.0, 0.03, 0.20, 1.0
LO, SCALE, A_, B_ = 0.15, 0.65, 2.0, 5.0
m0, sT = (mu-0.5*sigma**2)*T, sigma*math.sqrt(T)
NP, SEEDS = 400_000, 8
hinge = lambda s, K: W._hinge_given_jumps(s, K, X0, m0, sT)

def jumpsum(rng, L, n):
    N = rng.poisson(L, n); S = np.zeros(n)
    for k in range(1, max(N.max(), 1)+1):
        i = np.where(N >= k)[0]
        S[i] += LO + SCALE*rng.beta(A_, B_, i.size)
    return S

def r0(rng, L, K):
    S = jumpsum(rng, L, NP)
    return np.maximum(X0*np.exp(m0+S+sT*rng.standard_normal(NP)) - K, 0.0).mean()

def r1(rng, L, K):
    return float(np.mean(hinge(jumpsum(rng, L, NP), K)))

def _weights(L):
    w = [math.exp(-L)*L**n/math.factorial(n) for n in range(0, 40)]
    nz = [n for n in range(1, 40) if w[n] > 1e-15]
    return w, nz

def r2(rng, L, K):
    w, nz = _weights(L); per = max(NP//len(nz), 1)
    est = w[0]*float(hinge(0.0, K))
    for n in nz:
        js = LO*n + SCALE*rng.beta(A_, B_, (per, n)).sum(axis=1)
        est += w[n]*float(np.mean(hinge(js, K)))
    return est

def r3(rng, L, K):
    w, nz = _weights(L); per = max(NP//len(nz), 1)
    est = w[0]*float(hinge(0.0, K))
    for n in nz:
        js = np.full(per, LO*n)
        for _ in range(n):
            u = (np.arange(per) + rng.random(per))/per
            js += SCALE*beta_dist.ppf(rng.permutation(u), A_, B_)
        est += w[n]*float(np.mean(hinge(js, K)))
    return est

print(f"{'L':>5}{'K':>6}  " + "".join(f"{n:>22}" for n in
      ("r0 reflex", "r1 +gauss", "r2 +enum N", "r3 +stratify")))
for L, K in ((0.30, 2.2), (0.30, 4.0), (1.50, 2.2), (1.50, 4.0)):
    Q = W.jump_beta_hinge(T, K, lam=L)
    cols = []
    for f in (r0, r1, r2, r3):
        e = np.array([abs(f(np.random.default_rng(7000+s), L, K)-Q)/Q
                      for s in range(SEEDS)])
        cols.append((np.median(e), np.quantile(e, 0.9)))
    base = cols[0][0]
    print(f"{L:5.2f}{K:6.1f}  " + "".join(
        f"{m:9.3%}/{p:7.3%}{base/m:5.1f}x" for m, p in cols))
