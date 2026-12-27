import math, sys, time, numpy as np
sys.path.insert(0, '/Users/sahilmulki/Autonumerics/benchmark')
from scipy.stats import beta as beta_dist
import wincand as W
X0, mu, sigma, T = 1.0, 0.03, 0.20, 1.0
LO, SCALE, A_, B_ = 0.15, 0.65, 2.0, 5.0
m0, sT = (mu-0.5*sigma**2)*T, sigma*math.sqrt(T)
hinge = lambda s, K: W._hinge_given_jumps(s, K, X0, m0, sT)
L = 0.30

# --- how many reflex paths does a solver actually get? ---
def reflex_block(rng, n, K):
    N = rng.poisson(L, n); S = np.zeros(n)
    for k in range(1, max(N.max(), 1)+1):
        i = np.where(N >= k)[0]
        S[i] += LO + SCALE*rng.beta(A_, B_, i.size)
    return np.maximum(X0*np.exp(m0+S+sT*rng.standard_normal(n)) - K, 0.0).sum()
rng = np.random.default_rng(1); t = time.time(); reflex_block(rng, 5_000_000, 2.2)
rate = 5e6/(time.time()-t)
print(f"reflex throughput {rate:,.0f} exactly-sampled paths/s  ->  "
      f"60 s = {60*rate:.2e}, 300 s = {300*rate:.2e}, 1800 s = {1800*rate:.2e}")

# --- the good estimator at deep strikes ---
NP, SEEDS = 400_000, 8
def _w(L):
    w = [math.exp(-L)*L**n/math.factorial(n) for n in range(60)]
    return w, [n for n in range(1, 60) if w[n] > 1e-18]
def r3(rng, K):
    w, nz = _w(L); per = max(NP//len(nz), 1)
    est = w[0]*float(hinge(0.0, K))
    for n in nz:
        js = np.full(per, LO*n)
        for _ in range(n):
            u = (np.arange(per)+rng.random(per))/per
            js += SCALE*beta_dist.ppf(rng.permutation(u), A_, B_)
        est += w[n]*float(np.mean(hinge(js, K)))
    return est
def r2(rng, K):
    w, nz = _w(L); per = max(NP//len(nz), 1)
    est = w[0]*float(hinge(0.0, K))
    for n in nz:
        js = LO*n + SCALE*rng.beta(A_, B_, (per, n)).sum(axis=1)
        est += w[n]*float(np.mean(hinge(js, K)))
    return est
print(f"\n{'K':>6} {'truth':>13} {'h-converged':>12} {'r2 med':>9}{'r2 p90':>9} "
      f"{'r3 med':>9}{'r3 p90':>9}")
for K in (7.0, 9.0, 12.0, 16.0):
    Q  = W.jump_beta_hinge(T, K, lam=L)
    Qc = W.jump_beta_hinge(T, K, lam=L, h=1e-4, nmax=28)
    out = []
    for f in (r2, r3):
        e = np.array([abs(f(np.random.default_rng(8000+s), K)-Q)/Q for s in range(SEEDS)])
        out.append((np.median(e), np.quantile(e, 0.9)))
    print(f"{K:6.1f} {Q:13.5e} {abs(Qc-Q)/Q:12.1e} "
          + "".join(f"{m:9.3%}{p:9.3%}" for m, p in out))
