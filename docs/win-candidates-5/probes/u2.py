"""U2, rebuilt: the gate must be out of reach of 300 s of brute force (6.6e9 paths
at the measured 22.1e6 paths/s) and comfortably inside the reach of the enumerating
estimator at the supplied count -- including the two-count CONSISTENCY band, which
is what the proposal's design never checked."""
import math, sys, warnings, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, '/Users/sahilmulki/Autonumerics/benchmark')
from scipy.stats import norm, beta as beta_dist
import wincand as W
X0, mu, sigma, T, L = 1.0, 0.03, 0.20, 1.0, 0.30
LO, SCALE, A_, B_ = 0.15, 0.65, 2.0, 5.0
m0, sT = (mu-0.5*sigma**2)*T, sigma*math.sqrt(T)
NM, H = 24, 2e-4
hinge = lambda s, K: W._hinge_given_jumps(s, K, X0, m0, sT)
dens, grids = W._jump_sum_densities(H, NM, LO, SCALE, A_, B_)
wgt = [math.exp(-L)*L**n/math.factorial(n) for n in range(NM+1)]
BUDGET = 300*22.1e6

def hinge2(shift, K):
    F = X0*np.exp(m0+np.asarray(shift,float)+0.5*sT**2)
    d1 = (np.log(F/K)+0.5*sT**2)/sT
    return (F**2*np.exp(sT**2)*norm.cdf(d1+sT)-2*K*F*norm.cdf(d1)+K**2*norm.cdf(d1-sT))

def series(fn, K):
    return math.exp(-L)*float(fn(0.0,K)) + sum(
        wgt[n]*float(np.sum(dens[n]*fn(grids[n],K))*H) for n in range(1,NM+1))

def sd_per_n(K):
    s = {}
    for n in range(1, NM+1):
        f = hinge(grids[n], K)
        m1 = float(np.sum(dens[n]*f)*H); m2 = float(np.sum(dens[n]*f*f)*H)
        s[n] = wgt[n]*math.sqrt(max(m2-m1*m1, 0.0))
    return s

def enum_est(rng, K, npaths, alloc):
    out = wgt[0]*float(hinge(0.0, K))
    for n, frac in alloc.items():
        per = max(int(npaths*frac), 200)
        js = np.full(per, LO*n)
        for _ in range(n):
            u = (np.arange(per)+rng.random(per))/per
            js += SCALE*beta_dist.ppf(rng.permutation(u), A_, B_)
        out += wgt[n]*float(np.mean(hinge(js, K)))
    return out

print(f"{'K':>5} {'truth':>12} {'2 engines':>10} {'gate':>6} "
      f"{'brute-force s':>13} {'400k p90':>9}{'100k p90':>9} "
      f"{'delta p90':>10}{'band':>7} {'verdict':>22}")
for K, gate in ((12.0, 0.03), (14.0, 0.04), (16.0, 0.06), (16.0, 0.05), (20.0, 0.08)):
    Q  = W.jump_beta_hinge(T, K, lam=L)
    QF = W.jump_beta_hinge_fourier(T, K, lam=L)
    C  = (series(hinge2, K) - Q*Q)/(Q*Q)           # var/Q^2 -> paths = C/eps^2
    bf_paths = C/gate**2
    sd = sd_per_n(K); tot = sum(sd.values())
    alloc = {n: sd[n]/tot for n in sd if sd[n] > 1e-9*tot}
    e_hi, e_lo, dl = [], [], []
    for s in range(14):
        a = enum_est(np.random.default_rng(9900+s), K, 400_000, alloc)
        b = enum_est(np.random.default_rng(9900+s), K, 100_000, alloc)
        e_hi.append(abs(a-Q)/Q); e_lo.append(abs(b-Q)/Q); dl.append(abs(a-b)/Q)
    band = gate*3.0
    bf_err = gate*math.sqrt(bf_paths/BUDGET)
    ok = (np.quantile(e_hi,0.9) < gate/2 and np.quantile(dl,0.9) < band/1.8
          and bf_paths > 5*BUDGET)
    print(f"{K:5.1f} {Q:12.4e} {abs(QF-Q)/Q:10.1e} {gate:6.1%} "
          f"{bf_paths/22.1e6:13,.0f} {np.quantile(e_hi,0.9):9.2%}"
          f"{np.quantile(e_lo,0.9):9.2%} {np.quantile(dl,0.9):10.2%}{band:7.1%} "
          f"{('OK  bf->%.1f%%'%(100*bf_err)) if ok else 'no':>22}")
