"""Does a *well allocated* enumerating estimator reach a deep-strike gate that
brute force cannot?  Equal paths per jump count is the naive allocation; the
quantity is carried by a handful of counts."""
import math, sys, numpy as np
sys.path.insert(0, '/Users/sahilmulki/Autonumerics/benchmark')
from scipy.stats import beta as beta_dist
import wincand as W
X0, mu, sigma, T = 1.0, 0.03, 0.20, 1.0
LO, SCALE, A_, B_ = 0.15, 0.65, 2.0, 5.0
m0, sT = (mu-0.5*sigma**2)*T, sigma*math.sqrt(T)
hinge = lambda s, K: W._hinge_given_jumps(s, K, X0, m0, sT)
L, NP, SEEDS = 0.30, 400_000, 12
NM, H = 24, 2e-4
dens, grids = W._jump_sum_densities(H, NM, LO, SCALE, A_, B_)
w = [math.exp(-L)*L**n/math.factorial(n) for n in range(NM+1)]

def terms(K):
    """exact per-n contributions and per-n sd, from the truth engine."""
    c, s = {}, {}
    for n in range(1, NM+1):
        f = hinge(grids[n], K)
        m1 = float(np.sum(dens[n]*f)*H); m2 = float(np.sum(dens[n]*f*f)*H)
        c[n] = w[n]*m1; s[n] = w[n]*math.sqrt(max(m2-m1*m1, 0.0))
    return c, s

def est(rng, K, alloc):
    out = w[0]*float(hinge(0.0, K))
    for n, per in alloc.items():
        js = np.full(per, LO*n)
        for _ in range(n):
            u = (np.arange(per)+rng.random(per))/per
            js += SCALE*beta_dist.ppf(rng.permutation(u), A_, B_)
        out += w[n]*float(np.mean(hinge(js, K)))
    return out

print(f"{'K':>6} {'truth':>12} {'dominant n (share)':>34} "
      f"{'equal p90':>10} {'opt p90':>10} {'paths@gate':>12}")
for K in (7.0, 9.0, 12.0):
    Q = W.jump_beta_hinge(T, K, lam=L)
    c, sd = terms(K)
    tot = sum(c.values())
    top = sorted(c, key=lambda n: -c[n])[:4]
    share = " ".join(f"n={n}:{c[n]/tot:.0%}" for n in top)
    nz = [n for n in range(1, NM+1) if sd[n] > 1e-14*tot]
    eq = {n: max(NP//len(nz), 1) for n in nz}
    tsd = sum(sd[n] for n in nz)
    op = {n: max(int(NP*sd[n]/tsd), 200) for n in nz}
    res = []
    for alloc in (eq, op):
        e = np.array([abs(est(np.random.default_rng(9100+s), K, alloc)-Q)/Q
                      for s in range(SEEDS)])
        res.append(np.quantile(e, 0.9))
    print(f"{K:6.1f} {Q:12.4e} {share:>34} "
          f"{res[0]:10.3%}{res[1]:10.3%} {sum(op.values()):12,d}")
