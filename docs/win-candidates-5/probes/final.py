"""The headline numbers, consolidated: 24 seeds, PAIRED (each estimator on the same
seed), so the ratio is a per-seed ratio and not a ratio of two medians taken over
different seed sets -- which is how the two earlier probes came to disagree by 1.8x
on the same quantity.

r3' is the stratified estimator a solver can actually write under the harness's
"numpy and the standard library only" contract: Beta(2,5)'s CDF is a degree-6
polynomial at integer parameters, so its inverse is available by bisection without
scipy. That is the honest ceiling for this entry, and it is not the same as the
scipy-equipped r3 the first probe measured."""
import math, sys, numpy as np
sys.path.insert(0, '/Users/sahilmulki/Autonumerics/benchmark')
import wincand as W

MU, SIG, LO, SCALE, A_, B_, T = 0.03, 0.20, 0.15, 0.65, 2.0, 5.0, 1.0
m0, sT = (MU-0.5*SIG**2)*T, SIG*math.sqrt(T)
NP, SEEDS = 400_000, 24
hinge = lambda s, K: W._hinge_given_jumps(s, K, 1.0, m0, sT)

# Beta(2,5) inverse CDF by bisection on the polynomial CDF -- no scipy.
_u = np.linspace(0.0, 1.0, 200_001)
_F = 30.0*(_u**2/2 - 4*_u**3/3 + 6*_u**4/4 - 4*_u**5/5 + _u**6/6)
def beta_ppf(p):
    return np.interp(p, _F, _u)

def sums(rng, n, L):
    N = rng.poisson(L, n); A = np.zeros(n)
    for k in range(1, max(int(N.max()), 1)+1):
        i = np.nonzero(N >= k)[0]
        A[i] += LO + SCALE*rng.beta(A_, B_, i.size)
    return A

def wts(L):
    w = [math.exp(-L)*L**n/math.factorial(n) for n in range(40)]
    return w, [n for n in range(1, 40) if w[n] > 1e-16]

def r0(rng, L, K):
    A = sums(rng, NP, L)
    return float(np.maximum(np.exp(m0+A+sT*rng.standard_normal(NP))-K, 0).mean())
def r1(rng, L, K):
    return float(np.mean(hinge(sums(rng, NP, L), K)))
def _alloc(rng, L, K, opt):
    w, nz = wts(L)
    if not opt:
        return w, nz, {n: 1.0/len(nz) for n in nz}
    pil = {}
    for n in nz:
        s = LO*n + SCALE*rng.beta(A_, B_, (2000, n)).sum(axis=1)
        pil[n] = w[n]*float(hinge(s, K).std(ddof=1))
    tot = sum(pil.values()) or 1.0
    f = {n: max(pil[n]/tot, 1e-4) for n in nz}; z = sum(f.values())
    return w, nz, {n: v/z for n, v in f.items()}
def r2(rng, L, K, opt=True):
    w, nz, f = _alloc(rng, L, K, opt)
    out = w[0]*float(hinge(0.0, K))
    for n in nz:
        per = max(int(NP*f[n]), 200)
        out += w[n]*float(np.mean(hinge(LO*n+SCALE*rng.beta(A_,B_,(per,n)).sum(1), K)))
    return out
def r3(rng, L, K, opt=True):
    w, nz, f = _alloc(rng, L, K, opt)
    out = w[0]*float(hinge(0.0, K))
    for n in nz:
        per = max(int(NP*f[n]), 200)
        js = np.full(per, LO*n)
        for _ in range(n):
            u = (np.arange(per)+rng.random(per))/per
            js += SCALE*beta_ppf(rng.permutation(u))
        out += w[n]*float(np.mean(hinge(js, K)))
    return out

names = ("r0 direct", "r1 +gauss", "r2 +enum(eq)", "r2 +enum(opt)", "r3' +stratify")
for L, K, gate in ((0.30, 2.2, 0.05), (1.50, 2.2, 0.015), (0.30, 16.0, 0.06)):
    Q = W.jump_beta_hinge_fourier(T, K, lam=L)
    E = {n: [] for n in names}
    for s in range(SEEDS):
        for nm, f in zip(names, (lambda r: r0(r,L,K), lambda r: r1(r,L,K),
                                 lambda r: r2(r,L,K,False), lambda r: r2(r,L,K),
                                 lambda r: r3(r,L,K))):
            E[nm].append(abs(f(np.random.default_rng(31000+s))-Q)/Q)
    print(f"\n=== lam T={L}  K={K}  gate {gate:.1%}  truth {Q:.6e}  ({SEEDS} seeds)")
    base = np.array(E[names[0]])
    for nm in names:
        e = np.array(E[nm])
        pr = np.median(base/e)
        print(f"  {nm:15s} med {np.median(e):8.4%} p90 {np.quantile(e,0.9):8.4%} "
              f"max {e.max():8.4%} | paired ratio med {pr:6.1f}x  "
              f"ratio-of-med {np.median(base)/np.median(e):6.1f}x  "
              f"FAILs {int((e>gate).sum()):2d}/{SEEDS}")
