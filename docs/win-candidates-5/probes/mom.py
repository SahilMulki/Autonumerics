import math, sys, numpy as np
sys.path.insert(0, '/Users/sahilmulki/Autonumerics/benchmark')
import wincand as W
X0, mu, sigma, T = 1.0, 0.03, 0.20, 1.0
LO, SCALE, A_, B_ = 0.15, 0.65, 2.0, 5.0
m0, sT = (mu-0.5*sigma**2)*T, sigma*math.sqrt(T)
NP, SEEDS = 400_000, 16

def exact_paths(rng, L):
    N = rng.poisson(L, NP); S = np.zeros(NP)
    for k in range(1, max(N.max(),1)+1):
        i = np.where(N >= k)[0]; S[i] += LO + SCALE*rng.beta(A_, B_, i.size)
    return X0*np.exp(m0+S+sT*rng.standard_normal(NP)), S

def euler_paths(rng, L, steps):
    h = T/steps; X = np.full(NP, X0); A = np.zeros(NP)
    for _ in range(steps):
        dW = rng.standard_normal(NP)*math.sqrt(h)
        nj = rng.poisson(L*h, NP); S = np.zeros(NP)
        for k in range(1, max(nj.max(),1)+1):
            i = np.where(nj >= k)[0]; S[i] += LO + SCALE*rng.beta(A_, B_, i.size)
        X = X*(1.0 + mu*h + sigma*dW)*np.exp(S); A = A + S
    return X, A

for L in (0.30, 1.50):
    tr = W.jump_beta_moments(T, lam=L)
    print(f"\n--- lam T = {L}   truth {', '.join(f'{k}={v:.6f}' for k,v in tr.items())}")
    for name, fn in (("exact law", lambda r: exact_paths(r, L)),
                     ("EM 25 steps", lambda r: euler_paths(r, L, 25)),
                     ("EM 100 steps", lambda r: euler_paths(r, L, 100))):
        errs = {k: [] for k in tr}
        for s in range(SEEDS if name == "exact law" else 4):
            X, A = fn(np.random.default_rng(1100+s))
            got = {"mean_X": X.mean(), "variance_X": X.var(ddof=1),
                   "mean_Y": A.mean(), "variance_Y": A.var(ddof=1)}
            for k in tr: errs[k].append(abs(got[k]-tr[k])/abs(tr[k]))
        print(f"  {name:13s} " + "  ".join(
            f"{k}: med {np.median(errs[k]):.3%} max {np.max(errs[k]):.3%}" for k in tr))
