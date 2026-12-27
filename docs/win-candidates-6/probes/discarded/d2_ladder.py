import sys, numpy as np
from math import sqrt, exp
from statistics import NormalDist
sys.path.insert(0, '/private/tmp/claude-502/s/331636899530/scratchpad/wc6')
from mix2 import Model, bs_call, hinge_truth

_nd = NormalDist()

def _abar(m, th, z):
    MU = m.mu(th); S = m.sig
    t1, t2, t3 = m.dates; d2, d3 = t2-t1, t3-t2
    X1 = m.X0*np.exp((MU-.5*S**2)*t1 + S*sqrt(t1)*z[0])
    X2 = X1*np.exp((MU-.5*S**2)*d2 + S*sqrt(d2)*z[1])
    X3 = X2*np.exp((MU-.5*S**2)*d3 + S*sqrt(d3)*z[2])
    return (X1+X2+X3)/3.0

def _inner(m, th, z1, z2):
    MU = m.mu(th); S = m.sig
    t1, t2, t3 = m.dates; d2, d3 = t2-t1, t3-t2
    X1 = m.X0*np.exp((MU-.5*S**2)*t1 + S*sqrt(t1)*z1)
    X2 = X1*np.exp((MU-.5*S**2)*d2 + S*sqrt(d2)*z2)
    return bs_call(X2*np.exp(MU*d3), 3.0*m.K - X1 - X2, np.full_like(X2, S*sqrt(d3)))/3.0

def r0(m, N, rng):
    th = m.inv_cdf(rng.random(N))
    return float(np.mean(np.maximum(_abar(m, th, rng.standard_normal((3, N))) - m.K, 0.0)))

def r1(m, N, rng):
    th = m.inv_cdf(rng.random(N)); z = rng.standard_normal((2, N))
    return float(np.mean(_inner(m, th, z[0], z[1])))

def r2(m, N, rng):
    """direct payoff, latent stratified"""
    u = (np.arange(N) + rng.random(N))/N
    th = m.inv_cdf(u)
    return float(np.mean(np.maximum(_abar(m, th, rng.standard_normal((3, N))) - m.K, 0.0)))

def r3(m, N, rng):
    """r1 + latent stratified"""
    u = (np.arange(N) + rng.random(N))/N
    th = m.inv_cdf(u); z = rng.standard_normal((2, N))
    return float(np.mean(_inner(m, th, z[0], z[1])))

def _sn(N, rng):
    u = (rng.permutation(N) + rng.random(N))/N
    return np.array([_nd.inv_cdf(v) for v in u])

def r4(m, N, rng):
    """r3 + the two residual Gaussians Latin-hypercube stratified"""
    u = (np.arange(N) + rng.random(N))/N
    th = m.inv_cdf(u)
    return float(np.mean(_inner(m, th, _sn(N, rng), _sn(N, rng))))

if __name__ == "__main__":
    K = float(sys.argv[1]); kap = float(sys.argv[2]); sig = float(sys.argv[3])
    N = 400_000; S = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    m = Model(K=K, kap=kap, sig=sig)
    truth = hinge_truth(m, 1, 80, 80)
    ests = [('r0 direct', r0), ('r1 cond-MC', r1), ('r2 strat latent only', r2),
            ('r3 cond+strat latent', r3), ('r4 +LHS residual', r4)]
    errs = {n: [] for n, _ in ests}
    for s in range(S):
        for n, f in ests:
            errs[n].append(abs(f(m, N, np.random.default_rng(1000+s))/truth - 1.0))
    print(f"K={K} kap={kap} sig={sig}  truth={truth:.6e}  P(pay>0)~? ")
    print(f"{'estimator':22s} {'median':>9s} {'p90':>9s} {'worst':>9s} {'vs r0':>7s} {'vs r1':>7s}")
    for n, _ in ests:
        e = np.array(errs[n])
        v0 = np.median([a/b for a, b in zip(errs['r0 direct'], e)])
        v1 = np.median([a/b for a, b in zip(errs['r1 cond-MC'], e)])
        print(f"{n:22s} {np.median(e):9.4%} {np.quantile(e,0.9):9.4%} {e.max():9.4%} {v0:6.2f}x {v1:6.2f}x")
