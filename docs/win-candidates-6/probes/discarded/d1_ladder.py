import sys, numpy as np
from math import sqrt, exp
sys.path.insert(0, '/private/tmp/claude-502/s/331636899530/scratchpad/wc6')
from mix import Model, bs_call, hinge_truth

def paths_theta(m, u):
    return m.inv_cdf(u)

def r0(m, N, rng):
    """direct average"""
    th = m.inv_cdf(rng.random(N)); S = m.sigma(th)
    t1, t2, t3 = m.dates; d2, d3 = t2 - t1, t3 - t2
    z = rng.standard_normal((3, N))
    X1 = m.X0 * np.exp((m.mu - .5*S**2)*t1 + S*sqrt(t1)*z[0])
    X2 = X1 * np.exp((m.mu - .5*S**2)*d2 + S*sqrt(d2)*z[1])
    X3 = X2 * np.exp((m.mu - .5*S**2)*d3 + S*sqrt(d3)*z[2])
    return float(np.mean(np.maximum((X1+X2+X3)/3.0 - m.K, 0.0)))

def _inner(m, th, z1, z2):
    S = m.sigma(th)
    t1, t2, t3 = m.dates; d2, d3 = t2 - t1, t3 - t2
    X1 = m.X0 * np.exp((m.mu - .5*S**2)*t1 + S*sqrt(t1)*z1)
    X2 = X1 * np.exp((m.mu - .5*S**2)*d2 + S*sqrt(d2)*z2)
    return bs_call(X2*exp(m.mu*d3), 3.0*m.K - X1 - X2, S*sqrt(d3)) / 3.0

def r1(m, N, rng):
    """conditional MC: last increment integrated out in closed form (manual rule 0b)"""
    th = m.inv_cdf(rng.random(N))
    z = rng.standard_normal((2, N))
    return float(np.mean(_inner(m, th, z[0], z[1])))

def r2(m, N, rng):
    """r1 + the latent stratified (N strata, closed-form inverse CDF)"""
    u = (np.arange(N) + rng.random(N)) / N
    th = m.inv_cdf(u)
    z = rng.standard_normal((2, N))
    return float(np.mean(_inner(m, th, z[0], z[1])))

def _strat_normal(N, rng):
    u = (rng.permutation(N) + rng.random(N)) / N
    from statistics import NormalDist
    nd = NormalDist()
    return np.array([nd.inv_cdf(v) for v in u])

def r3(m, N, rng):
    """r2 + z1,z2 Latin-hypercube stratified as well"""
    u = (np.arange(N) + rng.random(N)) / N
    th = m.inv_cdf(u)
    z1 = _strat_normal(N, rng); z2 = _strat_normal(N, rng)
    return float(np.mean(_inner(m, th, z1, z2)))

def r4(m, N, rng, nq=64):
    """latent by Gauss-Legendre quadrature against its density, (z1,z2) MC per node"""
    x, w = np.polynomial.legendre.leggauss(nq)
    th = 0.5*(x+1.0); wq = 0.5*w*m.dens(th)
    wq = wq / wq.sum()
    per = max(1, N // nq)
    tot = 0.0
    for i in range(nq):
        z = rng.standard_normal((2, per))
        tot += wq[i] * float(np.mean(_inner(m, np.full(per, th[i]), z[0], z[1])))
    return tot

def r5(m, N, rng, nq=64):
    """r4 with the per-node paths allocated by each node's contribution (two-pass)"""
    x, w = np.polynomial.legendre.leggauss(nq)
    th = 0.5*(x+1.0); wq = 0.5*w*m.dens(th); wq = wq/wq.sum()
    pilot = max(64, N // (20*nq))
    sd = np.empty(nq); mu_ = np.empty(nq)
    for i in range(nq):
        z = rng.standard_normal((2, pilot))
        v = _inner(m, np.full(pilot, th[i]), z[0], z[1])
        sd[i] = v.std() + 1e-300; mu_[i] = v.mean()
    alloc = wq * sd; alloc = alloc / alloc.sum()
    rest = N - nq*pilot
    tot = 0.0
    for i in range(nq):
        n_i = max(8, int(alloc[i]*rest))
        z = rng.standard_normal((2, n_i))
        tot += wq[i] * float(np.mean(_inner(m, np.full(n_i, th[i]), z[0], z[1])))
    return tot

if __name__ == "__main__":
    K = float(sys.argv[1]) if len(sys.argv) > 1 else 1.45
    N = 400_000
    m = Model(K=K)
    truth = hinge_truth(m, 1, 80, 80)
    print(f"K={K}  truth={truth:.10e}")
    ests = [('r0 direct', r0), ('r1 cond-MC', r1), ('r2 +strat latent', r2),
            ('r3 +LHS z', r3), ('r4 latent quadrature', r4), ('r5 +allocated', r5)]
    S = 12
    errs = {n: [] for n, _ in ests}
    for s in range(S):
        for n, f in ests:
            rng = np.random.default_rng(1000+s)
            errs[n].append(abs(f(m, N, rng)/truth - 1.0))
    base = np.median(errs['r0 direct'])
    print(f"{'estimator':24s} {'median':>10s} {'p90':>10s} {'worst':>10s} {'ratio':>8s}")
    for n, _ in ests:
        e = np.array(errs[n])
        print(f"{n:24s} {np.median(e):10.4%} {np.quantile(e,0.9):10.4%} {e.max():10.4%} "
              f"{np.median([a/b for a,b in zip(errs['r0 direct'], e)]):8.2f}x")
