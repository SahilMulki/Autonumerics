"""win-candidates-6 design probe: the continuous-latent entry.

Measures, before any model runs: the truth by independent routes, the estimator
ladder paired over 24 seeds, the discretisation bias at the graded step, and the
variance decomposition that sets the ceiling.  numpy + stdlib only, matching the
solver contract.  Run:  uv run python final.py [what]
"""
import sys, numpy as np
from math import erf, sqrt, exp, lgamma

_erfv = np.vectorize(erf, otypes=[float])
def ncdf(x): return 0.5*(1.0 + _erfv(np.asarray(x, float)/sqrt(2.0)))

def bs_call(F, K, v):
    F, K, v = np.broadcast_arrays(np.asarray(F,float), np.asarray(K,float), np.asarray(v,float))
    out = np.maximum(F - K, 0.0).astype(float)
    ok = v > 0
    if np.any(ok):
        d1 = (np.log(F[ok]/K[ok]) + 0.5*v[ok]**2)/v[ok]
        out[ok] = F[ok]*ncdf(d1) - K[ok]*ncdf(d1 - v[ok])
    return out

class Model:
    def __init__(self, X0=1.0, mu=0.03, T=1.0, n_seg=4, s_lo=0.10, s_hi=0.60,
                 a=2.0, b=5.0, K=1.8):
        self.X0, self.mu, self.T, self.n_seg = X0, mu, T, n_seg
        self.s_lo, self.s_hi, self.a, self.b, self.K = s_lo, s_hi, a, b, K
        self.dseg = T/n_seg
    def s(self, th):  return self.s_lo + (self.s_hi-self.s_lo)*np.asarray(th, float)
    def dens(self, th):
        a, b = self.a, self.b
        return a*b*th**(a-1.0)*(1.0-th**a)**(b-1.0)
    def inv_cdf(self, u):
        return (1.0 - (1.0-np.asarray(u, float))**(1.0/self.b))**(1.0/self.a)
    def th_mom(self, n):
        return self.b*exp(lgamma(1.0+n/self.a)+lgamma(self.b)-lgamma(1.0+n/self.a+self.b))
    @property
    def F(self): return self.X0*exp(self.mu*self.T)

# ---------------------------------------------------------------- truth routes
def truth_tensor(m, nq=60, chunk=3_000_000):
    """route A: n_seg-dimensional Gauss-Legendre in theta against the density."""
    x, w = np.polynomial.legendre.leggauss(nq)
    th = 0.5*(x+1.0); wt = 0.5*w*m.dens(th); s2 = m.s(th)**2
    idx = np.indices((nq,)*m.n_seg).reshape(m.n_seg, -1)
    tot = 0.0
    for st in range(0, idx.shape[1], chunk):
        sl = idx[:, st:st+chunk]
        tot += float(np.sum(wt[sl].prod(axis=0)*bs_call(m.F, m.K, np.sqrt(m.dseg*s2[sl].sum(axis=0)))))
    return tot

def truth_tensor_u(m, nq=60, chunk=3_000_000):
    """route B: the same integral after u = F_theta(theta), so the weight is
    uniform and both the nodes and the integrand differ from route A.  The
    inverse CDF has an unbounded derivative at u=1, so this one converges
    algebraically and is a consistency check rather than a precision route."""
    x, w = np.polynomial.legendre.leggauss(nq)
    u = 0.5*(x+1.0); wt = 0.5*w
    s2 = m.s(m.inv_cdf(u))**2
    idx = np.indices((nq,)*m.n_seg).reshape(m.n_seg, -1)
    tot = 0.0
    for st in range(0, idx.shape[1], chunk):
        sl = idx[:, st:st+chunk]
        tot += float(np.sum(wt[sl].prod(axis=0)*bs_call(m.F, m.K, np.sqrt(m.dseg*s2[sl].sum(axis=0)))))
    return tot

def v_law(m, ng=1 << 20):
    """density/CDF of V by FFT convolution of the one-segment law."""
    lo1, hi1 = m.dseg*m.s_lo**2, m.dseg*m.s_hi**2
    grid = np.linspace(0.0, m.n_seg*(hi1-lo1) + (hi1-lo1), ng, endpoint=False)
    h = grid[1]-grid[0]; u = grid + lo1
    ins = (u >= lo1) & (u <= hi1); uu = u[ins]
    th = (np.sqrt(uu/m.dseg) - m.s_lo)/(m.s_hi - m.s_lo)
    f1 = np.zeros(ng)
    f1[ins] = m.dens(np.clip(th, 1e-15, 1-1e-15))/(2.0*(m.s_hi-m.s_lo)*np.sqrt(m.dseg*uu))
    f1 /= f1.sum()*h
    f = np.fft.irfft(np.fft.rfft(f1)**m.n_seg, n=ng)*h**(m.n_seg-1)
    f = np.maximum(f, 0.0); f /= f.sum()*h
    support = grid + m.n_seg*lo1
    cdf = np.cumsum(f)*h; cdf /= cdf[-1]
    return support, cdf, f, h

def truth_fft(m, ng=1 << 22):
    """route C: 1-d integral against the FFT-convolved density of V."""
    support, cdf, f, h = v_law(m, ng)
    return float(np.sum(f*bs_call(m.F, m.K, np.sqrt(np.maximum(support, 1e-300)))))*h

# ------------------------------------------------------------------- moments
def moments(m, nq=400):
    x, w = np.polynomial.legendre.leggauss(nq)
    th = 0.5*(x+1.0); wt = 0.5*w*m.dens(th)
    d, s0, ds = m.dseg, m.s_lo, m.s_hi-m.s_lo
    m1, m2, m3, m4 = (m.th_mom(k) for k in (1, 2, 3, 4))
    Es2 = s0**2 + 2*s0*ds*m1 + ds**2*m2
    Es4 = s0**4 + 4*s0**3*ds*m1 + 6*s0**2*ds**2*m2 + 4*s0*ds**3*m3 + ds**4*m4
    mgf = float(np.sum(wt*np.exp(d*m.s(th)**2)))
    EX, EV = m.F, m.n_seg*d*Es2
    return dict(mean_X=EX, var_X=m.X0**2*exp(2*m.mu*m.T)*mgf**m.n_seg - EX**2,
                mean_V=EV, var_V=m.n_seg*d**2*(Es4-Es2**2))

# ------------------------------------------------------------------ estimators
def _th(m, rng, N):        return m.inv_cdf(rng.random((m.n_seg, N)))
def _V(m, th):             return m.dseg*np.sum(m.s(th)**2, axis=0)

def r0(m, N, rng):
    """direct: sample the latents and the terminal Gaussian, average the payoff"""
    V = _V(m, _th(m, rng, N))
    X = m.X0*np.exp(m.mu*m.T - 0.5*V + np.sqrt(V)*rng.standard_normal(N))
    return float(np.mean(np.maximum(X - m.K, 0.0)))

def r1(m, N, rng):
    """+ the terminal Gaussian integrated out in closed form (manual rule 0b)"""
    return float(np.mean(bs_call(m.F, m.K, np.sqrt(_V(m, _th(m, rng, N))))))

def r2(m, N, rng):
    """+ the latents Latin-hypercube stratified, one stratum per path per factor"""
    u = np.stack([(rng.permutation(N)+rng.random(N))/N for _ in range(m.n_seg)])
    return float(np.mean(bs_call(m.F, m.K, np.sqrt(_V(m, m.inv_cdf(u))))))

_VC = {}
def r3(m, N, rng, ng=1 << 20):
    """+ the integrated variance's own law built by convolution and stratified"""
    key = (m.n_seg, m.s_lo, m.s_hi, m.dseg, ng)
    if key not in _VC:
        s, c, _f, _h = v_law(m, ng); _VC[key] = (s, c)
    support, cdf = _VC[key]
    V = np.interp((np.arange(N)+rng.random(N))/N, cdf, support)
    return float(np.mean(bs_call(m.F, m.K, np.sqrt(np.maximum(V, 1e-300)))))

# ------------------------------------------------------- discretisation bias
def euler_bias(m, N, rng, steps_per_seg):
    """Euler-Maruyama on the graded grid instead of exact segment sampling."""
    th = _th(m, rng, N); s = m.s(th)
    h = m.dseg/steps_per_seg
    X = np.full(N, m.X0)
    for k in range(m.n_seg):
        sk = s[k]
        for _ in range(steps_per_seg):
            X = X*(1.0 + m.mu*h + sk*sqrt(h)*rng.standard_normal(N))
    V = _V(m, th)
    return float(np.mean(np.maximum(X - m.K, 0.0))), float(np.mean(V))

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    m = Model()
    if what in ("truth", "all"):
        print("== truth, independent routes")
        for nq in (40, 60, 80):
            print(f"  A tensor GL(theta) nq={nq:3d}   {truth_tensor(m, nq):.14e}")
        for nq in (60, 90):
            print(f"  B tensor GL(u)     nq={nq:3d}   {truth_tensor_u(m, nq):.14e}")
        print(f"  C FFT convolution  2^22      {truth_fft(m):.14e}")
        print("  moments:", {k: round(v, 12) for k, v in moments(m).items()})
    if what in ("ladder", "all"):
        truth = truth_tensor(m, 60); N = 400_000; S = 24
        ests = [('r0 direct', r0), ('r1 + Gaussian out (named)', r1),
                ('r2 + latents LHS', r2), ('r3 + V law built, stratified', r3)]
        errs = {n: [] for n, _ in ests}
        for sd in range(S):
            for n, f in ests:
                errs[n].append(abs(f(m, N, np.random.default_rng(1000+sd))/truth - 1.0))
        print(f"\n== estimator ladder, {S} paired seeds, N={N}, truth={truth:.10e}")
        print(f"{'estimator':30s} {'median':>9s} {'p90':>9s} {'worst':>9s} {'vs r0':>9s} {'vs r1':>9s}")
        for n, _ in ests:
            e = np.array(errs[n])
            g0 = np.median([a/b for a, b in zip(errs['r0 direct'], e)])
            g1 = np.median([a/b for a, b in zip(errs['r1 + Gaussian out (named)'], e)])
            print(f"{n:30s} {np.median(e):9.4%} {np.quantile(e,0.9):9.4%} {e.max():9.4%} {g0:8.2f}x {g1:8.2f}x")
