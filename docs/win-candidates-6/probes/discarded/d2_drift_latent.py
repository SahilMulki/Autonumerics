"""Continuous-latent design, v2: the latent sets the DRIFT (decisive), the
diffusion is a fixed small constant (residual).  numpy + stdlib only."""
import numpy as np
from math import erf, sqrt, exp

SQ2PI = sqrt(2.0 * np.pi)
_erfv = np.vectorize(erf, otypes=[float])
def ncdf(x): return 0.5 * (1.0 + _erfv(np.asarray(x, float) / sqrt(2.0)))

def bs_call(F, Kc, v):
    F, Kc, v = np.broadcast_arrays(np.asarray(F,float), np.asarray(Kc,float), np.asarray(v,float))
    out = np.where(Kc > 0, 0.0, F - Kc)
    pos = Kc > 0
    if np.any(pos):
        Fp, Kp, vp = F[pos], Kc[pos], v[pos]
        d1 = (np.log(Fp/Kp) + 0.5*vp*vp)/vp
        out[pos] = Fp*ncdf(d1) - Kp*ncdf(d1 - vp)
    return out

class Model:
    def __init__(self, X0=1.0, m0=0.02, kap=0.9, sig=0.18, T=1.0,
                 dates=(0.2, 0.6, 1.0), a=2.0, b=5.0, K=1.6):
        self.X0, self.m0, self.kap, self.sig, self.T = X0, m0, kap, sig, T
        self.dates = np.array(dates, float); self.a, self.b, self.K = a, b, K
    def mu(self, th):   return self.m0 + self.kap * np.asarray(th, float)
    def dens(self, th):
        a, b = self.a, self.b
        return a*b*th**(a-1.0)*(1.0-th**a)**(b-1.0)
    def inv_cdf(self, u):
        return (1.0 - (1.0 - np.asarray(u, float))**(1.0/self.b))**(1.0/self.a)

def A_route1(m, mu, nz=60):
    """E[(Abar-K)^+ | mu]: condition on (z1,z2), analytic in z3."""
    z, w = np.polynomial.hermite_e.hermegauss(nz); w = w/SQ2PI
    t1, t2, t3 = m.dates; d2, d3 = t2-t1, t3-t2; S = m.sig
    mu = np.atleast_1d(np.asarray(mu, float))
    Z1 = z[:,None,None]; Z2 = z[None,:,None]; MU = mu[None,None,:]
    X1 = m.X0*np.exp((MU-.5*S**2)*t1 + S*sqrt(t1)*Z1)
    X2 = X1*np.exp((MU-.5*S**2)*d2 + S*sqrt(d2)*Z2)
    inner = bs_call(X2*np.exp(MU*d3), 3.0*m.K - X1 - X2, np.full_like(X2, S*sqrt(d3)))/3.0
    return np.einsum('i,j,ijk->k', w, w, inner)

def A_route2(m, mu, nz=60):
    """same, conditioning on (z2,z3) and analytic in z1 -- independent route."""
    z, w = np.polynomial.hermite_e.hermegauss(nz); w = w/SQ2PI
    t1, t2, t3 = m.dates; d2, d3 = t2-t1, t3-t2; S = m.sig
    mu = np.atleast_1d(np.asarray(mu, float))
    Z2 = z[:,None,None]; Z3 = z[None,:,None]; MU = mu[None,None,:]
    b2 = (MU-.5*S**2)*d2 + S*sqrt(d2)*Z2
    b3 = (MU-.5*S**2)*d3 + S*sqrt(d3)*Z3
    c = (1.0 + np.exp(b2) + np.exp(b2+b3))/3.0
    F1 = m.X0*np.exp(MU*t1)
    inner = c*bs_call(F1/c*np.ones_like(c), np.full_like(c, m.K)/c*np.ones_like(c),
                      np.full_like(c, S*sqrt(t1)))
    # c * E[(X1 - K/c)^+] with X1 forward F1
    inner = c*bs_call(np.broadcast_to(F1, c.shape), m.K/c, np.full_like(c, S*sqrt(t1)))
    return np.einsum('i,j,ijk->k', w, w, inner)

def hinge_truth(m, route=1, nth=80, nz=60):
    x, wq = np.polynomial.legendre.leggauss(nth)
    th = 0.5*(x+1.0); wq = 0.5*wq
    A = (A_route1 if route == 1 else A_route2)(m, m.mu(th), nz=nz)
    return float(np.sum(wq*m.dens(th)*A))

def moments(m, nth=200):
    x, wq = np.polynomial.legendre.leggauss(nth)
    th = 0.5*(x+1.0); w = 0.5*wq*m.dens(th)
    MU = m.mu(th); S2 = m.sig**2
    EX  = m.X0*float(np.sum(w*np.exp(MU*m.T)))
    EX2 = m.X0**2*float(np.sum(w*np.exp((2*MU+S2)*m.T)))
    EA  = m.X0*float(np.sum(w*np.mean([np.exp(MU*t) for t in m.dates], axis=0)))
    tot = 0.0
    for ti in m.dates:
        for tj in m.dates:
            tot += m.X0**2*float(np.sum(w*np.exp(MU*(ti+tj) + S2*min(ti,tj))))
    EA2 = tot/9.0
    return dict(mean_X=EX, var_X=EX2-EX**2, mean_A=EA, var_A=EA2-EA**2)

if __name__ == "__main__":
    m = Model()
    for nz in (40, 60, 80):
        print(f"nz={nz:3d}  r1={hinge_truth(m,1,80,nz):.14e}  r2={hinge_truth(m,2,80,nz):.14e}")
    print(moments(m))
