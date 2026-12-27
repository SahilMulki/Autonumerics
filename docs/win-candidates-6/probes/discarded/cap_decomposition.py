import sys, numpy as np
sys.path.insert(0, '/private/tmp/claude-502/s/331636899530/scratchpad/wc6')
from mix2 import Model, A_route1, hinge_truth

def decomp(m, nth=400, nz=60):
    """Var(payoff) = E[Var(payoff|th)] + Var(E[payoff|th]); all deterministic."""
    x, wq = np.polynomial.legendre.leggauss(nth)
    th = 0.5*(x+1.0); w = 0.5*wq*m.dens(th)
    A1 = A_route1(m, m.mu(th), nz=nz)              # E[payoff | th]
    mean = float(np.sum(w*A1))
    var_cond_mean = float(np.sum(w*(A1-mean)**2))  # Var(E[.|th])
    # E[payoff^2 | th] by direct 3-d GH (kinked, so use many nodes)
    z, wz = np.polynomial.hermite_e.hermegauss(nz); wz = wz/np.sqrt(2*np.pi)
    from math import sqrt
    t1,t2,t3 = m.dates; d2,d3 = t2-t1, t3-t2; S = m.sig
    Z1 = z[:,None,None,None]; Z2 = z[None,:,None,None]; Z3 = z[None,None,:,None]
    MU = m.mu(th)[None,None,None,:]
    X1 = m.X0*np.exp((MU-.5*S**2)*t1 + S*sqrt(t1)*Z1)
    X2 = X1*np.exp((MU-.5*S**2)*d2 + S*sqrt(d2)*Z2)
    X3 = X2*np.exp((MU-.5*S**2)*d3 + S*sqrt(d3)*Z3)
    pay = np.maximum((X1+X2+X3)/3.0 - m.K, 0.0)
    E2 = np.einsum('i,j,k,ijkl->l', wz, wz, wz, pay**2)
    e_var_cond = float(np.sum(w*(E2 - A1**2)))
    tot = e_var_cond + var_cond_mean
    return mean, tot, e_var_cond, var_cond_mean

if __name__ == "__main__":
    for (kap, sig, K) in [(0.9,0.18,1.6),(0.9,0.05,1.6),(1.4,0.05,2.0),
                          (1.4,0.10,2.0),(2.0,0.05,2.6),(0.9,0.18,2.0)]:
        m = Model(kap=kap, sig=sig, K=K)
        mean, tot, ev, vm = decomp(m, nth=200, nz=50)
        rse0 = np.sqrt(tot/400_000)/mean
        rse_strat = np.sqrt(ev/400_000)/mean
        print(f"kap={kap} sig={sig} K={K}: truth={mean:.4e}  "
              f"latent share={vm/tot:7.2%}  rse_r0={rse0:7.4%}  rse_strat={rse_strat:7.4%}  "
              f"max ratio={rse0/rse_strat:6.2f}x")
