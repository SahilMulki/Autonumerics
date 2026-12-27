"""Discretisation bias under common random numbers: the same latents and the same
Brownian increments drive the Euler recursion and the exact segment law, so the
difference is bias with (almost) no Monte-Carlo noise."""
import sys, numpy as np
from math import sqrt, exp
sys.path.insert(0, '/Users/sahilmulki/Autonumerics/docs/win-candidates-6/probes')
from final import Model, truth_tensor, _th

def crn_pair(m, N, rng, sps):
    th = _th(m, rng, N); s = m.s(th)
    h = m.dseg/sps
    X_e = np.full(N, m.X0)            # Euler-Maruyama
    logX = np.zeros(N)                # exact, same increments
    for k in range(m.n_seg):
        sk = s[k]
        for _ in range(sps):
            dW = sqrt(h)*rng.standard_normal(N)
            X_e = X_e*(1.0 + m.mu*h + sk*dW)
            logX += (m.mu - 0.5*sk*sk)*h + sk*dW
    X_x = m.X0*np.exp(logX)
    pe = np.maximum(X_e - m.K, 0.0); px = np.maximum(X_x - m.K, 0.0)
    return pe.mean(), px.mean(), (pe-px).mean(), (pe-px).std(ddof=1)/sqrt(N)

if __name__ == "__main__":
    m = Model(); truth = truth_tensor(m, 60)
    print(f"truth = {truth:.10e}\n")
    print(f"{'steps/seg':>10s} {'total':>6s} {'Euler':>12s} {'exact(CRN)':>12s} "
          f"{'bias':>10s} {'bias SE':>9s}")
    for sps in (10, 20, 25, 50, 100):
        e, x, d, se = crn_pair(m, 400_000, np.random.default_rng(777), sps)
        print(f"{sps:10d} {sps*m.n_seg:6d} {e:12.6e} {x:12.6e} "
              f"{d/truth:+9.3%} {se/truth:8.3%}")
