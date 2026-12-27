"""O1's truth, by two independent routes plus an exact-in-law sample. $0.

  Route A  wincand.latvol_hinge        exact rational lattice weights, exact
                                       piecewise-polynomial density of Theta, outer
                                       Gauss-Legendre split at the knots AND the cut
  Route B  wincand.latvol_hinge_fft    the density by FFT self-convolution on a uniform
                                       grid: a midpoint rule plus a transform, sharing no
                                       step with the rational arithmetic, second order in
                                       the spacing
  Route C  a 4 million path sample, exact in law, with the lattice collapsed -- it cannot
           resolve the twelfth digit and is not meant to; its job is to catch a wrong
           MODEL, which neither A nor B would.
"""
import math
import os
import sys

import numpy as np

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
import wincand as W  # noqa: E402

P = dict(W.LATVOL_PARAMS)
T, K, VSTAR = 1.0, 1.15, 0.22
CP = (T / P["n_seg"]) * P["c_idio"]
F = P["X0"] * math.exp(P["mu"] * T)


def route_c(n=4_000_000, seed=5, chunk=100_000):
    L, pL, _ = W.latvol_lattice_law(T, **{k: P[k] for k in
                                          ("n_seg", "n_at", "u0", "du", "w_off", "w_mod")})
    rng = np.random.default_rng(seed)
    s = s2 = 0.0
    k = 0
    while k < n:
        m = min(chunk, n - k)
        th = np.sqrt(1.0 - (1.0 - rng.random((m, P["n_seg"]))) ** 0.2)
        Vg = L[None, :] + CP * th.sum(1)[:, None]
        y = np.where(Vg >= VSTAR, W._volmix_bs_call(F, K, np.sqrt(Vg)), 0.0) @ pL
        s += float(y.sum())
        s2 += float((y * y).sum())
        k += m
    mean = s / n
    return mean, math.sqrt(max(s2 / n - mean * mean, 0.0) / n)


if __name__ == '__main__':
    print("the density of Theta, checked independently of the hinge:")
    xs, wn = np.polynomial.legendre.leggauss(60)
    mass = m1 = 0.0
    for i in range(P["n_seg"]):
        tt = i + 0.5 + 0.5 * xs
        ft = W.latvol_theta_density(tt, P["n_seg"])
        mass += 0.5 * float(wn @ ft)
        m1 += 0.5 * float(wn @ (ft * tt))
    exact_mean = P["n_seg"] * 5.0 * math.gamma(1.5) * math.gamma(5.0) / math.gamma(6.5)
    print(f"  total mass  = {mass:.17f}   (1 to {abs(mass-1):.1e})")
    print(f"  E[Theta]    = {m1:.16f}   exact {exact_mean:.16f}  "
          f"(rel {abs(m1-exact_mean)/exact_mean:.1e})")

    print("\nroute A, over node counts:")
    prev = None
    for nq in (32, 48, 64, 80, 96):
        v = W.latvol_hinge(T, K, VSTAR, nq=nq, **P)
        d = "" if prev is None else f"   step {abs(v-prev)/abs(v):.2e}"
        print(f"  nq={nq:3d}  {v:.16e}{d}")
        prev = v
    a = W.latvol_hinge(T, K, VSTAR, nq=96, **P)

    print("\nroute B, Richardson in the grid spacing:")
    vs = []
    for ng in (2000, 4000, 8000):
        v = W.latvol_hinge_fft(T, K, VSTAR, ng=ng, **P)
        vs.append(v)
        print(f"  ng={ng:5d} {v:.16e}")
    print(f"  successive-difference ratio = {(vs[0]-vs[1])/(vs[1]-vs[2]):.3f}"
          f"   (4 == second order)")
    rich = vs[2] + (vs[2] - vs[1]) / 3.0
    print(f"  Richardson  {rich:.16e}   vs A: rel {abs(a-rich)/abs(a):.3e}")

    print("\nroute C, 4 million paths, exact in law:")
    mean, se = route_c()
    print(f"  {mean:.10f}  SE {se:.2e}   z = {(mean-a)/se:+.3f}   "
          f"rel {(mean-a)/a:+.2e}")
