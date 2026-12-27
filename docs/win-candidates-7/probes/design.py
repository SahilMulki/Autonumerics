"""Two-latent-conditional design probe. $0.

Model is L1's exactly -- GBM, mu=0.03, X0=1, sigma piecewise constant on four
quarters with sigma_k = s_lo + (s_hi-s_lo) theta_k, theta_k iid Kumaraswamy(2,5)
(density 10 t (1-t^2)^4). The ONE thing that changes is the graded payoff:

    L1:  (X(T) - K)^+                  -> conditional is BS(V),        V = A + B
    new: phi(A) * (X(T) - K)^+         -> conditional is phi(A) BS(V)

with A = first-half integrated variance, B = second-half, V = A + B, A _||_ B.
phi is smooth and analytic so the truth integrand stays spectral; phi(A) = exp(-A/a0).

The conditional expectation is now a function of TWO scalars that do not collapse:
stratifying V leaves phi(A) varying inside each stratum, stratifying A leaves BS
varying. That is the property under test.
"""
import sys
import numpy as np
sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
import wincand as W  # noqa: E402

MU, X0, S_LO, S_HI, A_K, B_K, T, NSEG = 0.03, 1.0, 0.10, 0.60, 2.0, 5.0, 1.0, 4
H = T / NSEG


def atoms_half(nq):
    """Weighted atoms of A = H*(s1^2+s2^2), i.e. the two-quarter integrated variance."""
    th, w = W._volmix_nodes(A_K, B_K, nq)
    s2 = (S_LO + (S_HI - S_LO) * th) ** 2
    a, wa = W._volmix_atoms(s2, w, 2)       # two segments
    return H * a, wa


def bs(v):
    return W._volmix_bs_call(X0 * np.exp(MU * T), K, np.sqrt(np.maximum(v, 0.0)))


def truth_tensor(nq, a0):
    """Route A: product-rule tensor over the two independent half-variances."""
    a, wa = atoms_half(nq)
    b, wb = atoms_half(nq)
    tot = 0.0
    for i in range(len(a)):                      # chunk over A to bound memory
        tot += float(wa[i] * np.exp(-a[i] / a0) * np.sum(wb * bs(a[i] + b)))
    return tot


if __name__ == "__main__":
    K = float(sys.argv[1]) if len(sys.argv) > 1 else 1.8
    a0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    a, wa = atoms_half(40)
    print(f"K={K}  a0={a0}")
    print(f"A: mean {np.sum(wa*a):.6f}  sd {np.sqrt(np.sum(wa*a**2)-np.sum(wa*a)**2):.6f}"
          f"  range [{a.min():.5f}, {a.max():.5f}]")
    print(f"phi=exp(-A/a0): mean {np.sum(wa*np.exp(-a/a0)):.6f}"
          f"  range [{np.exp(-a.max()/a0):.4f}, {np.exp(-a.min()/a0):.4f}]")
    for nq in (30, 40, 50, 60):
        print(f"  nq={nq:3d}  hinge = {truth_tensor(nq, a0):.14e}")
