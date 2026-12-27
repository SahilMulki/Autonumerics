"""Independent truth routes + the Euler bias under common random numbers. $0."""
import math, sys
import numpy as np
sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
sys.path.insert(0, "/private/tmp/claude-502/s/331636899530/scratchpad/wc7")
import wincand as W                      # noqa: E402
import design                            # noqa: E402

MU, X0, S_LO, S_HI, A_K, B_K, T, NSEG = 0.03, 1.0, 0.10, 0.60, 2.0, 5.0, 1.0, 4
H, K, A0 = T / NSEG, 1.45, 0.05
F = X0 * np.exp(MU * T)
design.K = K


def bs(v):
    return W._volmix_bs_call(F, K, np.sqrt(np.maximum(v, 0.0)))


def half_law(ng):
    """Cell masses of A = H(s1^2+s2^2) by FFT self-convolution of the quarter law."""
    lo, hi = H * S_LO ** 2, H * S_HI ** 2
    e = np.linspace(lo, hi, ng + 1)
    th = (np.sqrt(e / H) - S_LO) / (S_HI - S_LO)
    p1 = np.diff(1.0 - (1.0 - np.clip(th, 0, 1) ** A_K) ** B_K)
    n = 1
    while n < 2 * ng:
        n <<= 1
    pa = np.fft.irfft(np.fft.rfft(p1, n) ** 2, n)[: 2 * ng - 1]
    pa = np.maximum(pa, 0.0); pa /= pa.sum()
    cent = 2 * lo + (np.arange(2 * ng - 1) + 1.0) * (hi - lo) / ng
    return cent, pa


def truth_fft(ng, m=4000):
    """Route B: FFT-build the half-law, rebin to m cells, then a 2-D Riemann sum.

    A genuinely different algorithm from route A (product Gauss-Legendre over the
    latents): the law of A is obtained by transforming the Kumaraswamy CDF and
    self-convolving it in the Fourier domain, and the outer integral is a midpoint
    rule rather than a Gauss rule. Rebinning is what makes the double sum tractable;
    its O(h^2) error is exposed by varying m.
    """
    c, p = half_law(ng)
    lo, hi = c[0], c[-1]
    edges = np.linspace(lo, hi, m + 1)
    idx = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, m - 1)
    pw = np.bincount(idx, weights=p, minlength=m)
    # mass-weighted cell centroid, so rebinning stays second order rather than first
    cc = np.bincount(idx, weights=p * c, minlength=m)
    ok = pw > 0
    cc = cc[ok] / pw[ok]
    pw = pw[ok]
    return float(np.sum(pw * np.exp(-cc / A0) * (bs(cc[:, None] + cc[None, :]) @ pw)))


def mc_truth(npaths, seed=7, chunk=2_000_000):
    """Route C: plain conditional MC, independent of both quadratures."""
    rng = np.random.default_rng(seed)
    tot, tot2, n = 0.0, 0.0, 0
    while n < npaths:
        m = min(chunk, npaths - n)
        u = rng.random((m, NSEG))
        th = (1.0 - (1.0 - u) ** (1.0 / B_K)) ** (1.0 / A_K)
        s2 = H * (S_LO + (S_HI - S_LO) * th) ** 2
        a, b = s2[:, :2].sum(1), s2[:, 2:].sum(1)
        y = np.exp(-a / A0) * bs(a + b)
        tot += y.sum(); tot2 += (y ** 2).sum(); n += m
    mean = tot / n
    return mean, math.sqrt(max(tot2 / n - mean ** 2, 0.0) / n)


def euler_crn(nsteps, npaths=400_000, seed=11):
    """Euler-Maruyama bias at a given step count, same latents + increments as exact."""
    rng = np.random.default_rng(seed)
    u = rng.random((npaths, NSEG))
    th = (1.0 - (1.0 - u) ** (1.0 / B_K)) ** (1.0 / A_K)
    sig = S_LO + (S_HI - S_LO) * th
    dt = T / nsteps
    dW = rng.standard_normal((npaths, nsteps)) * math.sqrt(dt)
    seg = np.minimum((np.arange(nsteps) * dt / H).astype(int), NSEG - 1)
    sp = sig[:, seg]
    x = np.full(npaths, X0)
    for i in range(nsteps):                               # Euler on the SAME dW
        x = x + MU * x * dt + sp[:, i] * x * dW[:, i]
    a = (H * sig ** 2)[:, :2].sum(1)
    v = (H * sig ** 2).sum(1)
    # Exact leg on the SAME increments: with sigma piecewise constant the solution is
    # X0 exp(mu T - V/2 + sum_i sigma_i dW_i). Pairing it with sigma*W(T) would be
    # wrong -- those differ whenever sigma varies over the path.
    xt = F * np.exp((sp * dW).sum(1) - 0.5 * v)
    w = np.exp(-a / A0)
    return (float(np.mean(w * np.maximum(x - K, 0.0))),
            float(np.mean(w * np.maximum(xt - K, 0.0))))


if __name__ == "__main__":
    for nq in (40, 50, 60, 70, 80):
        print(f"route A (tensor, nq={nq:3d})    {design.truth_tensor(nq, A0):.14e}")
    ta = design.truth_tensor(70, A0)
    for ng, m in ((1 << 18, 2000), (1 << 20, 4000), (1 << 20, 8000)):
        tb = truth_fft(ng, m)
        print(f"route B (FFT 2^{int(math.log2(ng))}, m={m:5d})  {tb:.14e}   rel to A {tb/ta-1:+.3e}")
    print("\nEuler-Maruyama bias under common random numbers (same latents + same dW):")
    for ns in (40, 50, 100, 200, 400):
        eu, ex = euler_crn(ns)
        print(f"  {ns:4d} steps  euler {eu:.6e}  exact {ex:.6e}  "
              f"bias {eu/ex-1:+.3%}   (dt={T/ns:.4f})")
