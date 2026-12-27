"""Gate calibration + the moment control, 24 seeds at the graded (num_paths, dt). $0."""
import math, sys
import numpy as np
sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
sys.path.insert(0, "/private/tmp/claude-502/s/331636899530/scratchpad/wc7")
import wincand as W   # noqa: E402

MU, X0, S_LO, S_HI, A_K, B_K, T, NSEG = 0.03, 1.0, 0.10, 0.60, 2.0, 5.0, 1.0, 4
H, K, A0, DT, NP = T / NSEG, 1.45, 0.05, 0.01, 400_000
F = X0 * np.exp(MU * T)
TRUTH = 8.930359185239e-03


def lat(rng, n):
    u = rng.random((n, NSEG))
    th = (1.0 - (1.0 - u) ** (1.0 / B_K)) ** (1.0 / A_K)
    return S_LO + (S_HI - S_LO) * th


def naive_euler(rng, n, nsteps):
    """The worst legal solver: Euler at the graded step + direct payoff average."""
    sig = lat(rng, n)
    dW = rng.standard_normal((n, nsteps)) * math.sqrt(T / nsteps)
    seg = np.minimum((np.arange(nsteps) * (T / nsteps) / H).astype(int), NSEG - 1)
    sp = sig[:, seg]
    x = np.full(n, X0)
    for i in range(nsteps):
        x = x + MU * x * (T / nsteps) + sp[:, i] * x * dW[:, i]
    a = (H * sig ** 2)[:, :2].sum(1)
    v = (H * sig ** 2).sum(1)
    hinge = float(np.mean(np.exp(-a / A0) * np.maximum(x - K, 0.0)))
    return hinge, x, v + 0.0


def exact_direct(rng, n):
    sig = lat(rng, n)
    v = (H * sig ** 2).sum(1)
    a = (H * sig ** 2)[:, :2].sum(1)
    z = rng.standard_normal(n)
    x = F * np.exp(np.sqrt(v) * z - 0.5 * v)
    return float(np.mean(np.exp(-a / A0) * np.maximum(x - K, 0.0))), x, v


if __name__ == "__main__":
    mom = W.volmix_moments(T, n_seg=NSEG, s_lo=S_LO, s_hi=S_HI, a=A_K, b=B_K,
                           mu=MU, X0=X0, Y0=0.0)
    print("moments (reused from L1's engine):", {k: f"{v:.12g}" for k, v in mom.items()})
    for label, fn in (("exact + direct avg", lambda r, n: exact_direct(r, n)),
                      ("euler(dt=0.01) + direct", lambda r, n: naive_euler(r, n, 100)),
                      ("euler(dt=0.005) + direct", lambda r, n: naive_euler(r, n, 200))):
        he, me, ve = [], [], []
        for s in range(24):
            rng = np.random.default_rng(1000 + s)
            h, x, v = fn(rng, NP)
            he.append(abs(h / TRUTH - 1.0))
            me.append(abs(x.mean() / mom["mean_X"] - 1.0))
            ve.append(abs(x.var() / mom["variance_X"] - 1.0))
        he, me, ve = map(np.array, (he, me, ve))
        print(f"\n{label}")
        print(f"  hinge  median {np.median(he):.4e}  p90 {np.percentile(he,90):.3e}  "
              f"worst {he.max():.3e}  -> worst is {he.max()/0.08:.3f}x of an 8% gate")
        print(f"  mean_X worst {me.max():.3e} (gate 2%)   var_X worst {ve.max():.3e} (gate 6%)")
