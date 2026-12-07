"""Does substepping cost the order measurement, and does a FIXED substep count
keep it?

Two idioms for the same scheme (the pipeline's G02 implicit midpoint):
  A) h <= H_MAX  -- M = ceil(dt/H_MAX) grows as dt shrinks, so h is pinned and the
     error stops depending on the graded dt. This is what the pipeline's own G01
     winner does, and G01's `order` component came back unresolved ("-").
  B) M fixed     -- h = dt/M shrinks with dt, so the error falls at the scheme's own
     order and the ladder still measures something.

At the graded dt the two are the SAME solver (M = 20 either way), so the accuracy
already measured is unaffected; the question is only what the ladder reads.
Sampling is held common by using one seed at every level, so what moves is bias.
"""
import sys

import numpy as np

sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
import problems as P  # noqa: E402

G02 = [p for p in P.PROBLEMS if p["id"] == "G02"][0]
TRUTH = G02["moments"](1.0)
L, K, SIGMA, X0 = 12.5, 2.0, 1.0, 0.0
LAM = 50.0


def solve(num_paths, dt, T, seed, M):
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    h = dt / M
    sqh = np.sqrt(h)
    a = h * L
    p = (2.0 + a) / a
    p3_27, p_3 = p ** 3 / 27.0, p / 3.0
    X = np.full(num_paths, X0)
    for _ in range(Nt * M):
        dW = sqh * rng.standard_normal(num_paths)
        q = (2.0 * X + a * K + SIGMA * dW) / a
        r = np.sqrt(0.25 * q * q + p3_27)
        A = np.cbrt(0.5 * np.abs(q) + r)
        m = np.sign(q) * (A - p_3 / A)
        X = 2.0 * m - X
    return float(np.mean(X)), float(np.var(X, ddof=1))


H_MAX = 0.002
N, SEED = 400000, 1000
print(f"truth mean {TRUTH['mean']:.8f}  variance {TRUTH['variance']:.8f}")
print(f"{'dt':>7s} | {'idiom':12s} {'M':>4s} {'h':>8s} "
      f"{'var rel err':>12s} {'mean rel err':>13s}")
for dt in (0.04, 0.02, 0.01, 0.005):
    for label, M in (("h<=H_MAX", max(1, int(np.ceil(dt / H_MAX - 1e-12)))),
                     ("M=20 fixed", 20)):
        mu, var = solve(N, dt, 1.0, SEED, M)
        print(f"{dt:7.4f} | {label:12s} {M:4d} {dt / M:8.5f} "
              f"{abs(var - TRUTH['variance']) / TRUTH['variance']:12.3e} "
              f"{abs(mu - TRUTH['mean']) / abs(TRUTH['mean']):13.3e}")
