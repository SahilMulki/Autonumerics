"""Variance-reduced floors for C1 and C2, same metric and same 16 seeds as `floors2.py`.

Why this exists. The floors in `floors.py` / `floors2.py` are **i.i.d.** sampling floors:
each draws the exact law independently per path, so what is left is 1/sqrt(N) noise. That
is a floor for an i.i.d. sampler and *not* a floor for any solver -- win-candidates-3's
G03 plan 2 beat its own measured floor by 220x with a stratified inverse-CDF draw. So
wherever the graded law is tractable, the recorded headroom is a LOWER bound and an
entry excluded on it may not actually be excluded.

`verify.moment_frac_tol` scores only mean and variance, and on both entries those depend
on a single Gaussian:
  C2  S_T = S0 exp(mu T + sigma B^H_T),  B^H_T ~ N(0, T^(2H))
  C1  X_T is Gaussian with the mean/variance `sdde_additive_moments` gives in closed form
Stratifying that one coordinate turns Monte-Carlo averaging into quadrature.

C2 keeps the exact fBm *path* law, because the entry also grades the `avg` time average
and a terminal-only sampler cannot produce it. The construction is Gaussian conditioning:
stratify B^H_T, then draw B^H_{t1..t_{N-1}} from its law conditional on that value --
  m = C[:-1,-1] z_T / C[-1,-1],   K = C[:-1,:-1] - outer(C[:-1,-1], C[:-1,-1]) / C[-1,-1]
-- which is the same joint distribution, only with its last coordinate stratified.
"""
import os, sys, tempfile, time, json

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)
import problems as P   # noqa: E402
import verify as V     # noqa: E402

PROBS = {p["id"]: p for p in P.PROBLEMS}

C2_VR = '''\
import numpy as np
from statistics import NormalDist

H, MU, SIGMA, S0 = 0.7, 0.05, 0.6, 1.0
NGRID = 100


def _ndtri(u):
    """Inverse standard normal CDF. `scipy` is blocked in the benchmark sandbox, and
    an Acklam-style rational approximation tops out near 1e-9 relative -- which is
    the quantity being measured here, so it would become the floor. `statistics.
    NormalDist.inv_cdf` is stdlib and double-precision; 400k scalar calls cost ~0.4s.
    """
    nd = NormalDist()
    return np.fromiter(map(nd.inv_cdf, u), dtype=float, count=len(u))

def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, T, NGRID + 1)
    tt = t[1:]                                  # B^H_0 = 0 identically
    s = tt[:, None]; u = tt[None, :]
    cov = 0.5 * (s ** (2 * H) + u ** (2 * H) - np.abs(u - s) ** (2 * H))
    cov = cov + 1e-14 * np.eye(len(tt))

    # --- condition the path on its own terminal value -------------------------
    v = cov[:-1, -1]
    s2 = cov[-1, -1]                            # = T**(2H)
    K = cov[:-1, :-1] - np.outer(v, v) / s2
    Lk = np.linalg.cholesky(K + 1e-13 * np.eye(len(K)))

    # --- stratify the terminal coordinate: one draw per 1/num_paths bin -------
    idx = rng.permutation(num_paths)
    uu = (idx + rng.random(num_paths)) / num_paths
    zT = np.sqrt(s2) * _ndtri(uu)

    term = np.empty(num_paths)
    avg = np.empty(num_paths)
    block = 50000
    for i in range(0, num_paths, block):
        n = min(block, num_paths - i)
        zt = zT[i:i + n]
        m = np.outer(zt / s2, v)
        z = rng.standard_normal((n, len(K)))
        bh = np.concatenate([m + z @ Lk.T, zt[:, None]], axis=1)
        sp = S0 * np.exp(MU * tt[None, :] + SIGMA * bh)
        sp = np.concatenate([np.full((n, 1), S0), sp], axis=1)
        term[i:i + n] = sp[:, -1]
        avg[i:i + n] = np.trapezoid(sp, t, axis=1) / T
    return {"terminal_paths": term,
            "empirical_mean": float(np.mean(term)),
            "empirical_variance": float(np.var(term, ddof=1)),
            "functionals": {"avg": float(np.mean(avg))},
            "num_paths": num_paths, "dt": dt, "T": T}
'''

C1_VR = '''\
import numpy as np
from statistics import NormalDist
import sys
sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
from wincand import sdde_additive_moments


def _ndtri(u):
    """Inverse standard normal CDF. `scipy` is blocked in the benchmark sandbox, and
    an Acklam-style rational approximation tops out near 1e-9 relative -- which is
    the quantity being measured here, so it would become the floor. `statistics.
    NormalDist.inv_cdf` is stdlib and double-precision; 400k scalar calls cost ~0.4s.
    """
    nd = NormalDist()
    return np.fromiter(map(nd.inv_cdf, u), dtype=float, count=len(u))

def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    gt = sdde_additive_moments(T, a=1.0, tau=0.25, sigma=0.4, X0=1.0)
    m, v = gt["mean"], gt["variance"]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(num_paths)
    uu = (idx + rng.random(num_paths)) / num_paths
    x = m + np.sqrt(v) * _ndtri(uu)
    return {"terminal_paths": x, "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1)),
            "num_paths": num_paths, "dt": dt, "T": T}
'''


def study(pid, src, k):
    tmp = tempfile.mkdtemp(prefix=f"floorvr_{pid}_")
    open(os.path.join(tmp, "solver.py"), "w").write(src)
    st = V.sde_seed_study(PROBS[pid], tmp, k=k, timeout_s=1800,
                          mem_mb=8192, reference=False)
    if st.get("status") not in ("ok", "partial"):
        print(f"[{pid}] status={st.get('status')} {st.get('reason')} "
              f"{str(st.get('failures'))[:600]}", flush=True)
        return None
    print(f"[{pid}-VR] floor median={st['median_frac_tol']:.6g} "
          f"p10={st['p10_frac_tol']:.6g} p90={st['p90_frac_tol']:.6g} "
          f"spread={st['spread_p90_p10']:.2f}x pass={st['passed_fraction']:.0%} "
          f"mean_rel={st['median_mean_rel_err']:.6g} "
          f"var_rel={st['median_variance_rel_err']:.6g}", flush=True)
    return st


if __name__ == "__main__":
    k = int(os.environ.get("VR_K", V.SEED_STUDY_K))
    want = [a for a in sys.argv[1:] if a in ("C1", "C2")] or ["C1", "C2"]
    t0, out = time.time(), {}
    for pid, src in (("C1", C1_VR), ("C2", C2_VR)):
        if pid in want:
            out[pid] = study(pid, src, k)
    print(f"done in {(time.time()-t0)/60:.1f} min")
    if k == V.SEED_STUDY_K:
        json.dump({k2: v for k2, v in out.items() if v},
                  open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "floors_c_vr.json"), "w"), indent=1)
