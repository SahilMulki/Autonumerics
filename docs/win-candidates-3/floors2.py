"""Floors for C1 and C2 (win-candidates-2), same metric and same 16 seeds.

C2: the exact law is available as a *path* law -- B^H on a fine grid by Cholesky of
its own covariance -- so this sampler has no discretisation error at all and its
residual is pure Monte-Carlo noise at the contract's 400k paths. It also produces
the `avg` functional the entry grades, which a terminal-only sampler cannot.

C1: the delay equation is linear with additive noise, so X_T is Gaussian and the
entry's own `sdde_additive_moments` gives its mean and variance in closed form.
A sampler drawing from that Gaussian is unbiased by construction, which is the
definition of the floor: what is left is the sampling noise no solver can remove.
"""
import os, sys, tempfile, time, json

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)
import problems as P   # noqa: E402
import verify as V     # noqa: E402

PROBS = {p["id"]: p for p in P.PROBLEMS}

C2_SRC = '''\
import numpy as np

H, MU, SIGMA, S0 = 0.7, 0.05, 0.6, 1.0
NGRID = 100


def _fbm_chol(t):
    s = t[:, None]; u = t[None, :]
    cov = 0.5 * (s ** (2 * H) + u ** (2 * H) - np.abs(u - s) ** (2 * H))
    cov = cov + 1e-14 * np.eye(len(t))
    return np.linalg.cholesky(cov)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, T, NGRID + 1)
    Lc = _fbm_chol(t[1:])                     # t=0 is identically 0
    term = np.empty(num_paths)
    avg = np.empty(num_paths)
    block = 50000
    for i in range(0, num_paths, block):
        n = min(block, num_paths - i)
        z = rng.standard_normal((n, NGRID))
        bh = z @ Lc.T
        s = S0 * np.exp(MU * t[1:][None, :] + SIGMA * bh)
        s = np.concatenate([np.full((n, 1), S0), s], axis=1)
        term[i:i + n] = s[:, -1]
        avg[i:i + n] = np.trapezoid(s, t, axis=1) / T
    return {"terminal_paths": term,
            "empirical_mean": float(np.mean(term)),
            "empirical_variance": float(np.var(term, ddof=1)),
            "functionals": {"avg": float(np.mean(avg))},
            "num_paths": num_paths, "dt": dt, "T": T}
'''

C1_SRC = '''\
import numpy as np
import sys
sys.path.insert(0, "/Users/sahilmulki/Autonumerics/benchmark")
from wincand import sdde_additive_moments


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    gt = sdde_additive_moments(T, a=1.0, tau=0.25, sigma=0.4, X0=1.0)
    m, v = gt["mean"], gt["variance"]
    rng = np.random.default_rng(seed)
    x = m + np.sqrt(v) * rng.standard_normal(num_paths)
    return {"terminal_paths": x, "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1)),
            "num_paths": num_paths, "dt": dt, "T": T}
'''


def study(pid, src):
    tmp = tempfile.mkdtemp(prefix=f"floor_{pid}_")
    open(os.path.join(tmp, "solver.py"), "w").write(src)
    st = V.sde_seed_study(PROBS[pid], tmp, k=V.SEED_STUDY_K, timeout_s=1800,
                          mem_mb=8192, reference=False)
    if st.get("status") not in ("ok", "partial"):
        print(f"[{pid}] status={st.get('status')} {st.get('reason')} "
              f"{str(st.get('failures'))[:400]}", flush=True)
        return None
    print(f"[{pid}] floor median={st['median_frac_tol']:.5f} "
          f"p10={st['p10_frac_tol']:.5f} p90={st['p90_frac_tol']:.5f} "
          f"spread={st['spread_p90_p10']:.2f}x pass={st['passed_fraction']:.0%} "
          f"mean_rel={st['median_mean_rel_err']:.5f} "
          f"var_rel={st['median_variance_rel_err']:.5f}", flush=True)
    return st


if __name__ == "__main__":
    t0, out = time.time(), {}
    for pid, src in (("C1", C1_SRC), ("C2", C2_SRC)):
        if not sys.argv[1:] or pid in sys.argv[1:]:
            out[pid] = study(pid, src)
    print(f"done in {(time.time()-t0)/60:.1f} min")
    json.dump({k: v for k, v in out.items() if v},
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "floors_c.json"), "w"), indent=1)
