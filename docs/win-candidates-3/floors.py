"""Measure the achievable floor for the candidate entries that already have a
baseline column but no pipeline column: G01-G03 (win-candidates-3) and C2
(win-candidates-2).  $0: refined known-correct solvers, graded through the
harness's own seed study at SEED_STUDY_BASE..+16.

The floor is what a *perfect* scheme scores at the contract's fixed path count,
so it is Monte-Carlo-limited and no solver can go below it.  Headroom =
baseline median / floor is the most the pipeline could ever win by.
"""
import os, sys, tempfile, textwrap, time, json

ROOT = "/Users/sahilmulki/Autonumerics"
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
os.chdir(ROOT)

import problems as P          # noqa: E402
import verify as V            # noqa: E402

PROBS = {p["id"]: p for p in P.PROBLEMS}

# ---- refined solvers: the known-correct scheme with M internal substeps -------
WC3 = {
    "G01": ("L, K, SIGMA, X0 = 50.0, 2.0, 1.0, 0.0",
            "b = -L * (np.exp(x) - K)", "a = L * np.exp(x)"),
    "G02": ("L, K, SIGMA, X0 = 12.5, 2.0, 1.0, 0.0",
            "b = -L * (x ** 3 + x - K)", "a = L * (3.0 * x * x + 1.0)"),
    "G03": ("L, C, EPS, SIGMA, X0 = 10.0, 5.0, 0.2, 0.3, 0.0",
            "b = C - L * x / (EPS + np.abs(x))",
            "a = L * EPS / (EPS + np.abs(x)) ** 2"),
}

TEMPLATE = """\
import numpy as np

{consts}
M = {M}


def _ou(a, h):
    ah = a * h
    safe = np.where(a == 0.0, 1.0, a)
    f1 = np.where(np.abs(ah) < 1e-10, h, (1.0 - np.exp(-ah)) / safe)
    g = np.where(np.abs(ah) < 1e-10, h, (1.0 - np.exp(-2.0 * ah)) / (2.0 * safe))
    return f1, np.sqrt(np.maximum(g, 0.0))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt)); dt = T / Nt
    h = dt / M
    x = np.full(num_paths, X0)
    for _ in range(Nt):
        for _ in range(M):
            z = rng.standard_normal(num_paths)
            {b}
            {a}
            f1, g = _ou(a, h)
            x = x + b * f1 + SIGMA * g * z
    return {{"terminal_paths": x, "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1)),
            "num_paths": num_paths, "dt": dt, "T": T}}
"""

# C2: dS = ... driven by fractional BM, H = 0.7, Young integral, classical chain
# rule => S_T = S0 exp(mu T + sigma B^H_T) exactly, and B^H_T ~ N(0, T^(2H)).
# An exact terminal sampler is therefore available: it is the floor by construction.
C2_SRC = """\
import numpy as np

{consts}


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(num_paths)
    bh = (T ** H) * z                      # B^H_T ~ N(0, T^(2H)), exact
    x = S0 * np.exp(MU * T + SIGMA * bh)   # classical chain rule: no -sigma^2/2
    return {{"terminal_paths": x, "empirical_mean": float(np.mean(x)),
            "empirical_variance": float(np.var(x, ddof=1)),
            "num_paths": num_paths, "dt": dt, "T": T}}
"""


def study(pid, src, k=V.SEED_STUDY_K, label=""):
    problem = PROBS[pid]
    tmp = tempfile.mkdtemp(prefix=f"floor_{pid}_")
    open(os.path.join(tmp, "solver.py"), "w").write(src)
    st = V.sde_seed_study(problem, tmp, k=k, timeout_s=900, mem_mb=8192,
                          reference=False)
    if st.get("status") not in (None, "ok", "partial"):
        print(f"[{pid}{label}] seed study status={st.get('status')} {st.get('reason')}",
              flush=True)
        return None
    print(f"[{pid}{label}] floor median={st['median_frac_tol']:.5f} "
          f"p10={st['p10_frac_tol']:.5f} p90={st['p90_frac_tol']:.5f} "
          f"spread={st['spread_p90_p10']:.2f}x pass={st['passed_fraction']:.0%} "
          f"mean_rel={st['median_mean_rel_err']:.5f} "
          f"var_rel={st['median_variance_rel_err']:.5f}", flush=True)
    return st


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    want = sys.argv[1:] or ["G01", "G02", "G03", "C2"]
    for pid in want:
        if pid in WC3:
            consts, b, a = WC3[pid]
            src = TEMPLATE.format(consts=consts, M=25, b=b, a=a)
            out[pid] = study(pid, src)
        elif pid == "C2":
            desc = PROBS["C2"].get("description", "")
            print("--- C2 description ---")
            print(textwrap.shorten(desc, 1200), flush=True)
    print(f"done in {(time.time()-t0)/60:.1f} min")
    json.dump({k: v for k, v in out.items() if v},
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "floors.json"), "w"), indent=1)
