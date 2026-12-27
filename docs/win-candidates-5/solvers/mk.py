import os, sys
TMPL = r'''
import math
import numpy as np

LAM, K, MODE = {lam!r}, {K!r}, {mode!r}
MU, SIG, LO, SCALE, A_, B_ = 0.03, 0.20, 0.15, 0.65, 2.0, 5.0
_ncdf = np.frompyfunc(lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0)), 1, 1)


def _hinge(shift, T):
    """E[(exp(m0 + shift + sT Z) - K)+] at a fixed jump sum, in closed form."""
    m0, sT = (MU - 0.5 * SIG ** 2) * T, SIG * math.sqrt(T)
    F = np.exp(m0 + np.asarray(shift, dtype=float) + 0.5 * sT ** 2)
    d1 = np.atleast_1d((np.log(F / K) + 0.5 * sT ** 2) / sT)
    out = (F * _ncdf(d1).astype(float) - K * _ncdf(d1 - sT).astype(float))
    return out if np.ndim(shift) else float(out[0])


def _jump_sums(rng, n, L):
    N = rng.poisson(L, n)
    A = np.zeros(n)
    for k in range(1, max(int(N.max()), 1) + 1):
        i = np.nonzero(N >= k)[0]
        A[i] += LO + SCALE * rng.beta(A_, B_, i.size)
    return A


def solve_sde(num_paths, dt, T, seed=42):
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt
    L = LAM * T
    A = _jump_sums(rng, num_paths, L)
    Z = rng.standard_normal(num_paths)
    X = np.exp((MU - 0.5 * SIG ** 2) * T + SIG * math.sqrt(T) * Z + A)
    if MODE == "naive":
        hinge = float(np.maximum(X - K, 0.0).mean())
    else:
        w = [math.exp(-L) * L ** n / math.factorial(n) for n in range(40)]
        nz = [n for n in range(1, 40) if w[n] > 1e-16]
        if MODE == "enum_equal":
            frac = {{n: 1.0 / len(nz) for n in nz}}
        else:
            pilot = {{}}
            for n in nz:
                s = LO * n + SCALE * rng.beta(A_, B_, (2000, n)).sum(axis=1)
                f = _hinge(s, T)
                pilot[n] = w[n] * float(f.std(ddof=1))
            tot = sum(pilot.values()) or 1.0
            frac = {{n: max(pilot[n] / tot, 1e-4) for n in nz}}
            z = sum(frac.values())
            frac = {{n: v / z for n, v in frac.items()}}
        hinge = w[0] * _hinge(0.0, T)
        for n in nz:
            per = max(int(num_paths * frac[n]), 200)
            s = LO * n + SCALE * rng.beta(A_, B_, (per, n)).sum(axis=1)
            hinge += w[n] * float(np.mean(_hinge(s, T)))
    return {{"terminal_paths": np.column_stack([X, A]),
            "empirical_mean": [float(X.mean()), float(A.mean())],
            "empirical_variance": [float(X.var(ddof=1)), float(A.var(ddof=1))],
            "functionals": {{"hinge": hinge}}}}
'''
root = sys.argv[1]
for slug, lam, K in (("sde_jump_series_moderate", 0.30, 2.2),
                     ("sde_jump_series_common", 1.50, 2.2),
                     ("sde_jump_series_subfloor", 0.30, 16.0)):
    for mode in ("naive", "enum_equal", "enum_opt"):
        d = os.path.join(root, slug, mode)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "solver.py"), "w") as fh:
            fh.write(TMPL.format(lam=lam, K=K, mode=mode))
print("wrote 9 solvers")
