import math
import numpy as np

MU = 0.03
K = 1.15
VSTAR = 0.22
NJ = 64


def _lattice():
    j = np.arange(NJ)
    u = 0.0100 + 0.0055 * j
    w = (2 + (j * j) % 23).astype(float)
    p = w / w.sum()
    return u, p


def _erfc(x):
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
            t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 +
            t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    ans = t * np.exp(-z * z + poly)
    return np.where(x >= 0.0, ans, 2.0 - ans)


def _ncdf(x):
    return 0.5 * _erfc(-x / math.sqrt(2.0))


def _call_given_v(v):
    # E[(X(1)-K)^+ | V(1)=v], X(1) lognormal with log-mean MU - v/2, log-var v
    sv = np.sqrt(v)
    d1 = (MU - math.log(K) + 0.5 * v) / sv
    d2 = d1 - sv
    return math.exp(MU) * _ncdf(d1) - K * _ncdf(d2)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    rng = np.random.default_rng(seed)

    u_grid, p = _lattice()

    # Per-path volatility draws (drawn once before each path starts)
    idx = rng.choice(NJ, size=(num_paths, 4), p=p)
    uu = u_grid[idx]
    unif = rng.random((num_paths, 4))
    theta = np.sqrt(np.maximum(1.0 - (1.0 - unif) ** 0.2, 0.0))
    S = uu + 0.10 * theta  # quarterly variances, shape (num_paths, 4)

    # Exact integrated variance per step: overlap of each step with each quarter
    # (sigma(t) is piecewise constant on [k/4, (k+1)/4) on the unit interval,
    #  quarters scaled to [0, T])
    qe = np.array([0.0, 0.25, 0.5, 0.75, 1.0]) * T
    tn = np.arange(Nt + 1) * dt
    ov = np.zeros((Nt, 4))
    for k in range(4):
        lo = np.maximum(tn[:-1], qe[k])
        hi = np.minimum(tn[1:], qe[k + 1])
        ov[:, k] = np.maximum(hi - lo, 0.0)

    # Step X with the exact lognormal transition over each step (no discretisation
    # error: the coefficient is piecewise constant and drawn up front); carry V.
    logX = np.zeros(num_paths)
    V = np.zeros(num_paths)
    for n in range(Nt):
        dv = S @ ov[n]
        Z = rng.standard_normal(num_paths)
        logX += MU * dt - 0.5 * dv + np.sqrt(dv) * Z
        V += dv
    X = np.exp(logX)

    # ---- Hinge: conditional MC on X given V, plus exact summation over the
    # discrete regime lattice (4-fold convolution); only the theta's are sampled.
    pu = p.copy()
    for _ in range(3):
        pu = np.convolve(pu, p)
    m = np.arange(pu.size)
    Usum = 4 * 0.0100 + 0.0055 * m            # sum of the four regime values
    Tsum = theta.sum(axis=1)                  # sum of the four theta's per path
    scale = ov.sum(axis=0)                    # time spent in each quarter (=T/4)
    qlen = scale[0]

    vals = np.empty(num_paths)
    chunk = 8192
    keep = pu > 0
    Usum_k = Usum[keep]
    pu_k = pu[keep]
    for s in range(0, num_paths, chunk):
        e = min(num_paths, s + chunk)
        Vm = qlen * (Usum_k[None, :] + 0.10 * Tsum[s:e, None])
        trig = Vm >= VSTAR
        c = np.where(trig, _call_given_v(Vm), 0.0)
        vals[s:e] = c @ pu_k
    hinge = float(np.mean(vals))
    hinge_se = float(np.std(vals, ddof=1) / math.sqrt(num_paths))

    paths = np.column_stack([X, V])
    return {
        "terminal_paths": paths,
        "empirical_mean": [float(np.mean(X)), float(np.mean(V))],
        "empirical_variance": [float(np.var(X, ddof=1)), float(np.var(V, ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print(r["empirical_mean"], r["empirical_variance"], r["functionals"], r["functional_se"])
