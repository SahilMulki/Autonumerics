import math

import numpy as np


MU = 0.03
LAM = 0.80
K_STRIKE = 2.1
A0 = 0.05
X0 = 1.0
QUARTER_EDGES = (0.0, 0.25, 0.5, 0.75)


_erfc_vec = np.frompyfunc(math.erfc, 1, 1)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * _erfc_vec(-x / math.sqrt(2.0)).astype(float)


def _quarter_bounds(T):
    # quarter k covers [edge_k, edge_{k+1}); the last quarter runs to the horizon end
    ends = [0.25, 0.5, 0.75, max(1.0, float(T))]
    return list(zip(QUARTER_EDGES, ends))


def _overlap_matrix(t_lo, t_hi, T):
    # overlap length of each interval [t_lo, t_hi] with each of the four quarters
    bounds = _quarter_bounds(T)
    M = np.zeros((len(t_lo), 4))
    for k, (a, b) in enumerate(bounds):
        M[:, k] = np.clip(np.minimum(t_hi, b) - np.maximum(t_lo, a), 0.0, None)
    return M


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    Nt = max(1, round(T / dt))
    dt = T / Nt
    T = float(T)
    rng = np.random.default_rng(seed)

    # --- volatility draws: inverse CDF of F(theta) = 1 - (1 - theta^2)^5 ---
    U = rng.random((num_paths, 4))
    theta = np.sqrt(np.clip(1.0 - U ** 0.2, 0.0, 1.0))
    sig = 0.10 + 0.50 * theta
    sig2 = sig * sig

    # --- jumps: Poisson count, Beta(2,5)-scaled log-jump sizes ---
    Nj = rng.poisson(LAM * T, size=num_paths)
    tot = int(Nj.sum())
    if tot > 0:
        B = rng.beta(2.0, 5.0, size=tot)
        J = 0.15 + 0.65 * B
        idx = np.repeat(np.arange(num_paths), Nj)
        SJ = np.bincount(idx, weights=J, minlength=num_paths)
    else:
        SJ = np.zeros(num_paths)

    # --- exact integrated variances ---
    V_T = sig2 @ _overlap_matrix(np.array([0.0]), np.array([T]), T)[0]
    A = sig2 @ _overlap_matrix(np.array([0.0]), np.array([min(0.5, T)]), T)[0]

    # --- Brownian leg on the dt grid: exact lognormal step with the step's exact
    #     integrated variance (sigma is piecewise constant) ---
    t_grid = np.linspace(0.0, T, Nt + 1)
    step_overlap = _overlap_matrix(t_grid[:-1], t_grid[1:], T)  # (Nt, 4)
    logX = np.full(num_paths, math.log(X0))
    sqdt = math.sqrt(dt)
    for n in range(Nt):
        var_n = sig2 @ step_overlap[n]
        Z = rng.standard_normal(num_paths)
        logX += MU * dt - 0.5 * var_n + np.sqrt(var_n) * Z
    logX += SJ
    X = np.exp(logX)

    terminal = np.column_stack([X, V_T])

    # --- hinge by conditional Monte Carlo: given the volatilities and the jumps,
    #     X(T) is lognormal with forward F = X0 exp(mu T + SJ) and total variance V_T,
    #     so the call payoff integrates to Black-Scholes exactly ---
    F = X0 * np.exp(MU * T + SJ)
    sv = np.sqrt(np.maximum(V_T, 1e-300))
    d1 = (np.log(F / K_STRIKE) + 0.5 * V_T) / sv
    d2 = d1 - sv
    call = F * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)
    call = np.maximum(call, 0.0)
    h = np.exp(-A / A0) * call
    hinge = float(np.mean(h))
    hinge_se = float(np.std(h, ddof=1) / math.sqrt(num_paths))

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))],
        "empirical_variance": [float(np.var(terminal[:, 0], ddof=1)),
                               float(np.var(terminal[:, 1], ddof=1))],
        "functionals": {"hinge": hinge},
        "functional_se": {"hinge": hinge_se},
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.01, T=1, seed=42)
    print("mean:", r["empirical_mean"])
    print("var:", r["empirical_variance"])
    print("hinge:", r["functionals"]["hinge"], "+/-", r["functional_se"]["hinge"])
    r2 = solve_sde(num_paths=100000, dt=0.01, T=1, seed=42)
    print("hinge (100k):", r2["functionals"]["hinge"], "+/-", r2["functional_se"]["hinge"])
