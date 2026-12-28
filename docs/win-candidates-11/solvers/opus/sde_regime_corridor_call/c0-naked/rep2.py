import math

import numpy as np


SIG_HI = 0.46
SIG_LO = 0.14
R_HI = 1.6
R_LO = 2.4
MU = 0.03
A_SHOCK = 0.08
K_STRIKE = 1.25
C_LO = 0.50
C_HI = 0.70


_erf_vec = np.frompyfunc(math.erf, 1, 1)


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()
    return 0.5 * (1.0 + _erf_vec(x / math.sqrt(2.0)).astype(float))


def _simulate_occupation(rng, n, T):
    """Exact simulation of the high-regime occupation time on [0, T],
    chain starting in the high state."""
    t = np.zeros(n)
    tau = np.zeros(n)
    state_hi = np.ones(n, dtype=bool)
    active = np.ones(n, dtype=bool)
    idx = np.arange(n)
    while idx.size > 0:
        st = state_hi[idx]
        rates = np.where(st, R_HI, R_LO)
        hold = rng.exponential(1.0, size=idx.size) / rates
        tt = t[idx]
        dur = np.minimum(hold, T - tt)
        tau[idx] += np.where(st, dur, 0.0)
        tt = tt + hold
        t[idx] = tt
        state_hi[idx] = ~st
        still = tt < T
        active[idx] = still
        idx = idx[still]
    return tau


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt  # exact-in-law scheme: the chain and the log-price are sampled exactly

    n = int(num_paths)

    # Exact occupation time of the high regime
    tau = _simulate_occupation(rng, n, T)

    # Integrated variance given the chain path (depends only on Tau)
    V = SIG_HI ** 2 * tau + SIG_LO ** 2 * (T - tau)

    # Terminal idiosyncratic shock, normalised to mean one
    U = rng.random(n)
    m_shock = (math.exp(A_SHOCK) - 1.0) / A_SHOCK
    shock = np.exp(A_SHOCK * U) / m_shock

    # Exact log-normal terminal price given the chain
    Z = rng.standard_normal(n)
    X_pre = np.exp(MU * T - 0.5 * V + np.sqrt(V) * Z)
    X = X_pre * shock

    terminal = np.column_stack([X, tau])

    # Hinge: condition on (Tau, U) and integrate the Brownian part in closed form
    in_corr = (tau >= C_LO) & (tau <= C_HI)
    vals = np.zeros(n)
    if np.any(in_corr):
        Vc = V[in_corr]
        Fc = math.exp(MU * T) * shock[in_corr]
        sV = np.sqrt(Vc)
        d1 = (np.log(Fc / K_STRIKE) + 0.5 * Vc) / sV
        d2 = d1 - sV
        vals[in_corr] = Fc * _norm_cdf(d1) - K_STRIKE * _norm_cdf(d2)
    hinge = float(np.mean(vals))

    emp_mean = [float(np.mean(terminal[:, j])) for j in range(2)]
    emp_var = [float(np.var(terminal[:, j], ddof=1)) for j in range(2)]

    return {
        "terminal_paths": terminal,
        "empirical_mean": emp_mean,
        "empirical_variance": emp_var,
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=1000000, dt=0.01, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
    out2 = solve_sde(num_paths=250000, dt=0.01, T=1, seed=42)
    print(out2["empirical_mean"], out2["empirical_variance"], out2["functionals"])
