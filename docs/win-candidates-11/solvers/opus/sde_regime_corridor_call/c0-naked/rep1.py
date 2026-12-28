import numpy as np


def _erf(x):
    # Abramowitz & Stegun 7.1.26, |error| < 1.5e-7
    x = np.asarray(x, dtype=float)
    s = np.sign(x)
    ax = np.abs(x)
    p = 0.3275911
    a1, a2, a3, a4, a5 = (0.254829592, -0.284496736, 1.421413741,
                          -1.453152027, 1.061405429)
    t = 1.0 / (1.0 + p * ax)
    poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t
    return s * (1.0 - poly * np.exp(-ax * ax))


def _ncdf(x):
    return 0.5 * (1.0 + _erf(np.asarray(x, dtype=float) / np.sqrt(2.0)))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    T = float(T)
    Nt = max(1, round(T / dt))
    dt = T / Nt  # chain and price are simulated exactly; dt kept per contract

    mu = 0.03
    s_hi, s_lo = 0.46, 0.14
    r_hi, r_lo = 1.6, 2.4
    a = 0.08
    K = 1.25
    c_lo, c_hi = 0.50, 0.70
    n = int(num_paths)

    # --- Exact simulation of the two-state chain and its occupation time ---
    t = np.zeros(n)
    state = np.ones(n, dtype=bool)  # True = high regime
    tau = np.zeros(n)
    active = np.arange(n)
    while active.size > 0:
        st = state[active]
        rates = np.where(st, r_hi, r_lo)
        hold = rng.exponential(1.0, size=active.size) / rates
        remaining = T - t[active]
        h = np.minimum(hold, remaining)
        tau[active] += np.where(st, h, 0.0)
        t[active] += h
        state[active] = ~st
        still = hold < remaining
        active = active[still]

    # --- Integrated variance and exact lognormal terminal value ---
    V = s_hi ** 2 * tau + s_lo ** 2 * (T - tau)
    sqV = np.sqrt(V)
    Z = rng.standard_normal(n)
    U = rng.random(n)
    cnorm = np.expm1(a) / a  # E[exp(aU)]
    X_pre = np.exp(mu * T - 0.5 * V + sqV * Z)
    X = X_pre * np.exp(a * U) / cnorm

    terminal = np.column_stack([X, tau])

    # --- Hinge: conditional (Black-Scholes) expectation given tau,
    #     with the uniform shock integrated by Gauss-Legendre ---
    in_corr = (tau >= c_lo) & (tau <= c_hi)
    contrib = np.zeros(n)
    if np.any(in_corr):
        Vc = V[in_corr]
        sqVc = np.sqrt(Vc)
        xg, wg = np.polynomial.legendre.leggauss(12)
        ug = 0.5 * (xg + 1.0)
        wu = 0.5 * wg
        val = np.zeros(Vc.size)
        for uk, wk in zip(ug, wu):
            F = np.exp(mu * T) * np.exp(a * uk) / cnorm
            d1 = (np.log(F / K) + 0.5 * Vc) / sqVc
            d2 = d1 - sqVc
            val += wk * (F * _ncdf(d1) - K * _ncdf(d2))
        contrib[in_corr] = val
    hinge = float(np.mean(contrib))

    emp_mean = [float(np.mean(terminal[:, 0])), float(np.mean(terminal[:, 1]))]
    emp_var = [float(np.var(terminal[:, 0], ddof=1)),
               float(np.var(terminal[:, 1], ddof=1))]

    return {
        "terminal_paths": terminal,
        "empirical_mean": emp_mean,
        "empirical_variance": emp_var,
        "functionals": {"hinge": hinge},
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=1000000, dt=0.01, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"], out["functionals"])
