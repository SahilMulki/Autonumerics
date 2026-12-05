"""Geometric-average Asian call on GBM: Ito-Taylor 1.5 stepping in S, trapezoidal
average of ln S, antithetic pairs when the solver draws its own noise.

    dS = r S dt + sigma S dW,  S(0) = 100,  T = 1
    A  = exp((1/T) int_0^T ln S dt),  payoff (A - K)^+
"""
import numpy as np

X_0 = 100.0
R = 0.05
SIGMA = 0.2
K = 100.0


def _se_mean(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    antithetic = dW is None
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        half = (num_paths + 1) // 2                      # one extra row when odd
        Z = rng.standard_normal((half, Nt))              # single block, path-major
        dW = np.sqrt(dt) * np.concatenate([Z, -Z], axis=0)[:num_paths]
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    r, sig = R, SIGMA
    # Ito-Taylor 1.5 coefficients for linear f = r S, g = sigma S (all multiple
    # integrals reduce to dW, dt); the dt-only part of the bracket is constant.
    c_dt = 1.0 + r * dt + 0.5 * (r * dt) ** 2 - 0.5 * sig ** 2 * dt
    c_cross = r * sig * dt - 0.5 * sig ** 3 * dt      # multiplies dW

    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    S = np.full(num_paths, X_0, dtype=float)
    lnS = np.log(S)
    ln_sum = 0.5 * lnS                                # trapezoid on ln S
    for n in range(Nt):
        S_prev = S
        w = dW[:, n]
        w2 = w * w
        S = S_prev * (c_dt + (sig + c_cross) * w
                      + 0.5 * sig ** 2 * w2
                      + (sig ** 3 / 6.0) * w2 * w)
        lnS = np.log(S)
        ln_sum = ln_sum + (lnS if n < Nt - 1 else 0.5 * lnS)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(S_prev) + phi(S)) * dt

    A = np.exp(ln_sum / Nt)
    payoff = np.exp(-r * T) * np.maximum(A - K, 0.0)
    price = float(np.mean(payoff))
    varA = float(np.var(A, ddof=1))

    # Standard errors. Antithetic: build them from complete pair means.
    psi = (A - np.mean(A)) ** 2 - varA                # influence function of Var[A]
    if antithetic:
        h = (num_paths + 1) // 2
        m = num_paths - h                             # number of complete pairs
        pay_u = 0.5 * (payoff[:m] + payoff[h:h + m])
        psi_u = 0.5 * (psi[:m] + psi[h:h + m])
        se_price = _se_mean(pay_u)
        se_var = _se_mean(psi_u)
    else:
        se_price = _se_mean(payoff)
        se_var = _se_mean(psi)

    out = {
        "terminal_paths": S,
        "empirical_mean": float(np.mean(S)),
        "empirical_variance": float(np.var(S, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"call_price": price, "geo_average_variance": varA},
        "functional_se": {"call_price": se_price, "geo_average_variance": se_var},
    }
    if obs:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    for M in (400000, 100000):
        res = solve_sde(num_paths=M, dt=0.04, T=1.0, seed=42)
        print(f"M={M}  mean S_T = {res['empirical_mean']:.6f}  "
              f"var S_T = {res['empirical_variance']:.6f}")
        print(f"   call_price = {res['functionals']['call_price']:.6f} "
              f"+/- {res['functional_se']['call_price']:.6f}   "
              f"geo_average_variance = {res['functionals']['geo_average_variance']:.5f} "
              f"+/- {res['functional_se']['geo_average_variance']:.5f}")
    # hooks
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    r2 = solve_sde(1000, 0.04, 1.0, dW=dW)
    print("dW hook: dt =", r2["dt"], " price =", r2["functionals"]["call_price"])
    r3 = solve_sde(1000, 0.04, 1.0, observables={"x": lambda a: a})
    print("obs hook:", r3["path_integrals"]["x"].shape)
    print("reference (Kemna-Vorst, docs only): price 5.546819, Var[A] 140.1705; "
          "E[S_T] = %.4f, Var[S_T] = %.4f" % (100*np.exp(.05),
          1e4*np.exp(.1)*(np.exp(.04)-1)))
