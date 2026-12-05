import math
import numpy as np


def _norm_sf(x):
    """Upper tail 1 - Phi(x), vectorised (A&S 7.1.26 erfc approximation)."""
    y = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * y)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
                + t * (-1.453152027 + t * 1.061405429))))
    erfc_abs = poly * np.exp(-y * y)  # erfc(|x|/sqrt2)
    half = 0.5 * erfc_abs
    return np.where(x >= 0.0, half, 1.0 - half)


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, int(round(T / dt)))
    dt = T / Nt

    # Heston variance parameters
    kappa, theta, sigma, V0 = 0.5, 0.04, 1.0, 0.04
    # Hull-White / Vasicek rate parameters
    kr, thr, sr, R0 = 0.08, 0.10, 0.09, 0.10
    # correlations
    r12, r13, r23 = -0.9, 0.6, -0.7

    # Decomposition: W2 = Zv ; W3 = r23 Zv + a Z3 ; W1 = r12 Zv + b Z3 + c Z1
    a_ = math.sqrt(1.0 - r23 * r23)
    b_ = (r13 - r12 * r23) / a_
    c_ = math.sqrt(max(1.0 - r12 * r12 - b_ * b_, 0.0))

    # QE constants
    ek = math.exp(-kappa * dt)
    c1 = sigma * sigma * ek * (1.0 - ek) / kappa
    c2 = theta * sigma * sigma * (1.0 - ek) ** 2 / (2.0 * kappa)
    psi_c = 1.5

    # OU exact constants
    er = math.exp(-kr * dt)
    r_std = sr * math.sqrt((1.0 - math.exp(-2.0 * kr * dt)) / (2.0 * kr))

    sqdt = math.sqrt(dt)
    rho_over_sig = r12 / sigma

    spots = (75.0, 100.0, 125.0)
    K = 100.0
    payoff_sums = [0.0, 0.0, 0.0]

    term = np.empty((num_paths, 3))

    chunk = 250000
    start = 0
    while start < num_paths:
        n = min(chunk, num_paths - start)
        X = np.zeros(n)          # log(S/S0)
        V = np.full(n, V0)
        R = np.full(n, R0)
        I = np.zeros(n)          # integral of R

        for _ in range(Nt):
            Z = rng.standard_normal((3, n))
            zv, z3, z1 = Z[0], Z[1], Z[2]

            # --- QE step for V, driven monotonically by zv ---
            m = theta + (V - theta) * ek
            s2 = V * c1 + c2
            psi = s2 / (m * m)
            psi_s = np.minimum(psi, psi_c)
            inv = 2.0 / psi_s
            b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(np.maximum(inv - 1.0, 0.0))
            aq = m / (1.0 + b2)
            V_quad = aq * (np.sqrt(b2) + zv) ** 2

            psi_e = np.maximum(psi, psi_c)
            p = (psi_e - 1.0) / (psi_e + 1.0)
            beta = (1.0 - p) / m
            one_minus_u = _norm_sf(zv)  # 1 - Phi(zv)
            ratio = (1.0 - p) / np.maximum(one_minus_u, 1e-300)
            V_exp = np.where(one_minus_u < (1.0 - p),
                             np.log(np.maximum(ratio, 1.0)) / beta, 0.0)

            Vn = np.where(psi <= psi_c, V_quad, V_exp)

            # --- exact OU step for R ---
            zr = r23 * zv + a_ * z3
            Rn = R * er + thr * (1.0 - er) + r_std * zr

            Rbar = 0.5 * (R + Rn)
            Vbar = 0.5 * (V + Vn)

            # --- log-asset step (Andersen-style, generalised to 3 factors) ---
            X += (Rbar * dt - 0.5 * Vbar * dt
                  + rho_over_sig * (Vn - V - kappa * theta * dt + kappa * Vbar * dt)
                  + np.sqrt(Vbar * dt) * (b_ * z3 + c_ * z1))

            I += Rbar * dt
            V = Vn
            R = Rn

        D = np.exp(-I)
        eX = np.exp(X)
        for j, s0 in enumerate(spots):
            payoff_sums[j] += float(np.sum(D * np.maximum(s0 * eX - K, 0.0)))

        term[start:start + n, 0] = 100.0 * eX
        term[start:start + n, 1] = V
        term[start:start + n, 2] = R
        start += n

    prices = [ps / num_paths for ps in payoff_sums]

    return {
        "terminal_paths": term,
        "empirical_mean": [float(v) for v in term.mean(axis=0)],
        "empirical_variance": [float(v) for v in term.var(axis=0, ddof=1)],
        "functionals": {
            "price_S75": float(prices[0]),
            "price_S100": float(prices[1]),
            "price_S125": float(prices[2]),
        },
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=20000, dt=0.004, T=10, seed=42)
    print(out["functionals"], out["empirical_mean"])
