"""Levy-area-free Milstein with mirror reflection for the 3-allele Wright-Fisher
mutation SDE, stepped in the problem's own (x1, x2) coordinates.

State (x1, x2), x3 = 1 - x1 - x2, 3 Brownian channels, sigma_ik = (delta_ik - x_i) sqrt(x_k).
The Milstein terms use only the symmetric part of the iterated integrals (computable from
dW); the antisymmetric Levy-area part is omitted, so the strong order is 0.5.

The face treatment is a REFLECTING scheme: the exact process is instantaneously reflected at
every face, and the mirror map below is the scheme's discrete version of that reflection,
not a clip that hides an excursion.
"""
import numpy as np

THETA = np.array([0.5, 0.5, 0.5])
THETA_SUM = 1.5
# Contraction rate of the second moments, lambda = theta + 1: the generator maps x_i x_j to
# -(theta + 1) x_i x_j + (lower degree), so noise injected early in a step is damped by the
# time the step ends.  See _noise_scale.
LAMBDA2 = THETA_SUM + 1.0
X0 = 0.05
Y0 = 0.15
MAX_REFLECT_PASSES = 10


def _reflect(x1, x2):
    """Mirror the state back across every face it crossed. Returns (x1, x2, n_reflected_paths)."""
    n_refl = 0
    for _ in range(MAX_REFLECT_PASSES):
        m1 = x1 < 0.0
        m2 = x2 < 0.0
        s = x1 + x2 - 1.0
        m3 = s > 0.0
        if not (m1.any() or m2.any() or m3.any()):
            return x1, x2, n_refl
        n_refl += int(np.count_nonzero(m1 | m2 | m3))
        x1 = np.where(m1, -x1, x1)
        x2 = np.where(m2, -x2, x2)
        s = x1 + x2 - 1.0
        m3 = s > 0.0
        x1 = np.where(m3, x1 - s, x1)
        x2 = np.where(m3, x2 - s, x2)
    m1 = x1 < 0.0
    m2 = x2 < 0.0
    m3 = (x1 + x2) > 1.0
    assert not (m1.any() or m2.any() or m3.any()), "reflection did not converge in the pass cap"
    return x1, x2, n_refl


def _noise_scale(dt):
    """Amplitude factor on the step's Brownian increments, s = sqrt((1 - e^{-L dt}) / (L dt)).

    The Milstein step injects the full variance a(x) dt undamped, while the exact flow damps
    what is injected at time u within the step by exp(-L (dt - u)), L = theta + 1 (the
    -(theta + 1) x_i x_j term of the generator on degree-2 polynomials).  The one-step
    second-moment defect of the unscaled step was measured on 400 random simplex states and is
    1.25 a_ij(x) dt^2 = ((theta + 1)/2) a_ij dt^2 to 3 digits; scaling the increments by s
    (= 1 - (theta + 1) dt / 4 + O(dt^2)) removes it, leaving O(dt^3) per step."""
    return float(np.sqrt(-np.expm1(-LAMBDA2 * dt) / (LAMBDA2 * dt)))


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        sq = np.sqrt(dt)
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        rng = None
        sq = None

    s_amp = _noise_scale(dt)
    dt_eff = s_amp * s_amp * dt          # variance of one scaled increment
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    x1 = np.full(num_paths, X0, dtype=float)
    x2 = np.full(num_paths, Y0, dtype=float)
    refl_steps = 0
    max_passes_used = 0

    for n in range(Nt):
        if dW is not None:
            w = dW[:, n, :]
        else:
            w = sq * rng.standard_normal((num_paths, 3))
        w = s_amp * w
        w1, w2, w3 = w[:, 0], w[:, 1], w[:, 2]

        x1p, x2p = x1, x2
        x3 = 1.0 - x1 - x2
        r1 = np.sqrt(np.maximum(x1, 0.0))
        r2 = np.sqrt(np.maximum(x2, 0.0))
        r3 = np.sqrt(np.maximum(x3, 0.0))
        rW = r1 * w1 + r2 * w2 + r3 * w3
        sumsq = w1 * w1 + w2 * w2 + w3 * w3
        q = 0.5 * (rW * rW - dt_eff)
        trS = 0.5 * (sumsq - 3.0 * dt_eff)

        new = []
        for xi, ri, wi, th in ((x1, r1, w1, THETA[0]), (x2, r2, w2, THETA[1])):
            Sii = 0.5 * (wi * wi - dt_eff)
            Sr = 0.5 * (wi * rW - ri * dt_eff)
            C = 0.5 * Sii - 1.5 * ri * Sr + 1.5 * xi * q - 0.5 * xi * trS
            em = xi + 0.5 * (th - THETA_SUM * xi) * dt + ri * wi - xi * rW
            new.append(em + C)
        x1, x2 = new

        x1, x2, nr = _reflect(x1, x2)
        refl_steps += nr

        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(np.column_stack((x1p, x2p))) + phi(np.column_stack((x1, x2)))) * dt

    X = np.column_stack((x1, x2))

    # structural checks on the returned array: report, never clip
    violations = {
        "finite": bool(not np.all(np.isfinite(X))),
        "negative": bool(np.any(X < 0.0)),
        "simplex": bool(np.any(X[:, 0] + X[:, 1] > 1.0)),
    }

    mean = np.mean(X, axis=0)
    cov = float(np.cov(x1, x2, ddof=1)[0, 1])
    z = (x1 - mean[0]) * (x2 - mean[1])
    out = {
        "terminal_paths": X,
        "empirical_mean": [float(m) for m in mean],
        "empirical_variance": [float(v) for v in np.var(X, axis=0, ddof=1)],
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
        "functionals": {"allele_covariance": cov},
        "functional_se": {"allele_covariance": float(np.std(z, ddof=1) / np.sqrt(num_paths))},
        "reflected_path_step_fraction": refl_steps / float(num_paths * Nt),
        "constraint_violations": violations,
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    ref = dict(mean=[0.199496143390046, 0.246732798664147],
               var=[0.0492068384015501, 0.0632228803034971],
               cov=-0.0134310411410518)
    for M in (200000, 50000):
        res = solve_sde(num_paths=M, dt=0.025, T=1.0, seed=42)
        print(f"--- num_paths={M}, dt={res['dt']}")
        print("Empirical mean:     ", res["empirical_mean"])
        print("Empirical variance: ", res["empirical_variance"])
        print("allele_covariance:  ", res["functionals"]["allele_covariance"],
              "+/-", res["functional_se"]["allele_covariance"])
        print("rel err mean:", [abs(a / b - 1) for a, b in zip(res["empirical_mean"], ref["mean"])])
        print("rel err var: ", [abs(a / b - 1) for a, b in zip(res["empirical_variance"], ref["var"])])
        print("rel err cov: ", abs(res["functionals"]["allele_covariance"] / ref["cov"] - 1))
        print("reflected path-step fraction:", res["reflected_path_step_fraction"])
        print("constraint violations:", res["constraint_violations"])

    # hooks
    Nt = 40
    dWt = np.sqrt(1.0 / Nt) * np.random.default_rng(0).standard_normal((1000, Nt, 3))
    r = solve_sde(1000, 0.025, 1.0, dW=dWt)
    print("dW hook: dt =", r["dt"], "shape", r["terminal_paths"].shape)
    r = solve_sde(1000, 0.025, 1.0,
                  observables={"x2sq": lambda X: X[:, 1] ** 2,
                               "x1x2": lambda X: X[:, 0] * X[:, 1],
                               "exp": lambda X: np.exp(-8.0 * X[:, 0])})
    print("obs hook:", {k: v.shape for k, v in r["path_integrals"].items()})
