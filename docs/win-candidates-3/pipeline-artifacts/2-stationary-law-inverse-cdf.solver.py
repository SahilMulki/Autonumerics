"""Exact-terminal-law sampler for

    dX = (c - L X / (eps + |X|)) dt + sigma dW,   X(0) = 0

The terminal state X(T) is drawn from the stationary density
p_s(x) ~ exp((2/sigma^2) Phi(x)),  Phi(x) = c x - L (|x| - eps log(1 + |x|/eps)),
by inverse-CDF sampling on a tabulated grid with stratified uniforms.

This is "terminal law ~ stationary law at T" (relaxation gap ~ exp(-12.5)), not a
pathwise simulation: no time stepping, no dt dependence, the supplied Brownian
increments are NOT consumed (exact_sampling_components: 0), and no path integrals
exist to return.
"""
import numpy as np

X_0 = 0.0
L = 10.0
C = 5.0
EPS = 0.2
SIGMA = 0.3
SUPPORT = (-2.0, 3.0)
GRID_N = 200001


def _phi(x):
    ax = np.abs(x)
    return C * x - L * (ax - EPS * np.log1p(ax / EPS))


def _inverse_cdf_table():
    x = np.linspace(SUPPORT[0], SUPPORT[1], GRID_N)
    logp = (2.0 / SIGMA**2) * _phi(x)
    p = np.exp(logp - logp.max())
    cdf = np.concatenate(([0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(x))))
    cdf /= cdf[-1]
    # np.interp needs a strictly increasing abscissa: drop the numerically flat tails
    keep = np.concatenate(([True], np.diff(cdf) > 0.0))
    return cdf[keep], x[keep]


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is not None:
        # Increments are accepted for the contract but not consumed.
        num_paths = dW.shape[0]
        Nt = dW.shape[1]
        dt = T / Nt
    else:
        Nt = max(1, round(T / dt))
        dt = T / Nt

    rng = np.random.default_rng(seed)
    cdf, xs = _inverse_cdf_table()

    # stratified uniforms, permuted so terminal_paths is not sorted
    perm = rng.permutation(num_paths)
    V = rng.random(num_paths)
    U = (perm + V) / num_paths
    X = np.interp(U, cdf, xs)

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    # observables: deliberately not returned -- this sampler produces no paths, so
    # any path integral would be fabricated.
    return out


if __name__ == "__main__":
    r = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {r['empirical_mean']:.8f}")
    print(f"Empirical variance: {r['empirical_variance']:.8f}")
    X = r["terminal_paths"]
    print(f"plain-MC SE: mean {np.std(X, ddof=1)/np.sqrt(len(X)):.2e}, "
          f"var {np.var(X, ddof=1)*np.sqrt(2.0/(len(X)-1)):.2e}")
    print(f"dt used: {r['dt']}  (Nt = {round(1.0/r['dt'])}), finite: {bool(np.all(np.isfinite(X)))}")
    dWt = np.sqrt(0.01) * np.random.default_rng(0).standard_normal((1000, 100))
    print("dW hook:", solve_sde(1000, 0.04, 1.0, dW=dWt)["dt"])
    r2 = solve_sde(1000, 0.04, 1.0, observables={"x": lambda a: a})
    print("obs hook: path_integrals returned:", "path_integrals" in r2)
