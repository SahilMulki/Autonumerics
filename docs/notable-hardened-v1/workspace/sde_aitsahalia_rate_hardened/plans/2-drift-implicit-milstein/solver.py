"""Drift-trapezoidal-implicit, weak-order-2 Taylor/Milstein scheme for the
Ait-Sahalia short-rate SDE.

    dX = (a_m1/X - a_0 + a_1*X - a_2*X**2) dt + sigma*X**1.5 dW,   X(0) = 1

Step (theta = 1/2 in the drift; everything else explicit at X_n):

    R       = X_n + 0.5*dt*f(X_n) + g dW + 0.5 g g' (dW^2 - dt)
              + 0.5 (f g' + 0.5 g^2 g'') dW dt
    X_{n+1} = unique root X > 0 of  H(X) = X - 0.5*dt*f(X) - R = 0

The last term of R is the weak-order-2 Taylor term (f g' + g^2 g''/2)(dW dt - dZ)
with dZ replaced by its weak-sense value dW dt / 2.  The trapezoidal drift supplies
the remaining order-2 terms (f f'/2 + g^2 f''/4) dt^2 + f' g dZ in expectation.

H is increasing (H' = 1 - 0.5 dt f' >= 1 at these parameters) and runs from -inf at
0+ to +inf, so the positive root exists and is unique for every real R.  The root is
found by safeguarded Newton (bisection on any iterate leaving the bracket).  There
is no clipping anywhere.
"""
import numpy as np

X_0 = 1.0
A_M1 = 2.0
A_0 = 3.0
A_1 = 4.0
A_2 = 7.0
SIGMA = 1.4142135623730951
THETA = 0.5   # trapezoidal drift


def _f(x):
    return A_M1 / x - A_0 + A_1 * x - A_2 * x * x


def _fp(x):
    return -A_M1 / (x * x) + A_1 - 2.0 * A_2 * x


def _implicit_root(R, x_prev, dt, rtol=1e-13, max_iter=200):
    """Vectorised safeguarded Newton for the positive root of H(x)=x-dt*f(x)-R."""
    x = np.maximum(np.maximum(R, x_prev), 1e-3)
    lo = np.zeros_like(x)
    hi = np.full_like(x, np.inf)
    active = np.ones(x.shape, dtype=bool)
    for _ in range(max_iter):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            return x
        xa = x[idx]
        H = xa - dt * _f(xa) - R[idx]
        Hp = 1.0 - dt * _fp(xa)
        loa, hia = lo[idx], hi[idx]
        pos = H > 0.0
        hia = np.where(pos, np.minimum(hia, xa), hia)
        loa = np.where(pos, loa, np.maximum(loa, xa))
        xn = xa - H / Hp
        bad = (~np.isfinite(xn)) | (xn <= loa) | (xn >= hia)
        if np.any(bad):
            fin = np.isfinite(hia)
            xn = np.where(bad & fin, 0.5 * (loa + hia), xn)
            # no finite upper bracket and Newton left it: double from lo
            xn = np.where(bad & ~fin, np.maximum(2.0 * loa, 1e-3), xn)
        done = np.abs(xn - xa) <= rtol * np.abs(xn)
        x[idx] = xn
        lo[idx] = loa
        hi[idx] = hia
        active[idx[done]] = False
    if active.any():
        raise RuntimeError(
            f"implicit root solve did not converge on {int(active.sum())} paths")
    return x


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42,
              dW: np.ndarray | None = None,
              observables: dict | None = None) -> dict:
    if dW is None:
        Nt = max(1, round(T / dt))
        dt = T / Nt
        rng = np.random.default_rng(seed)
        dW = np.sqrt(dt) * rng.standard_normal((num_paths, Nt))
    else:
        Nt = dW.shape[1]
        dt = T / Nt
        num_paths = dW.shape[0]

    X = np.full(num_paths, X_0, dtype=float)
    obs = observables or {}
    acc = {k: np.zeros(num_paths) for k in obs}

    for n in range(Nt):
        X_prev = X
        dw = dW[:, n]
        # explicit part, all at X_n.
        f = _f(X_prev)
        g = SIGMA * X_prev ** 1.5
        gp = 1.5 * SIGMA * np.sqrt(X_prev)
        gpp = 0.75 * SIGMA / np.sqrt(X_prev)
        R = (X_prev + 0.5 * dt * f + g * dw
             + 0.5 * g * gp * (dw * dw - dt)               # Milstein: 0.75 s^2 X^2 (dW^2-dt)
             + 0.5 * (f * gp + 0.5 * g * g * gpp) * dw * dt)  # weak-order-2 term
        X = _implicit_root(R, X_prev, THETA * dt)
        for k, phi in obs.items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    if not (np.all(np.isfinite(X)) and np.all(X > 0.0)):
        raise RuntimeError("terminal state left the domain (non-finite or <= 0)")

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": int(num_paths),
        "dt": float(dt),
        "T": float(T),
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=200000, dt=0.02, T=0.1, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}")
    print(f"Empirical variance: {res['empirical_variance']:.6f}")
    print(f"min X(T) = {res['terminal_paths'].min():.4f}, max X(T) = {res['terminal_paths'].max():.4f}")
    print("reference (Kolmogorov): mean 0.74887, var 0.049364")
    # hook checks
    dW = np.sqrt(0.1 / 10) * np.random.default_rng(0).standard_normal((1000, 10))
    print("dW hook: dt =", solve_sde(1000, 0.02, 0.1, dW=dW)["dt"])
    r = solve_sde(1000, 0.02, 0.1, observables={"x": lambda a: a})
    print("obs hook:", r["path_integrals"]["x"].shape)
