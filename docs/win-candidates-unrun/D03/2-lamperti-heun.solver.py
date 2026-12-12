"""Lamperti transform + additive-noise Heun for the flux-form Fokker-Planck SDE.

    dX = [c - gamma X + 0.5 D'(X)] dt + sqrt(D(X)) dW,   X(0) = 1.2
    D(x) = 1 + 0.5 kappa (1 - tanh(x / 2w))

Y = Phi(X) = int_{X0}^X ds / sqrt(D(s))  gives  dY = b(X) dt + dW  with
    b(x) = (c - gamma x + 0.25 D'(x)) / sqrt(D(x)).
Y is stepped with Heun on M = 2 sub-steps per supplied increment and mapped
back to X through a tabulated monotone inverse of Phi (linear tails outside
the table).
"""
import numpy as np

KAPPA, W, GAMMA, C, X0 = 4.0, 0.45, 1.0, 0.8, 1.2
M_SUB = 2                      # fixed sub-steps per outer step
GRID_LO, GRID_HI, GRID_H = -20.0, 20.0, 2.5e-4


def _D(x):
    return 1.0 + 0.5 * KAPPA * (1.0 - np.tanh(x / (2.0 * W)))


def _Dp(x):
    return -(KAPPA / (4.0 * W)) * (1.0 - np.tanh(x / (2.0 * W)) ** 2)


def _b(x):
    return (C - GAMMA * x + 0.25 * _Dp(x)) / np.sqrt(_D(x))


class _Lamperti:
    """Tabulated Phi and its inverse, with explicit linear tails."""

    def __init__(self):
        n = int(round((GRID_HI - GRID_LO) / GRID_H)) + 1
        self.x = np.linspace(GRID_LO, GRID_HI, n)
        s = 1.0 / np.sqrt(_D(self.x))
        phi = np.concatenate(([0.0], np.cumsum(0.5 * (s[1:] + s[:-1]) * GRID_H)))
        phi -= np.interp(X0, self.x, phi)
        self.phi = phi
        self.lo, self.hi = phi[0], phi[-1]
        self.sl = 1.0 / np.sqrt(_D(np.array(-1e3))) # slope of Phi below the table
        self.sr = 1.0 / np.sqrt(_D(np.array(1e3)))  # slope above the table

    def forward(self, x):
        y = np.interp(x, self.x, self.phi)
        y = np.where(x < GRID_LO, self.lo + (x - GRID_LO) * self.sl, y)
        y = np.where(x > GRID_HI, self.hi + (x - GRID_HI) * self.sr, y)
        return y

    def inverse(self, y):
        x = np.interp(y, self.phi, self.x)
        x = np.where(y < self.lo, GRID_LO + (y - self.lo) / self.sl, x)
        x = np.where(y > self.hi, GRID_HI + (y - self.hi) / self.sr, x)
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

    lam = _Lamperti()
    h = dt / M_SUB
    Y = np.zeros(num_paths)                 # Phi(X0) = 0
    X = np.full(num_paths, X0, dtype=float)
    acc = {k: np.zeros(num_paths) for k in (observables or {})}

    for n in range(Nt):
        X_prev = X
        d = dW[:, n] / M_SUB                # conditional-mean split of the increment
        bX = _b(X)
        for _ in range(M_SUB):
            Ybar = Y + bX * h + d
            Y = Y + 0.5 * (bX + _b(lam.inverse(Ybar))) * h + d
            X = lam.inverse(Y)
            bX = _b(X)
        for k, phi in (observables or {}).items():
            acc[k] += 0.5 * (phi(X_prev) + phi(X)) * dt

    out = {
        "terminal_paths": X,
        "empirical_mean": float(np.mean(X)),
        "empirical_variance": float(np.var(X, ddof=1)),
        "num_paths": num_paths,
        "dt": dt,
        "T": T,
    }
    if observables:
        out["path_integrals"] = acc
    return out


if __name__ == "__main__":
    res = solve_sde(num_paths=400000, dt=0.04, T=1.0, seed=42)
    print(f"Empirical mean:     {res['empirical_mean']:.6f}   (Kolmogorov ref 0.653095)")
    print(f"Empirical variance: {res['empirical_variance']:.6f}   (Kolmogorov ref 0.971583)")
    print(f"finite: {bool(np.all(np.isfinite(res['terminal_paths'])))}  dt={res['dt']}")
    dW = np.sqrt(0.04) * np.random.default_rng(0).standard_normal((1000, 25))
    print("dW hook:", solve_sde(1000, 0.04, 1.0, dW=dW)["dt"])
    obs = solve_sde(1000, 0.04, 1.0,
                    observables={"x": lambda a: a})["path_integrals"]["x"]
    print("obs hook:", obs.shape)
