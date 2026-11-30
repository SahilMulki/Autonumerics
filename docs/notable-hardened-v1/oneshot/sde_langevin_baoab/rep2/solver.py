"""
Underdamped Langevin dynamics in a harmonic potential.

    dq = p dt
    dp = (-omega^2 q - gamma p) dt + sqrt(2 gamma / beta) dW

Scheme: Strang splitting "O-R-O".
  O : exact Ornstein-Uhlenbeck update of p (friction plus noise) over h/2
  R : exact Hamiltonian flow (harmonic rotation) of (q, p) over h
  O : exact OU update of p over h/2
Each step uses two independent Gaussian draws. The scheme is weakly second
order. Its bias comes from the commutator of the rotation with the friction,
not from a frequency (phase) error, which matters at omega*dt ~ 0.29.
"""

import numpy as np

OMEGA = 7.25
GAMMA = 1.0
BETA = 1.0
Q0 = 1.0
P0 = 0.0


def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Nt = max(1, round(T / dt))
    dt = T / Nt

    omega, gamma, beta = OMEGA, GAMMA, BETA

    # O half-step coefficients
    c = np.exp(-gamma * dt / 2.0)
    s_ou = np.sqrt((1.0 - c * c) / beta)

    # R full-step coefficients
    cw = np.cos(omega * dt)
    sw = np.sin(omega * dt)

    q = np.full(num_paths, Q0, dtype=float)
    p = np.full(num_paths, P0, dtype=float)

    for _ in range(Nt):
        # O (h/2)
        p = c * p + s_ou * rng.standard_normal(num_paths)
        # R (h)
        q_new = q * cw + p * (sw / omega)
        p = -q * (omega * sw) + p * cw
        q = q_new
        # O (h/2)
        p = c * p + s_ou * rng.standard_normal(num_paths)

    terminal = np.column_stack([q, p])
    mean = terminal.mean(axis=0)
    var = terminal.var(axis=0, ddof=1)

    return {
        "terminal_paths": terminal,
        "empirical_mean": [float(m) for m in mean],
        "empirical_variance": [float(v) for v in var],
        "scheme": "Strang splitting O(h/2)-R(h)-O(h/2): exact OU + exact harmonic rotation",
        "dt": dt,
        "num_steps": Nt,
    }


if __name__ == "__main__":
    out = solve_sde(num_paths=100000, dt=0.04, T=1, seed=42)
    print(out["empirical_mean"], out["empirical_variance"])
