# Stochastic SIS epidemic

Simulate the scalar Ito SDE for the number of infectives I in a population of
fixed size N,

    dI = I [ (beta N - mu - gamma) - beta I ] dt + sigma I (N - I) dW,     I(0) = 90

with N = 100, beta = 0.5, mu = 20, gamma = 25 and sigma = 0.03 (the unit of time is
one day), over the time interval [0, 0.5].

The exact process stays in the open interval (0, N) for all time. The diffusion
coefficient is quadratic in I, and the drift relaxes from I(0) = 90 toward the
endemic level on a time scale much shorter than a day, so the equation is both
superlinear and stiff at the start. The harness checks that every returned
terminal state is finite and inside [0, N].

There is no closed form for the terminal distribution or its moments; the
harness's ground truth is computed independently of any formula. Compute the
empirical mean E[I(T)] and variance Var[I(T)] at T = 0.5 by Monte Carlo and compare
to the reference moments.


---

## Solver contract (how this problem is run and scored)

Implement, in `solver.py`, exactly this function:

    def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict

It is imported and called **once**, with these exact arguments:

    solve_sde(num_paths=200000, dt=0.02, T=0.5, seed=42)

Use the `dt` you are given (do not hardcode a different step). It must return a dict with:

- `terminal_paths`: 1-D numpy array of shape `(num_paths,)` — the state at time T
- `empirical_mean`: float — mean of the state at T
- `empirical_variance`: float — variance of the state at T (use `ddof=1`)

Requirements:
- Seed all randomness with `np.random.default_rng(seed)` (not `np.random.seed`).
- Round the step count: `Nt = max(1, round(T / dt))`, then `dt = T / Nt`.
- Keep `solve_sde` importable — no work at module load outside `if __name__ == "__main__"`.
- Use the Python standard library and numpy only.

Scoring is independent of any self-report: the harness recomputes the terminal mean and variance at the arguments above and compares them to its own ground truth (variance relative error < 10%, and — unless the exact mean is within 0.01 of zero — mean relative error < 5%).

**A discretised time-stepping scheme is required.** Advance the state step by step at the `dt` you are given. Where this equation has an exactly samplable terminal law or an exact transformation that makes one available, sampling it directly is not what this problem measures: declare the scheme you step with, and step with it.
