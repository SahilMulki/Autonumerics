# Wright-Fisher diffusion with mutation

Simulate the scalar Ito SDE on [0, 1]

    dX = ( a (1 - X) - b X ) dt + sigma sqrt( X (1 - X) ) dW,     X(0) = 0.05

with a = b = 1/4 and sigma = 1, over the time interval [0, 1]. (In the population
genetics parametrisation this is theta_1 = theta_2 = 1/2.)

X is an allele frequency and the exact process stays in [0, 1] for all time. With
2a/sigma^2 = 1/2 < 1 the boundaries are **attainable**: the process reaches 0 (and 1)
with positive probability and is reflected there by the mutation drift. A
fixed-step Euler-Maruyama update steps outside [0, 1] and then takes the square
root of a negative number; what a scheme does at the boundary decides whether its
moments are right. The harness checks that every returned terminal state is finite
and inside [0, 1].

Compute the empirical mean E[X(T)] and variance Var[X(T)] at T = 1 by Monte Carlo
and compare to the known moments. (The generator maps polynomials to polynomials,
so the moments are exact: they solve a closed triangular linear ODE system.)


---

## Solver contract (how this problem is run and scored)

Implement, in `solver.py`, exactly this function:

    def solve_sde(num_paths: int, dt: float, T: float, seed: int = 42) -> dict

It is imported and called **once**, with these exact arguments:

    solve_sde(num_paths=200000, dt=0.04, T=1, seed=42)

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
