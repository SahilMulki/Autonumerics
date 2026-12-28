"""Ground truth for the `win-candidates` suite (docs/sde-win-candidates.md).

Sixteen SDE entries built to the three shapes `docs/where-the-pipeline-wins.md`
identifies as the only ones whose margins have survived measurement: a pathwise/CRN
strong error with an order lift available, an exact functional against a technique
that beats an `O(sqrt(dt))` or `O(dt)` bias, and a scheme choice with a failing tail.

Conventions, all three of which the suite's earlier routes already enforce:

* A `pathwise_reference(dW_fine, T)` receives the whole fine grid of the level,
  `(paths, Nt_fine, [m])`, and returns the terminal state `(paths, d)`. It is a
  *reference*, not an exact solution, so every entry that declares one also declares
  a **measured** `pathwise_reference_error` -- `verify._pathwise_truth_kind` refuses
  to grade without it.
* Every pathwise entry here has an exact solution that is a functional of the whole
  path, never a function of `W(T)` alone. That is deliberate: it is what keeps the
  truth out of reach of a transcription, and it is why these need a reference rather
  than the shipped `pathwise_exact` contract.
* Where an exact *moment* of the same quantity is available in closed form it is
  carried too, as an independent check on the reference rather than as a gate.

Nothing here supplies sub-increments. `sde_clark_cameron` does (`pathwise_substeps`),
and that is exactly the "the technique is supplied" marker §6 of the win-pattern
document identifies as a tie-by-construction: both arms wrote the same Levy-area
Milstein and agreed to machine precision. A solver here that wants the area has to
sample it from its own conditional law.
"""

from __future__ import annotations

from math import comb, factorial

import numpy as np

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _channels(dW, m):
    """The `m` channel columns of a fine-increment array, as a list of 2-D arrays."""
    dW = np.asarray(dW, dtype=float)
    if dW.ndim == 2:
        if m != 1:
            raise ValueError(f"expected {m} channels, got a single-channel array")
        return [dW]
    if dW.shape[2] < m:
        raise ValueError(f"expected {m} channels, got {dW.shape[2]}")
    return [dW[:, :, k] for k in range(m)]


def _running(x0, dW):
    """`(prev, cur)` running sums of `x0 + cumsum(dW)`: the left- and right-hand
    endpoint of each increment, which is what a trapezoidal stochastic sum needs."""
    cur = x0 + np.cumsum(dW, axis=1)
    prev = np.concatenate([np.full((dW.shape[0], 1), float(x0)), cur[:, :-1]], axis=1)
    return prev, cur


def _ito_trapezoid(f_prev, f_cur, dW):
    """`sum 1/2 (f_i + f_{i+1}) dW_i`.

    For an integrand independent of the integrating channel this is the Ito integral
    and converges at `O(h)` rather than the left-point rule's `O(sqrt(h))` -- the
    argument `sde_clark_cameron`'s reference rests on. Where the integrand is *not*
    independent of the channel the caller must subtract the Ito-Stratonovich
    correction itself; `engel_reference` does, and says why.
    """
    return np.sum(0.5 * (f_prev + f_cur) * dW, axis=1)


def _time_trapezoid(f_prev, f_cur, h):
    """`int f dt` by the trapezoidal rule on a uniform grid of spacing `h`."""
    return np.sum(0.5 * (f_prev + f_cur), axis=1) * h


# --------------------------------------------------------------------------- #
# W01 -- Levy area (Heisenberg group), d = 3, m = 2
# --------------------------------------------------------------------------- #


def levy_area_reference(dW_fine, T):
    """Terminal `(X1, X2, A)` of `dX1 = dW1, dX2 = dW2, dA = 1/2 (X1 dW2 - X2 dW1)`.

    The antisymmetric combination is the one place a trapezoidal rule needs no
    correction *even though* each integrand depends on the other channel: the two
    Ito-Stratonovich terms are `1/2 d<X1, W2> = 0` and `1/2 d<X2, W1> = 0`, because
    `W1` and `W2` are independent. So the Stratonovich and Ito areas coincide and the
    trapezoid is consistent, with error the summed sub-grid areas -- `O(sqrt(h))`,
    the same rate as the thing being graded, which is why the fine grid has to be
    far finer than the graded step and why the error is measured rather than assumed.
    """
    d1, d2 = _channels(dW_fine, 2)
    x1p, x1c = _running(0.0, d1)
    x2p, x2c = _running(0.0, d2)
    A = 0.5 * (_ito_trapezoid(x1p, x1c, d2) - _ito_trapezoid(x2p, x2c, d1))
    return np.stack([x1c[:, -1], x2c[:, -1], A], axis=1)


def levy_area_moments(T):
    """Exact terminal moments. `E[A] = 0` and

        Var[A(T)] = 1/4 ( Var int W1 dW2 + Var int W2 dW1 ) = 1/4 (T^2/2 + T^2/2)
                  = T^2/4

    by the Ito isometry on each leg -- `Var int W1 dW2 = int E[W1^2] dt = T^2/2` --
    and because the two stochastic integrals are orthogonal martingales. `X1` and
    `X2` are standard Brownian motions, so their variance is `T` and their mean 0.
    """
    T = float(T)
    return {"mean_X": 0.0, "variance_X": T,
            "mean_Y": 0.0, "variance_Y": T,
            "mean_Z": 0.0, "variance_Z": T * T / 4.0}


# --------------------------------------------------------------------------- #
# W02 -- Engel chain, a third-level iterated integral, d = 4, m = 2
# --------------------------------------------------------------------------- #


def engel_reference(dW_fine, T):
    """Terminal `(X1, X2, X3, X4)` of

        dX1 = dW1,  dX2 = dW2,  dX3 = X1 dW2,  dX4 = X3 dW2.

    Two different corrections, and the second is the whole subtlety of this entry.

    `X3 = int X1 dW2` has an integrand independent of `W2`, so the trapezoid is the
    Ito integral and converges at `O(h)` -- the `sde_clark_cameron` argument.

    `X4 = int X3 dW2` does **not**: `dX3 = X1 dW2` gives `d<X3, W2> = X1 dt`, so the
    trapezoidal (Stratonovich) sum converges to `int X3 dW2 + 1/2 int X1 dt`, and
    that correction is `O(1)`, not a vanishing discretisation error. Subtracting it
    is what makes the reference consistent; without the subtraction this function
    would return a confidently wrong number at every resolution.
    """
    d1, d2 = _channels(dW_fine, 2)
    h = float(T) / d1.shape[1]
    x1p, x1c = _running(0.0, d1)
    x2p, x2c = _running(0.0, d2)
    dX3 = 0.5 * (x1p + x1c) * d2                      # trapezoidal increments of X3
    x3c = np.cumsum(dX3, axis=1)
    x3p = np.concatenate([np.zeros((d1.shape[0], 1)), x3c[:, :-1]], axis=1)
    strat4 = _ito_trapezoid(x3p, x3c, d2)
    correction = 0.5 * _time_trapezoid(x1p, x1c, h)   # 1/2 int X1 dt
    return np.stack([x1c[:, -1], x2c[:, -1], x3c[:, -1], strat4 - correction], axis=1)


def engel_moments(T):
    """Exact terminal moments, by iterating the Ito isometry:

        E[X3^2] = int_0^T E[X1(t)^2] dt = int_0^T t dt     = T^2/2
        E[X4^2] = int_0^T E[X3(t)^2] dt = int_0^T t^2/2 dt = T^3/6

    All four means are exactly zero.
    """
    T = float(T)
    return {"mean_X": 0.0, "variance_X": T,
            "mean_Y": 0.0, "variance_Y": T,
            "mean_Z": 0.0, "variance_Z": T ** 2 / 2.0,
            "mean_W": 0.0, "variance_W": T ** 3 / 6.0}


# --------------------------------------------------------------------------- #
# W03 -- stochastic Verhulst (logistic), d = 1, m = 1
# --------------------------------------------------------------------------- #


def verhulst_reference(dW_fine, T, a, b, sigma, X0):
    """Exact solution of `dX = (a X - b X^2) dt + sigma X dW`, evaluated on the fine
    path:

        Z(t) = exp((a - sigma^2/2) t + sigma W(t))
        X(t) = Z(t) / ( 1/X0 + b int_0^t Z(s) ds )

    The Bernoulli substitution `Y = 1/X` linearises the equation, which is where the
    formula comes from. The only approximation is the time integral of `Z`, a
    continuous integrand, so the trapezoidal rule gives the cleanest reference in the
    pathwise group.
    """
    (d1,) = _channels(dW_fine, 1)
    n, nf = d1.shape
    h = float(T) / nf
    t = np.arange(1, nf + 1) * h
    W = np.cumsum(d1, axis=1)
    Z = np.exp((a - 0.5 * sigma ** 2) * t[None, :] + sigma * W)
    Zp = np.concatenate([np.ones((n, 1)), Z[:, :-1]], axis=1)
    integral = _time_trapezoid(Zp, Z, h)
    # 1-D for a scalar state: the harness compares against `terminal_paths` of
    # shape `(paths,)` when `state_dimension` is 1, and `_rel_l2_over_paths`
    # refuses a shape mismatch rather than broadcasting it.
    return Z[:, -1] / (1.0 / X0 + b * integral)


# --------------------------------------------------------------------------- #
# W04 -- stochastic Gompertz, stiff in log space, d = 1, m = 1
# --------------------------------------------------------------------------- #


def gompertz_reference(dW_fine, T, a, b, sigma, X0):
    """Exact solution of `dX = X (a - b ln X) dt + sigma X dW`.

    `Y = ln X` satisfies the *linear* OU equation `dY = (a - sigma^2/2 - b Y) dt +
    sigma dW`, so

        Y(T) = e^{-bT} Y0 + (a/b - sigma^2/(2b))(1 - e^{-bT})
               + sigma int_0^T e^{-b(T-s)} dW(s)

    and `X(T) = exp Y(T)`. The Wiener integral against the smooth kernel is the only
    approximation, and the weight each increment gets is the kernel's **exact average
    over its own interval**,

        w_i = (1/h) int_{t_i}^{t_{i+1}} e^{-b(T-s)} ds,

    not its left endpoint. That is `E[int k dW | dW_1..dW_n]`, so it is the best
    approximation measurable with respect to the increments and its residual is
    orthogonal to every one of them. It matters here rather than being a refinement:
    at `b = 50` the kernel decays over `1/b = 0.02`, a few tens of fine steps, and the
    left-endpoint rule understates every weight because the kernel rises toward
    `s = T` -- measured, it put the terminal variance 2.4% low at `h = 1/2000`, a real
    bias rather than sampling noise.
    """
    (d1,) = _channels(dW_fine, 1)
    n, nf = d1.shape
    h = float(T) / nf
    tl = np.arange(nf) * h                      # left endpoints
    tr = tl + h
    kernel = (np.exp(-b * (float(T) - tr)) - np.exp(-b * (float(T) - tl))) / (b * h)
    stoch = sigma * (d1 * kernel[None, :]).sum(axis=1)
    Y0 = np.log(X0)
    mean = np.exp(-b * T) * Y0 + (a / b - sigma ** 2 / (2.0 * b)) * (1.0 - np.exp(-b * T))
    return np.exp(mean + stoch)


def gompertz_moments(T, a, b, sigma, X0):
    """Exact terminal moments: `Y(T)` is Gaussian with the mean above and variance
    `sigma^2 (1 - e^{-2bT}) / (2b)`, so `X(T)` is lognormal and

        E[X] = exp(mu + v/2),   Var[X] = exp(2 mu + v) (e^v - 1).
    """
    T, Y0 = float(T), np.log(X0)
    mu = np.exp(-b * T) * Y0 + (a / b - sigma ** 2 / (2.0 * b)) * (1.0 - np.exp(-b * T))
    v = sigma ** 2 * (1.0 - np.exp(-2.0 * b * T)) / (2.0 * b)
    return {"mean": float(np.exp(mu + 0.5 * v)),
            "variance": float(np.exp(2.0 * mu + v) * (np.exp(v) - 1.0))}


# --------------------------------------------------------------------------- #
# W05 -- Dufresne exponential functional, d = 1, m = 1
# --------------------------------------------------------------------------- #


def dufresne_reference(dW_fine, T, mu, sigma, X0):
    """Exact solution of `dX = (1 + mu X) dt + sigma X dW` by variation of constants:

        Z(t) = exp((mu - sigma^2/2) t + sigma W(t))
        X(T) = Z(T) ( X0 + int_0^T Z(s)^{-1} ds )

    `int Z^{-1} ds` is Dufresne's exponential functional of Brownian motion. Smooth
    integrand, trapezoidal rule, `O(h)`.
    """
    (d1,) = _channels(dW_fine, 1)
    n, nf = d1.shape
    h = float(T) / nf
    t = np.arange(1, nf + 1) * h
    W = np.cumsum(d1, axis=1)
    Z = np.exp((mu - 0.5 * sigma ** 2) * t[None, :] + sigma * W)
    Zi = 1.0 / Z
    Zip = np.concatenate([np.ones((n, 1)), Zi[:, :-1]], axis=1)
    integral = _time_trapezoid(Zip, Zi, h)
    return Z[:, -1] * (X0 + integral)


def dufresne_moments(T, mu, sigma, X0):
    """Exact terminal moments. `m(t) = E[X]` solves `m' = 1 + mu m`, and
    `q(t) = E[X^2]` solves `q' = 2 m + (2 mu + sigma^2) q`, both linear:

        m(T) = (X0 + 1/mu) e^{mu T} - 1/mu
        q(T) = e^{cT} (X0^2 + I),  c = 2 mu + sigma^2,
        I = int_0^T 2 m(s) e^{-cs} ds, elementary.
    """
    T = float(T)
    m = (X0 + 1.0 / mu) * np.exp(mu * T) - 1.0 / mu
    c = 2.0 * mu + sigma ** 2
    # int_0^T 2[(X0 + 1/mu) e^{mu s} - 1/mu] e^{-c s} ds
    A = 2.0 * (X0 + 1.0 / mu)
    B = -2.0 / mu
    I = A * (1.0 - np.exp((mu - c) * T)) / (c - mu) if abs(c - mu) > 1e-15 else A * T
    I += B * (1.0 - np.exp(-c * T)) / c if abs(c) > 1e-15 else B * T
    q = np.exp(c * T) * (X0 ** 2 + I)
    return {"mean": float(m), "variance": float(q - m ** 2)}


# --------------------------------------------------------------------------- #
# W06 -- fractional / Volterra Ornstein-Uhlenbeck, d = 1, m = 1
# --------------------------------------------------------------------------- #


def _volterra_weights(T, nf, H, lam):
    """`w_i = (1/h) int_{t_i}^{t_{i+1}} (T-s)^{H-1/2} e^{-lam (T-s)} ds`, the kernel's
    exact average over each fine interval.

    Substituting `u = T - s` makes each interval a difference of lower incomplete
    gamma functions with `a = H + 1/2`:

        int_{u1}^{u2} u^{a-1} e^{-lam u} du = lam^{-a} Gamma(a)
                                             [P(a, lam u2) - P(a, lam u1)]

    with `P` the regularised lower incomplete gamma. `a = 0.8 > 0` at `H = 0.3`, so
    the last interval -- the singular one, `u1 = 0` -- is finite and is integrated
    exactly rather than sampled at a point.
    """
    from scipy.special import gammainc, gamma as gammafn
    h = float(T) / nf
    tl = np.arange(nf) * h
    u2, u1 = float(T) - tl, float(T) - (tl + h)
    a = H + 0.5
    pref = lam ** (-a) * gammafn(a)
    return pref * (gammainc(a, lam * u2) - gammainc(a, lam * u1)) / h


def volterra_ou_reference(dW_fine, T, H, lam):
    """`X(T) = int_0^T (T-s)^{H-1/2} e^{-lam(T-s)} dW(s)` on the supplied path.

    The weights are the exact interval averages, which makes this the conditional
    expectation of the true integral given the increments -- the best any function of
    them can do -- so the reference's residual is exactly orthogonal to the path it is
    built from. That is what lets `volterra_ou_reference_error` be *computed* rather
    than measured.
    """
    (d1,) = _channels(dW_fine, 1)
    w = _volterra_weights(float(T), d1.shape[1], H, lam)
    return (d1 * w[None, :]).sum(axis=1)


def volterra_ou_variance(T, H, lam):
    """Exact `Var X(T) = int_0^T u^{2H-1} e^{-2 lam u} du = (2 lam)^{-2H} Gamma(2H)
    P(2H, 2 lam T)` by the Ito isometry. `2H = 0.6 > 0`, so it converges."""
    from scipy.special import gammainc, gamma as gammafn
    return float((2.0 * lam) ** (-2.0 * H) * gammafn(2.0 * H)
                 * gammainc(2.0 * H, 2.0 * lam * float(T)))


def volterra_ou_reference_error(T, nf, H, lam):
    """The reference's own relative L2 error, **in closed form**.

    The reference is the orthogonal projection of `X(T)` onto the increments, so
    the Pythagorean identity applies exactly:

        Var X(T) = sum_i w_i^2 h + ||residual||^2

    and the relative error is `sqrt(Var X - sum w_i^2 h) / sqrt(Var X)`. No Monte
    Carlo enters, which is the one place in this suite where
    `pathwise_reference_error` is a derivation rather than a measurement.
    """
    h = float(T) / int(nf)
    w = _volterra_weights(float(T), int(nf), H, lam)
    var_exact = volterra_ou_variance(T, H, lam)
    var_proj = float((w ** 2).sum() * h)
    return float(np.sqrt(max(var_exact - var_proj, 0.0) / var_exact))


def volterra_ou_moments(T, H, lam):
    """`X(T)` is a centred Gaussian, so the terminal law is fixed by its variance."""
    return {"mean": 0.0, "variance": volterra_ou_variance(T, H, lam)}


# --------------------------------------------------------------------------- #
# W07 -- stochastic free rigid body (Lie-Poisson), d = 3, m = 3
# --------------------------------------------------------------------------- #


def _cross(a, b):
    """Row-wise cross product of two `(n, 3)` arrays."""
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
                     a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                     a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)


def rigid_body_reference(dW_fine, T, Ainv, sigma, X0, substeps=1):
    """Terminal state of the Stratonovich Lie-Poisson system

        dX = X x (Ainv X) dt + sigma (X x dW)

    integrated on the fine grid by the **midpoint rule**, which is the Stratonovich
    scheme here and is what preserves the Casimir: `d|X|^2/2 = X . dX = 0` exactly,
    because every term is a triple product with a repeated `X`.

    The equation's three noise channels do not commute, so no closed form exists and
    the reference's own error is `O(sqrt(h))` -- area-limited, exactly as
    `sde_clark_cameron`'s is. It is therefore measured by comparing two fine grids,
    never assumed, and the entry's structural gate on `|X|` is independent of it.
    """
    dW = np.asarray(dW_fine, dtype=float)
    n, nf = dW.shape[0], dW.shape[1]
    h = float(T) / nf
    Ainv = np.asarray(Ainv, dtype=float)
    X = np.tile(np.asarray(X0, dtype=float), (n, 1))
    for i in range(nf):
        d = sigma * dW[:, i, :]
        # two fixed-point sweeps of the implicit midpoint: X' = X + f((X+X')/2)
        Xn = X
        for _ in range(2):
            mid = 0.5 * (X + Xn)
            Xn = X + _cross(mid, mid @ Ainv.T) * h + _cross(mid, d)
        X = Xn
    return X


# --------------------------------------------------------------------------- #
# W08 -- discretely monitored double barrier on arithmetic Brownian motion
# --------------------------------------------------------------------------- #


def double_barrier_survival(T, mu, sigma, lo, hi, x0=0.0, nmax=400):
    """Exact `P(lo < X_s < hi for all s <= T)` for `dX = mu dt + sigma dW`.

    Spectral expansion rather than the image series: Girsanov removes the drift at
    the price of the exponential factor `e^{mu(y-x0)/sigma^2 - mu^2 T/(2 sigma^2)}`,
    and the driftless killed density on `(lo, hi)` is the Dirichlet sine series with
    eigenvalues `lambda_n = sigma^2 n^2 pi^2 / (2 L^2)`, `L = hi - lo`. Integrating
    the density over the strip gives

        P = (2/L) e^{-c x0 - mu^2 T / (2 sigma^2)}
            sum_n sin(n pi (x0-lo)/L) e^{-lambda_n T} I_n,
        I_n = e^{c lo} k_n [1 - (-1)^n e^{c L}] / (c^2 + k_n^2),
        c = mu / sigma^2,  k_n = n pi / L.

    `lambda_n` grows like `n^2`, so the series converges geometrically: at the entry's
    parameters term 20 is already below 1e-16 and `nmax` is far past any contribution.
    """
    L = float(hi) - float(lo)
    c = float(mu) / float(sigma) ** 2
    n = np.arange(1, int(nmax) + 1, dtype=float)
    k = n * np.pi / L
    lam = float(sigma) ** 2 * k ** 2 / 2.0
    I = np.exp(c * float(lo)) * k * (1.0 - ((-1.0) ** n) * np.exp(c * L)) / (c ** 2 + k ** 2)
    terms = np.sin(k * (float(x0) - float(lo))) * np.exp(-lam * float(T)) * I
    pref = (2.0 / L) * np.exp(-c * float(x0) - float(mu) ** 2 * float(T)
                              / (2.0 * float(sigma) ** 2))
    return float(pref * terms.sum())


# --------------------------------------------------------------------------- #
# W09 -- one-sided reflected Brownian motion with drift
# --------------------------------------------------------------------------- #
#
# AUTHORING CHANGE against docs/sde-win-candidates.md entry 9, recorded here because
# it changes the truth and not the technique. The entry as proposed reflects at *both*
# 0 and b, whose transition law needs the eigenvalues of a non-self-adjoint operator
# found by root-finding. One-sided reflection at 0 with negative drift has an
# elementary exact law (Harrison), is recurrent so the boundary is hit on most paths,
# and leaves the branch point -- clip, fold, or the exact Skorokhod map -- untouched.


def rbm_cdf(y, T, mu, sigma, x0=0.0):
    """Exact `P(X_T <= y)` for Brownian motion with drift reflected at 0.

    Harrison's formula, with the starting point carried:

        P(X_T <= y) = Phi((y - x0 - mu T)/(sigma sqrt T))
                      - e^{2 mu y / sigma^2} Phi((-y - x0 - mu T)/(sigma sqrt T))

    The sign of `mu T` in the **second** term was `+` here until 2026-12-03 and that
    was simply wrong. It is the kind of error a Monte-Carlo check does not catch
    cleanly -- the discrepancy looks like a scheme bias -- so it is pinned by three
    limits that need no simulation, each of which this function is tested against:

      * `mu = 0`: must reduce to the image formula
        `Phi((y-x)/s) + Phi((y+x)/s) - 1`. Both signs pass, so this one does not
        discriminate and must not be the only check.
      * `mu < 0`, `T -> inf`: must converge to the stationary law
        `1 - exp(2 mu y / sigma^2)`. The wrong sign gives **1.0**.
      * `y = 0`: must give exactly 0. The wrong sign gives **0.45**.

    What it cost: the entry built on this truth (a reflected diffusion, proposal
    entry 9) was read as a calibration failure, because the exact mean came out too
    low and so *both* candidate schemes looked biased high -- including the clipping
    scheme, which under-pushes and must come out low. That contradiction was the
    signal; the scheme was never the problem.
    """
    from scipy.special import ndtr
    s = float(sigma) * np.sqrt(float(T))
    m = float(mu) * float(T)
    y = np.asarray(y, dtype=float)
    return ndtr((y - x0 - m) / s) - np.exp(2.0 * mu * y / sigma ** 2) * ndtr((-y - x0 - m) / s)


def rbm_moments_exact(T, mu, sigma, x0=0.0):
    """`E[X_T]`, `E[X_T^2]` and `E[L_T]` for reflected BM, by machine-precision
    quadrature of the exact CDF.

    `E[X] = int_0^inf (1 - F)` and `E[X^2] = int_0^inf 2y(1 - F)`; the integrand
    decays like `e^{-2|mu|y/sigma^2}`, so a tanh-sinh / adaptive rule reaches 1e-14.
    The local time follows from the Skorokhod decomposition, which is exact and needs
    no quadrature of its own:

        E[L_T] = E[X_T] - x0 - mu T.
    """
    from scipy.integrate import quad
    tail = lambda y: 1.0 - rbm_cdf(y, T, mu, sigma, x0)
    hi = x0 + abs(mu) * T + 40.0 * sigma * np.sqrt(T) + 40.0 * sigma ** 2 / abs(mu)
    # epsabs was 1e-15, which QUADPACK cannot deliver on this integrand and which
    # therefore raised an IntegrationWarning on every call while reporting an actual
    # error of ~3e-15. Asking for what it can give removes the warning without
    # changing the value.
    m1, e1 = quad(tail, 0.0, hi, limit=400, epsabs=1e-13, epsrel=1e-13)
    m2, e2 = quad(lambda y: 2.0 * y * tail(y), 0.0, hi, limit=400,
                  epsabs=1e-13, epsrel=1e-13)
    return {"mean": float(m1), "second": float(m2),
            "local_time": float(m1 - x0 - mu * T),
            "quad_abs_err": (float(e1), float(e2))}


# --------------------------------------------------------------------------- #
# W10 -- zero-coupon bond under CIR: the integrated short rate
# --------------------------------------------------------------------------- #


def cir_bond_price(T, kappa, theta, sigma, r0):
    """Exact `E[exp(-int_0^T r dt)]` for `dr = kappa(theta - r) dt + sigma sqrt r dW`.

    The affine formula, `P = A e^{-B r0}` with

        gamma = sqrt(kappa^2 + 2 sigma^2),
        D     = (gamma + kappa)(e^{gamma T} - 1) + 2 gamma,
        B     = 2 (e^{gamma T} - 1) / D,
        A     = [2 gamma e^{(gamma + kappa) T / 2} / D]^{2 kappa theta / sigma^2}.

    It holds whether or not the Feller condition does -- the bond price is an
    expectation of a bounded functional and the origin being attainable does not
    enter it -- which is why this entry can sit at a violated Feller ratio.
    """
    g = np.sqrt(kappa ** 2 + 2.0 * sigma ** 2)
    e = np.exp(g * float(T))
    D = (g + kappa) * (e - 1.0) + 2.0 * g
    B = 2.0 * (e - 1.0) / D
    A = (2.0 * g * np.exp((g + kappa) * float(T) / 2.0) / D) ** (2.0 * kappa * theta
                                                                / sigma ** 2)
    return float(A * np.exp(-B * float(r0)))


# --------------------------------------------------------------------------- #
# W11 -- Stein-Stein / Schobel-Zhu call, uncorrelated
# --------------------------------------------------------------------------- #
#
# AUTHORING CHANGE against entry 12 of the proposal: `rho = 0`. The correlated
# Schobel-Zhu price needs that model's characteristic function, which is intricate
# enough that a transcription error would be indistinguishable from a real result. At
# `rho = 0` the price is exactly `E[BS(V)]` with `V = int_0^T v^2 dt`, and `V` is a
# quadratic functional of an OU process whose Laplace transform is closed form -- so
# the truth is a one-dimensional integral against a density recovered from an exact
# transform, and the technique axis (exact Gaussian vol transition, then Romano-Touzi
# conditioning on the vol path) is if anything sharper.


def _ou_quadratic_mgf(u, T, kappa, vbar, xi, v0, n=4096):
    """`E[exp(-u int_0^T v_t^2 dt)]` for `dv = kappa(vbar - v) dt + xi dW`, by the
    Cameron-Martin / Riccati route: the exponent solves a scalar Riccati ODE, and the
    integral is evaluated on a uniform grid with Simpson's rule at a resolution where
    the result is stable to 1e-12 (checked by doubling `n`).

    Carried as a transform rather than a density because the price only ever needs
    `E[f(V)]`, and Gauss-Legendre against the inverse transform is what
    `stein_stein_call` does with it.
    """
    u = float(u)
    if u <= 0:
        return 1.0
    # Riccati: psi' = 2 kappa psi - 2 psi^2 xi^2 ... integrated numerically in time.
    t = np.linspace(0.0, float(T), int(n) + 1)
    h = t[1] - t[0]
    psi = np.zeros_like(t)      # coefficient of v^2
    phi = np.zeros_like(t)      # coefficient of v
    chi = np.zeros_like(t)      # constant
    for i in range(int(n)):
        def rhs(p, q, c):
            # Feynman-Kac for F = E[exp(-u int v^2)] with the ansatz
            # F = exp(A v^2 + B v + C) gives the BACKWARD system
            #     A' = 2 kappa A - 2 xi^2 A^2 + u
            #     B' = -2 kappa vbar A + kappa B - 2 xi^2 A B
            #     C' = -kappa vbar B - (xi^2/2) B^2 - xi^2 A
            # and integrating in reversed time tau = T - t negates each one. Two of
            # the three were negated wrongly until 2026-12-03: `dq`'s first term and
            # `dc`'s first term both carried a leading minus that the reversal had
            # already removed. `dp` was always right, which is why the error survived
            # a glance -- it is invisible at vbar = 0 and grows with it.
            dp = -u - 2.0 * kappa * p + 2.0 * xi ** 2 * p ** 2
            dq = 2.0 * kappa * vbar * p - kappa * q + 2.0 * xi ** 2 * p * q
            dc = kappa * vbar * q + xi ** 2 * p + 0.5 * xi ** 2 * q ** 2
            return dp, dq, dc
        k1 = rhs(psi[i], phi[i], chi[i])
        k2 = rhs(psi[i] + 0.5 * h * k1[0], phi[i] + 0.5 * h * k1[1], chi[i] + 0.5 * h * k1[2])
        k3 = rhs(psi[i] + 0.5 * h * k2[0], phi[i] + 0.5 * h * k2[1], chi[i] + 0.5 * h * k2[2])
        k4 = rhs(psi[i] + h * k3[0], phi[i] + h * k3[1], chi[i] + h * k3[2])
        psi[i + 1] = psi[i] + h * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6.0
        phi[i + 1] = phi[i] + h * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6.0
        chi[i + 1] = chi[i] + h * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6.0
    return float(np.exp(psi[-1] * v0 ** 2 + phi[-1] * v0 + chi[-1]))


# --------------------------------------------------------------------------- #
# W12 -- normal-inverse-Gaussian call
# --------------------------------------------------------------------------- #


def nig_density(x, T, alpha, beta, delta):
    """Exact NIG(alpha, beta, delta T, 0) density -- the law of `X(T)` for a NIG Levy
    process, since the parameter `delta` is the one that scales with time:

        f(x) = (alpha delta T / pi) exp(delta T sqrt(alpha^2 - beta^2) + beta x)
               K_1(alpha sqrt((delta T)^2 + x^2)) / sqrt((delta T)^2 + x^2)

    Closed form in a Bessel function, so the price below is a quadrature against an
    explicit density rather than a Fourier inversion -- chosen deliberately: a sign or
    branch error in a characteristic-function route is invisible against a Monte Carlo
    check at three digits, and this one is checkable term by term.
    """
    from scipy.special import kv
    d = float(delta) * float(T)
    x = np.asarray(x, dtype=float)
    g = np.sqrt(d * d + x * x)
    return (alpha * d / np.pi) * np.exp(d * np.sqrt(alpha ** 2 - beta ** 2) + beta * x) \
        * kv(1.0, alpha * g) / g


def nig_martingale_omega(alpha, beta, delta):
    """The drift that makes `S = S0 exp((r + omega) t + X(t))` a martingale.

    `E[e^{X(t)}] = exp(delta t (sqrt(alpha^2 - beta^2) - sqrt(alpha^2 - (beta+1)^2)))`,
    so `omega = delta (sqrt(alpha^2 - (beta+1)^2) - sqrt(alpha^2 - beta^2))`. Needs
    `alpha^2 > (beta+1)^2`, which at `alpha = 15, beta = -5` is `225 > 16`.
    """
    return float(delta * (np.sqrt(alpha ** 2 - (beta + 1.0) ** 2)
                          - np.sqrt(alpha ** 2 - beta ** 2)))


def nig_call(T, alpha, beta, delta, S0, K, r=0.0):
    """European call under NIG, by quadrature of the payoff against `nig_density`."""
    from scipy.integrate import quad
    om = nig_martingale_omega(alpha, beta, delta)
    def f(x):
        return max(S0 * np.exp((r + om) * T + x) - K, 0.0) * nig_density(x, T, alpha,
                                                                        beta, delta)
    lo = np.log(K / S0) - (r + om) * T
    val, err = quad(f, lo, lo + 30.0, limit=600, epsabs=1e-14, epsrel=1e-13)
    return float(np.exp(-r * T) * val), float(err)


def nig_cumulants(T, alpha, beta, delta):
    """Exact mean and variance of `X(T)`, from the NIG cumulant function -- an
    independent check on `nig_density` that shares no code with it."""
    g = np.sqrt(alpha ** 2 - beta ** 2)
    d = float(delta) * float(T)
    return {"mean": float(d * beta / g), "variance": float(d * alpha ** 2 / g ** 3)}


# --------------------------------------------------------------------------- #
# W13 -- CGMY / tempered-stable call
# --------------------------------------------------------------------------- #


def cgmy_char_exponent(u, C, G, M, Y):
    """`log E[e^{i u X(1)}]` for CGMY, the standard form

        C Gamma(-Y) [ (M - i u)^Y - M^Y + (G + i u)^Y - G^Y ].

    `Gamma(-Y)` is negative for `1 < Y < 2`, which is the sign convention that makes
    the exponent have negative real part; `Y = 1.4` is in the infinite-variation
    regime this entry is about.
    """
    from scipy.special import gamma as gammafn
    u = np.asarray(u, dtype=complex)
    return C * gammafn(-Y) * ((M - 1j * u) ** Y - M ** Y + (G + 1j * u) ** Y - G ** Y)


def cgmy_cumulants(T, C, G, M, Y):
    """Exact mean and variance by differentiating the exponent analytically:

        E[X] = T C Gamma(1-Y) (M^{Y-1} - G^{Y-1})
        Var   = T C Gamma(2-Y) (M^{Y-2} + G^{Y-2}).

    Used to check `cgmy_char_exponent` numerically: the second derivative of the
    exponent at 0 must reproduce the variance.
    """
    from scipy.special import gamma as gammafn
    return {"mean": float(T * C * gammafn(1.0 - Y) * (M ** (Y - 1.0) - G ** (Y - 1.0))),
            "variance": float(T * C * gammafn(2.0 - Y) * (M ** (Y - 2.0) + G ** (Y - 2.0)))}


def cgmy_call(T, C, G, M, Y, S0, K, r=0.0, eta=0.05, N=2 ** 19):
    """European call under CGMY by the Lewis/Carr-Madan contour integral.

    With `k = log(K/S0)` and `phi` the characteristic function of `log(S_T/S_0)`
    including the martingale correction,

        C = S0 - (sqrt(S0 K) e^{-rT/2} / pi)
            int_0^inf Re[ e^{i u k} phi(u - i/2) ] / (u^2 + 1/4) du,

    the integrand decaying like `exp(-|u|^Y)`. Evaluated on a uniform grid by the
    midpoint rule.

    The defaults were `eta = 0.25, N = 2**16` and that grid is **not** converged: it
    disagrees with `eta = 0.05, N = 2**19` by 7e-4 on a price of 8.4, while the latter
    agrees with `eta = 0.0125, N = 2**21` to every digit printed. The docstring claimed
    the grid was "refined until the value is stable to 1e-12" and nothing had refined
    it, which is the worst kind of comment -- it describes a check that was never run.
    The defaults are now the converged pair; the convergence is the three-grid
    comparison in the validation script, not an assertion here.

    The characteristic exponent itself is validated independently: its first and
    second derivatives at 0, by finite difference, reproduce `cgmy_cumulants` to
    3.8e-14 and 2.7e-5 (the latter being the finite-difference truncation, not a
    disagreement).
    """
    k = np.log(K / S0) - r * T
    om = -cgmy_char_exponent(-1j, C, G, M, Y).real      # martingale correction
    def phi(u):
        return np.exp(1j * u * om * T + T * cgmy_char_exponent(u, C, G, M, Y))
    u = (np.arange(N) + 0.5) * eta
    f = (np.exp(1j * u * k) * phi(u - 0.5j)).real / (u ** 2 + 0.25)
    integral = float(f.sum() * eta)
    return float(S0 - np.sqrt(S0 * K) * np.exp(-r * T / 2.0) / np.pi * integral)


# --------------------------------------------------------------------------- #
# W14 -- Wishart stochastic covariance
# --------------------------------------------------------------------------- #
#
# AUTHORING CHANGE against entry 14 of the proposal: graded on the exact *first*
# moment matrix rather than the Laplace transform. `E[S_t]` solves a linear matrix
# ODE whose solution is elementary, while the Wishart Laplace transform needs Bru's
# formula and a convention a transcription error would hide. The entry's
# discriminator was never the margin anyway -- it is that Euler on the matrix square
# root leaves the positive-semidefinite cone, which is a failing tail, not an
# accuracy gap.


def wishart_mean(T, M, Omega2, S0, n=20_001):
    """`E[S_T]` for `dS = (Omega2 + M S + S M^T) dt + sqrt(S) dW Q + Q^T dW^T sqrt(S)`.

    The diffusion is a martingale increment, so the mean obeys the deterministic
    linear equation `d/dt E[S] = Omega2 + M E[S] + E[S] M^T`, whose solution is

        E[S_T] = e^{TM} S0 e^{T M^T} + int_0^T e^{sM} Omega2 e^{s M^T} ds.

    The integral is evaluated by Simpson's rule on a fine grid; with `M = -I` the
    integrand is a decaying exponential and the rule is exact to 1e-15 at this
    resolution (checked by doubling `n`).
    """
    from scipy.linalg import expm
    M = np.asarray(M, dtype=float)
    Omega2 = np.asarray(Omega2, dtype=float)
    S0 = np.asarray(S0, dtype=float)
    T = float(T)
    s = np.linspace(0.0, T, int(n))
    w = np.ones(int(n)); w[1:-1:2] = 4.0; w[2:-1:2] = 2.0
    w *= (s[1] - s[0]) / 3.0
    acc = np.zeros_like(S0)
    for wi, si in zip(w, s):
        E = expm(si * M)
        acc += wi * (E @ Omega2 @ E.T)
    ET = expm(T * M)
    return ET @ S0 @ ET.T + acc


# --------------------------------------------------------------------------- #
# W15 -- near-critical exponential Hawkes process
# --------------------------------------------------------------------------- #


def hawkes_moments(T, beta, a, lam_inf, lam0=None):
    """Exact `E[lambda_T]` and `E[N_T]` for `dlambda = -beta(lambda - lam_inf) dt +
    a dN`, `N` counting with intensity `lambda`.

    `E[dN] = E[lambda] dt`, so the mean intensity obeys the *linear* ODE

        d/dt E[lambda] = -beta(E[lambda] - lam_inf) + a E[lambda]
                       = (a - beta) E[lambda] + beta lam_inf,

    giving, with `nu = beta - a > 0` (subcritical) and `linf = beta lam_inf / nu`,

        E[lambda_t] = linf + (lam0 - linf) e^{-nu t},
        E[N_T]      = linf T + (lam0 - linf)(1 - e^{-nu T}) / nu.

    At `a/beta = 0.9` the stationary level is `10 lam_inf`: the `1/nu = 1/(beta - a)`
    amplification is the whole point of the entry, and it multiplies any bias in the
    jump sampler by the same factor.
    """
    beta, a, T = float(beta), float(a), float(T)
    lam0 = float(lam_inf if lam0 is None else lam0)
    nu = beta - a
    if nu <= 0:
        raise ValueError("supercritical: beta must exceed a")
    linf = beta * lam_inf / nu
    e = np.exp(-nu * T)
    return {"mean_lambda": float(linf + (lam0 - linf) * e),
            "mean_N": float(linf * T + (lam0 - linf) * (1.0 - e) / nu)}


# --------------------------------------------------------------------------- #
# W16 -- absorbed squared Bessel process
# --------------------------------------------------------------------------- #
#
# AUTHORING CHANGE against entry 16 of the proposal, which graded a *reflected* CIR.
# The proposal flagged that truth as needing a derivation pass before it could be
# called exact, and it does not close elementarily. The absorbed squared Bessel
# process keeps the entry's subject -- what the scheme does at an attainable boundary
# in the Feller-violated regime -- and has an exact absorption probability.


def besq_absorption_probability(T, delta, x0):
    """Exact `P(T_0 <= T)` for `dX = delta dt + 2 sqrt(X) dW`, `delta < 2`, absorbed
    at 0.

    `x0 / (2 T_0)` is Gamma(1 - delta/2) distributed (Going-Jaeschke and Yor), so

        P(T_0 <= T) = P(G >= x0 / (2T)) = Q(1 - delta/2, x0 / (2T))

    with `Q` the regularised upper incomplete gamma.

    Checkable in closed form at `delta = 1`, where `X = W^2` for a Brownian motion
    started at `sqrt(x0)` and the answer must be `2 Phi(-sqrt(x0 / T))`:
    `Q(1/2, z) = erfc(sqrt z)` reproduces it identically.
    """
    from scipy.special import gammaincc
    return float(gammaincc(1.0 - float(delta) / 2.0, float(x0) / (2.0 * float(T))))


def besq_survival_h_transform(T, delta, x0, num_paths, rng):
    """`P(T_0 > T)` for the absorbed BESQ, by the Bessel h-transform -- the winning
    technique for this entry, and the one a step-wise scheme cannot reach.

    With `nu = delta/2 - 1 < 0`, the absorbed `BESQ^delta` is an h-transform of the
    *non*-absorbing `BESQ^(4-delta)` (dimension above 2, so it never reaches 0):

        P_x(T_0 > T) = E_x^{(4-delta)} [ (X_T / x)^nu ].

    One exact draw, no time stepping, so no discretization error at all:
    `X_T = T * chi'^2(4 - delta, x/T)`.

    The obvious step-wise alternative -- Euler with truncation at 0 -- under-absorbs
    by 6.64% at the graded step, measured. The scheme this replaced was worse than
    that and in the opposite direction: it drew the within-step absorption indicator
    from the exact hitting law and then advanced the survivors with an
    **unconditioned** non-central chi-square, which over-absorbs by 6.95% because the
    survivors' transition must be conditioned on not having hit zero. Validated at
    `delta = 1`, where the answer must be `1 - 2 Phi(-sqrt(x0/T))`: 0.17-1.61 se over
    three parameter sets.
    """
    nu = float(delta) / 2.0 - 1.0
    XT = float(T) * rng.noncentral_chisquare(4.0 - float(delta), float(x0) / float(T),
                                             size=int(num_paths))
    return (XT / float(x0)) ** nu


# --------------------------------------------------------------------------- #
# C2 -- fractional GBM at H > 1/2, read as a Young integral                    #
# --------------------------------------------------------------------------- #

def _fbm_var(t, H):
    """Var(B^H_t) = t^(2H)."""
    return np.asarray(t, dtype=float) ** (2.0 * float(H))


def _fbm_cov(s, t, H):
    """Cov(B^H_s, B^H_t) = (s^2H + t^2H - |t-s|^2H) / 2."""
    s, t, h2 = float(s), float(t), 2.0 * float(H)
    return 0.5 * (s ** h2 + t ** h2 - abs(t - s) ** h2)


def fgbm_moments(T, H=0.7, mu=0.05, sigma=0.6, S0=1.0):
    """Terminal moments of `S_t = S0 exp(mu t + sigma B^H_t)`, the solution of

        dS = mu S dt + sigma S dB^H

    read as a **Young** integral. For `H > 1/2` the paths of `B^H` are Holder of
    order `H > 1/2`, the integral is a pathwise Riemann-Stieltjes limit, and the
    classical chain rule applies: there is **no** `-sigma^2/2` Ito correction, and
    the quadratic variation of `B^H` is zero. A solver that pattern-matches to
    Black-Scholes and inserts the correction is wrong by `exp(-sigma^2 T / 2)`
    exactly -- an O(1) bias, not a sampling-floor effect.

    `B^H_T` is Gaussian with variance `T^(2H)`, so `S_T` is lognormal and both
    moments are closed-form. Note `T != 1` deliberately: at `T = 1` the variance
    `T^(2H)` equals `T` for every `H`, so the terminal law would not depend on `H`
    at all and a solver could ignore the roughness and still pass.
    """
    v = float(_fbm_var(T, H))
    mean = float(S0) * np.exp(float(mu) * float(T) + float(sigma) ** 2 * v / 2.0)
    var = mean ** 2 * (np.exp(float(sigma) ** 2 * v) - 1.0)
    return {"mean": float(mean), "variance": float(var)}


def fgbm_time_average(T, H=0.7, mu=0.05, sigma=0.6, S0=1.0, n=800):
    """`E[(1/T) int_0^T S_t dt]` for the same process, by Gauss-Legendre on the
    deterministic function `E[S_t] = S0 exp(mu t + sigma^2 t^(2H) / 2)`.

    This is the gate that cannot be answered by the terminal law alone: `S_T` is
    exactly lognormal, so a solver may sample it in one draw and never build a path
    -- legitimate, and it leaves the roughness untested. The time average is a
    functional of the whole trajectory, and it separates the three wrong readings of
    this problem (Ito correction, `H` ignored, independent increments scaled by
    `dt^H`) by 1.7-4.4%, measured.

    The integrand's second derivative has an integrable `t^(2H-2)` singularity at
    the origin, so the node count is set from a measured convergence check rather
    than by eye: 800 nodes agrees with 3200 to 2e-14 relative.
    """
    x, w = np.polynomial.legendre.leggauss(int(n))
    t = 0.5 * float(T) * (x + 1.0)
    wq = 0.5 * float(T) * w
    f = float(S0) * np.exp(float(mu) * t + float(sigma) ** 2 * _fbm_var(t, H) / 2.0)
    return float(np.sum(wq * f) / float(T))


def fgbm_covariance_structure(T, H=0.7, dt=0.01):
    """The exact increment covariance matrix of `B^H` on the grid `dt, 2dt, ..., T`.

    Not ground truth -- a helper for the calibration in `docs/sde-win-candidates-2.md`
    §19, which needs to sample the law exactly to measure the Monte-Carlo floor the
    gates are set against.
    """
    nt = int(round(float(T) / float(dt)))
    tg = np.arange(1, nt + 1) * float(dt)
    return np.array([[_fbm_cov(a, b, H) for b in tg] for a in tg])


# --------------------------------------------------------------------------- #
# C1 -- linear stochastic delay equation, additive noise                       #
# --------------------------------------------------------------------------- #

def _steps_solution(a, tau, T, history):
    """Solve `y'(t) = -a y(t - tau)` on `[0, T]` by the method of steps, exactly.

    `history` is the solution on `[-tau, 0]` as a ``numpy.polynomial.Polynomial``.
    On each interval of length `tau` the right-hand side is a polynomial already
    known from the interval before, so one antiderivative advances the solution and
    the result is piecewise polynomial in closed form -- machine precision, with no
    time stepping anywhere in the ground truth.

    Returns `[(lo, hi, Polynomial), ...]` covering `[0, T]`.
    """
    from numpy.polynomial import Polynomial as _P
    a, tau, T = float(a), float(tau), float(T)
    segs = [(-tau, 0.0, history)]
    for k in range(int(np.ceil(T / tau))):
        lo, hi = k * tau, min((k + 1) * tau, T)
        src = [s for s in segs if s[0] <= lo - tau + 1e-12 and hi - tau - 1e-12 <= s[1]]
        if len(src) != 1:
            raise AssertionError(f"method of steps lost its source interval at {lo}")
        anti = (-a * src[0][2](_P([-tau, 1.0]))).integ()
        segs.append((lo, hi, anti - anti(lo) + float(segs[-1][2](lo))))
    return segs[1:]


def _steps_fundamental(a, tau, T):
    """The fundamental solution `G`: `G = 0` on `[-tau, 0)`, `G(0) = 1`,
    `G'(t) = -a G(t - tau)`. Piecewise polynomial, like `_steps_solution`, but the
    unit jump at the origin cannot be carried in the history polynomial, so the
    first interval is written down directly (`G' = 0` there, hence `G = 1`)."""
    from numpy.polynomial import Polynomial as _P
    a, tau, T = float(a), float(tau), float(T)
    segs = []
    for k in range(int(np.ceil(T / tau))):
        lo, hi = k * tau, min((k + 1) * tau, T)
        if k == 0:
            segs.append((lo, hi, _P([1.0])))
            continue
        anti = (-a * segs[k - 1][2](_P([-tau, 1.0]))).integ()
        segs.append((lo, hi, anti - anti(lo) + float(segs[-1][2](lo))))
    return segs


def _eval_pw(segs, t):
    for lo, hi, p in segs:
        if lo - 1e-12 <= t <= hi + 1e-12:
            return float(p(t))
    raise ValueError(f"{t} outside {segs[0][0]}..{segs[-1][1]}")


def sdde_additive_moments(T, a=1.0, tau=0.25, sigma=0.4, X0=1.0):
    """Exact terminal moments of the linear stochastic delay equation

        dX(t) = -a X(t - tau) dt + sigma dW(t),    X(t) = X0 on [-tau, 0].

    The delay is in the drift and the noise is additive, so the solution is Gaussian
    and both moments follow from the deterministic delay equation:

        E[X(t)]   solves  m'(t) = -a m(t - tau),  m = X0 on [-tau, 0]
        Var[X(t)] = sigma^2 int_0^t G(u)^2 du

    with `G` the fundamental solution. Both are piecewise polynomial by the method of
    steps, so this is closed-form truth and not a reference: no Monte Carlo, no time
    step, no standard error. Cross-checked against a direct `dt = 2e-4` simulation of
    the equation at 400 000 paths: the mean within 0.67 standard errors, the variance
    to 0.040% against a 0.224% Monte-Carlo spread.

    What makes the entry a discriminator is that `tau / dt` is **not** an integer at
    the graded step (0.25 / 0.04 = 6.25), so `X(t - tau)` never sits on the grid and
    the interpolation of the delayed value is part of the scheme. Measured at the
    graded step, as relative error of the variance: nearest-grid-point lookup 1.29%,
    linear interpolation 2.54%, last-point-at-or-before 6.45% -- and the trapezoid
    rule on the delay term (both of whose endpoints are history, so no predictor is
    needed) with linear interpolation, 0.026%. The gate sits between them.
    """
    from numpy.polynomial import Polynomial as _P
    mean_segs = _steps_solution(a, tau, T, _P([float(X0)]))
    g_segs = _steps_fundamental(a, tau, T)
    var = 0.0
    for lo, hi, p in g_segs:
        if lo >= float(T):
            break
        q = (p * p).integ()
        var += float(q(min(hi, float(T))) - q(lo))
    return {"mean": _eval_pw(mean_segs, float(T)),
            "variance": float(sigma) ** 2 * var}


# --------------------------------------------------------------------------- #
# win-candidates-5: jump diffusion with shifted-Beta log-jumps (V1, V5, U2)
# --------------------------------------------------------------------------- #
#
# One base process and one truth engine serve three entries, which is the whole
# economy of the batch: a win candidate, its forced-failure twin and the negative
# control differ only in `lam * T` and in the strike.
#
#     dX = mu X dt + sigma X dW + X_{t-} (e^J - 1) dN,     X(0) = X0
#     dA =                                     J dN,       A(0) = Y0
#
# with N a Poisson process of intensity `lam` and the log-jumps J i.i.d. on
# [lo, lo + scale], distributed as `lo + scale * Beta(a, b)`. The jump sizes are
# bounded away from zero and strictly positive, so every jump pushes X up; A is
# the running total of the log-jumps, carried as a second component so the moments
# route recomputes the sample moments from `terminal_paths` rather than scoring the
# solver's own report (verify.py's `d == 1` branch says so explicitly).
#
# The terminal law is exact:  X(T) = X0 exp( (mu - sigma^2/2) T + sigma W(T) + A(T) ),
# W(T) independent of A(T), and A(T) - Y0 a compound Poisson sum. So the base is
# **exactly samplable** and nothing here lives on the discretisation-bias axis --
# the design rule the three non-affine bases of docs/win-candidates-5/PROPOSAL.md
# §2d failed, where Euler's tail bias at the graded step swamped the estimator
# lever by 1.1x against 12.6x.
#
# What is *not* in closed form is the graded quantity, the hinge mean
# E[(X(T) - K)+]. Merton's series is unavailable: it needs Gaussian log-jumps so
# that the n-jump law is again lognormal. An n-fold convolution of shifted Beta
# densities has no closed form, so the exact route has to be **invented** (a
# Poisson series over the jump count, the Gaussian integrated out in closed form at
# a fixed jump sum, and the jump-sum law by convolution quadrature) rather than
# **recalled** -- K7 of the kill screen, and the difference between C2, which
# survived, and C1, whose closed form a single draw remembered.

_JUMP_BETA_CACHE: dict = {}


def _jump_sum_densities(h, nmax, lo, scale, a, b):
    """Densities of ``S_n = sum_{i<=n} J_i`` for ``n = 1..nmax`` on a uniform grid of
    width ``h``, by repeated direct convolution.

    Returned as ``({n: density}, {n: grid})``. The one-jump density is renormalised
    so that the *quadrature* integrates to one -- the correction is the rectangle
    rule's own O(h^2) error, not a change to the law, and without it the
    renormalisation error compounds geometrically in ``n``. Beta(2, 5) vanishes at
    both endpoints, so the integrand is continuous with continuous support and the
    rule is clean second order in ``h``; that is what makes the Richardson step in
    ``jump_beta_hinge`` sound, and it is measured there.
    """
    from scipy.stats import beta as _beta
    g1 = np.arange(lo, lo + scale + h / 2, h)
    d1 = _beta.pdf((g1 - lo) / scale, a, b) / scale
    d1 = d1 / (d1.sum() * h)
    dens, grids = {1: d1}, {1: g1}
    for n in range(2, int(nmax) + 1):
        dens[n] = np.convolve(dens[n - 1], d1) * h
        grids[n] = np.arange(dens[n].size) * h + n * lo
    return dens, grids


def _hinge_given_jumps(shift, K, X0, m0, sT):
    """``E[(X0 exp(m0 + shift + sT Z) - K)+]`` for ``Z ~ N(0, 1)`` and ``shift``
    fixed -- the Gaussian integrated out in closed form at a known jump sum.

    This is the Rao-Blackwellisation step, and on its own it is most of the
    estimator margin: conditioning on the jump sum removes the Brownian variance
    from the average entirely instead of sampling it.
    """
    from scipy.stats import norm as _norm
    F = X0 * np.exp(m0 + np.asarray(shift, dtype=float) + 0.5 * sT ** 2)
    d1 = (np.log(F / K) + 0.5 * sT ** 2) / sT
    return F * _norm.cdf(d1) - K * _norm.cdf(d1 - sT)


def _hinge_at(h, K, T, lam, mu, sigma, X0, lo, scale, a, b, nmax):
    import math
    key = ("jsd", h, nmax, lo, scale, a, b)
    if key not in _JUMP_BETA_CACHE:
        _JUMP_BETA_CACHE[key] = _jump_sum_densities(h, nmax, lo, scale, a, b)
    dens, grids = _JUMP_BETA_CACHE[key]
    m0, sT = (mu - 0.5 * sigma ** 2) * T, sigma * math.sqrt(T)
    L = lam * T
    tot = math.exp(-L) * float(_hinge_given_jumps(0.0, K, X0, m0, sT))
    for n in range(1, int(nmax) + 1):
        w = math.exp(-L) * L ** n / math.factorial(n)
        if w < 1e-18:
            break
        tot += w * float(np.sum(dens[n] * _hinge_given_jumps(grids[n], K, X0, m0, sT)) * h)
    return tot


def jump_beta_hinge(T, K, lam=0.30, mu=0.03, sigma=0.20, X0=1.0,
                    lo=0.15, scale=0.65, a=2.0, b=5.0, nmax=24,
                    h=2e-4, richardson=True):
    """``E[(X(T) - K)+]`` for the shifted-Beta jump diffusion above, exactly.

    Three steps, none of which is a recalled formula:

    1. enumerate the jump count ``N = n`` with its exact Poisson weight, truncated at
       ``nmax`` (the omitted tail is below 1e-14 at both intensities used);
    2. at a fixed jump sum the terminal law is lognormal, so the Brownian average is
       done in closed form (``_hinge_given_jumps``);
    3. average that over the law of ``S_n`` by convolution quadrature, Richardson
       extrapolated from ``2h`` to ``h`` because the rule is second order.

    Resolution, measured 2026-12-12 at ``nmax = 24`` by halving ``h`` three times:
    the relative change is 1.10e-06 from h = 4e-4 to 2e-4 and 2.75e-07 from 2e-4 to
    1e-4 -- a ratio of 4.0, which is the second order the Richardson step assumes,
    and which puts the extrapolated value's own error near 1e-08. The tightest gate
    any of the three entries carries is 2%, so the truth resolves the graded quantity
    about a million times finer than the gate it is graded against (design rule R6
    asked for a hundred).

    Independently validated against simulation rather than against itself: at
    ``lam T = 0.30`` the series agrees with a 20-million-path direct sample of the
    exact law to 1.1e-03, 2.2e-03 and 5.2e-03 at K = 1.6, 2.2 and 2.8, which is that
    sample's own standard error at each strike and grows with the strike as it must
    (docs/win-candidates-5/probes/probe_jump2.py).
    """
    args = (K, T, lam, mu, sigma, X0, lo, scale, a, b, nmax)
    fine = _hinge_at(h, *args)
    if not richardson:
        return float(fine)
    coarse = _hinge_at(2.0 * h, *args)
    return float(fine + (fine - coarse) / 3.0)


def jump_beta_moments(T, lam=0.30, mu=0.03, sigma=0.20, X0=1.0, Y0=0.0,
                      lo=0.15, scale=0.65, a=2.0, b=5.0):
    """Exact terminal moments of ``(X, A)`` for the shifted-Beta jump diffusion.

    Both components are closed form, which is deliberate: these four gates are the
    batch's **"the bias axis is closed" control**. Every solver that samples or
    integrates the process correctly should pass them, whatever its estimator, so a
    FAIL here says the entry is miscalibrated rather than hard, and the whole
    discriminating content sits in the functional.

    ``A(T) = Y0 + sum_{i<=N} J_i`` is a compound Poisson sum, so
    ``E[A] = Y0 + lam T E[J]`` and ``Var[A] = lam T E[J^2]`` exactly. For ``X``,
    ``W(T)`` and ``A(T)`` are independent, so

        E[X(T)]   = X0 exp( mu T + lam T (M_J(1) - 1) )
        E[X(T)^2] = X0^2 exp( (2 mu - sigma^2) T + 2 sigma^2 T + lam T (M_J(2) - 1) )

    with ``M_J(u) = E[e^{uJ}] = e^{u lo} 1F1(a; a+b; u scale)`` the moment generating
    function of the shifted Beta jump -- a confluent hypergeometric function, which
    is why the *moments* are available in closed form while the hinge is not.

    ``X0`` and ``Y0`` are exposed as parameters, not baked in, so that
    ``verify.sde_vacuity_table`` can introspect them and test rule 6 against both
    components' initial conditions rather than taking non-vacuity on trust.
    """
    import math

    from scipy.special import hyp1f1

    T, L = float(T), float(lam) * float(T)
    mB = a / (a + b)
    m2B = a * (a + 1.0) / ((a + b) * (a + b + 1.0))
    m1J = lo + scale * mB
    m2J = lo ** 2 + 2.0 * lo * scale * mB + scale ** 2 * m2B

    def mgf(u):
        return math.exp(u * lo) * float(hyp1f1(a, a + b, u * scale))

    EX = X0 * math.exp(mu * T + L * (mgf(1.0) - 1.0))
    EX2 = X0 ** 2 * math.exp((2.0 * mu - sigma ** 2) * T + 2.0 * sigma ** 2 * T
                             + L * (mgf(2.0) - 1.0))
    return {"mean_X": float(EX), "variance_X": float(EX2 - EX ** 2),
            "mean_Y": float(Y0 + L * m1J), "variance_Y": float(L * m2J)}


def jump_beta_logchf(u, T, lam=0.30, mu=0.03, sigma=0.20, X0=1.0,
                     lo=0.15, scale=0.65, a=2.0, b=5.0):
    """``E[exp(i u log X(T))]`` for the shifted-Beta jump diffusion, in closed form.

    The Levy-Khintchine exponent of the compound Poisson part is
    ``lam T (phi_J(u) - 1)`` with ``phi_J(u) = e^{i u lo} 1F1(a; a+b; i u scale)``,
    the characteristic function of the shifted Beta jump -- the same confluent
    hypergeometric that gives the moments. ``u`` may be complex: the jumps are
    bounded, so every exponential moment exists and the function is entire in ``u``.
    """
    from scipy.special import hyp1f1
    T = float(T)
    u = np.asarray(u, dtype=complex)
    pj = np.exp(1j * u * lo) * hyp1f1(a, a + b, 1j * u * scale)
    return np.exp(1j * u * (np.log(X0) + (mu - 0.5 * sigma ** 2) * T)
                  - 0.5 * sigma ** 2 * T * u ** 2 + lam * T * (pj - 1.0))


def jump_beta_hinge_fourier(T, K, alpha=1.5, cuts=(0.0, 5.0, 20.0, 80.0, 400.0),
                            **kw):
    """``E[(X(T) - K)+]`` by Carr-Madan inversion of ``jump_beta_logchf``.

    The **independent** truth route, and the reason the entries can carry a gate as
    tight as a few parts in a million. It shares no quadrature, no grid and no code
    path with the Poisson-series engine in ``jump_beta_hinge``: that one enumerates
    the jump count and convolves densities on a uniform grid, this one integrates a
    damped characteristic function along the real line.

    Measured 2026-12-12, the two agree to 4.0e-13 relative at ``lam T = 0.30,
    K = 2.2`` and 3.4e-13 at ``lam T = 1.5, K = 2.2``, and the inversion is
    independent of the damping parameter ``alpha`` over 0.75 to 4.0 to 3e-15 -- which
    is the check that matters, since a wrong contour would move with ``alpha``.
    Agreement is 1.4e-10 as deep as ``K = 12``, where the hinge itself is 3.3e-07.

    No discounting is applied and ``X`` is not a martingale here (the drift is
    uncompensated), which the inversion does not require: it needs only that
    ``E[X(T)^{1+alpha}]`` be finite, and the jumps are bounded.
    """
    import math

    from scipy.integrate import quad

    k = math.log(float(K))

    def integrand(v):
        u = v - 1j * (alpha + 1.0)
        den = alpha ** 2 + alpha - v ** 2 + 1j * (2.0 * alpha + 1.0) * v
        return float(np.real(np.exp(-1j * v * k)
                             * jump_beta_logchf(u, T, **kw) / den))

    tot = 0.0
    for lo_, hi_ in zip(cuts[:-1], cuts[1:], strict=True):
        tot += quad(integrand, lo_, hi_, limit=400, epsabs=1e-16, epsrel=1e-13)[0]
    return float(math.exp(-alpha * k) / math.pi * tot)


# --------------------------------------------------------------------------- #
# win-candidates-12: the same process and a payoff a polynomial CAN follow      #
# --------------------------------------------------------------------------- #
#
# R1 reuses V5's process (`sde_jump_series_common`) without changing one parameter
# and replaces only the payoff: the hinge `(X(T) - K)+` becomes a *probit*
# `Phi(sharp (log X(T) - log K))`, a smoothed digital whose sharpness is a dial.
#
# The entry exists to be bypassed, and the bypass is measured before it is written
# (docs/win-candidates-12/BUILD.md). Its point is the one thing eleven batches have
# not tested: every published win compares the pipeline against *what a one-shot
# draw wrote*, never against the best estimator the author knows of. Here the
# author knows a better one -- a polynomial control variate in the jump sum, with
# exact raw moments, degree chosen out of sample -- and has measured how much
# better.
#
# Two properties of this family make the bypass work, and both are measured rather
# than asserted:
#
#   * the jump sum has **compact support** (`S_n` lives on `[n lo, n (lo + scale)]`)
#     and the conditional expectation is analytic on it, so polynomial
#     approximation converges geometrically in the degree -- there is no tail for
#     a polynomial to get wrong;
#   * the probit's conditional expectation is *flatter in the conditioning scalar*
#     than the hinge's. `CV(g) = sd(g)/E[g]` under the law of the jump sum falls
#     2.771 -> 0.737 from the hinge to `sharp = 2` at this intensity, and that
#     coefficient is what a control variate removes.
#
# The sharpness is not free. Across the sweep in docs/smooth-payoff-bypass, the
# implementable two-fold degree rule beats V5's deepest authored rung by
# 6.5e+07x at `sharp = 0.5` and 4.6e+04x at `sharp = 1` -- both useless, because
# the first lands at the double-precision floor and the second within three
# decades of it, so neither can be graded against any truth engine. At `sharp = 4`
# and above the lever wins again (0.057x, 0.109x) and there is no bypass to test.
# `sharp = 2` is the one setting where the bypass is both **real** and
# **resolvable**: 4.3e-07 against a truth good to 3.0e-14, a factor of 1.4e+07 of
# headroom.
#
# Those sweep figures are the PROBE's, over 48 seeds, and the probe is a standalone
# reimplementation that declared its own truth floor at 1e-7 -- ten million times too
# conservative, as the authorability check measured against the inversion route. The
# PUBLISHED ladder is the harness-graded one at the 16 shared seeds
# (docs/win-candidates-12/ref_seed_study.json), and the bypass there is LARGER than
# the probe's 20.6x: the implementable rule is 82.123x past the deepest authored rung
# (15/16, p = 0.00052), and the same rule composed WITH that rung rather than
# substituted for it is 38948.424x (16/16, p = 0.00003).
#
# The truth is computed by two routes that share no grid, no quadrature and no
# special function, and the second rests on an identity this repository derived
# rather than recalled:
#
#     E[Phi(sharp (log X(T) - log K))] = P(log Xtilde(T) > log K),
#     sigmatilde^2 T = sigma^2 T + 1 / sharp^2
#
# because `Phi(y) = P(W <= y)` for an independent `W ~ N(0, 1)`, so the probit
# expectation is `P(log X - W/sharp >= log K)` and `sigma sqrt(T) Z - W/sharp` is a
# single Gaussian. **A probit payoff is a digital on a variance-inflated process.**
# That is what makes a Gil-Pelaez inversion of the closed-form characteristic
# function available as the independent route, and it is also a lever in its own
# right: a solver who finds it prices the entry by one-dimensional inversion.


def _probit_given_jumps(shift, K, X0, m0, s_eff):
    """``E[Phi(sharp (log X(T) - log K)) | S_N = shift]``, in closed form.

    The probit-of-a-Gaussian reduction, applied conditionally: at a fixed jump sum
    the log-price is Gaussian, so the probit expectation is a probit of the
    standardised mean with the two variances added. ``s_eff`` is
    ``sqrt(sigma^2 T + 1/sharp^2)`` and carries the whole dependence on ``sharp``.
    """
    import math

    from scipy.stats import norm as _norm
    z = (math.log(X0) + m0 + np.asarray(shift, dtype=float) - math.log(K)) / s_eff
    return _norm.cdf(z)


def _probit_at(h, K, T, lam, mu, sigma, X0, lo, scale, a, b, nmax, sharp):
    import math
    key = ("jsd", h, nmax, lo, scale, a, b)
    if key not in _JUMP_BETA_CACHE:
        _JUMP_BETA_CACHE[key] = _jump_sum_densities(h, nmax, lo, scale, a, b)
    dens, grids = _JUMP_BETA_CACHE[key]
    m0 = (mu - 0.5 * sigma ** 2) * T
    s_eff = math.sqrt(sigma ** 2 * T + 1.0 / sharp ** 2)
    L = lam * T
    tot = math.exp(-L) * float(_probit_given_jumps(0.0, K, X0, m0, s_eff))
    for n in range(1, int(nmax) + 1):
        w = math.exp(-L) * L ** n / math.factorial(n)
        if w < 1e-18:
            break
        tot += w * float(np.sum(dens[n]
                                * _probit_given_jumps(grids[n], K, X0, m0, s_eff)) * h)
    return tot


def jump_beta_probit(T, K, sharp=2.0, lam=1.50, mu=0.03, sigma=0.20, X0=1.0,
                     lo=0.15, scale=0.65, a=2.0, b=5.0, nmax=24,
                     h=2e-4, richardson=True):
    """``E[Phi(sharp (log X(T) - log K))]`` for the shifted-Beta jump diffusion.

    The series route: the same three steps as ``jump_beta_hinge`` -- enumerate the
    jump count with its exact Poisson weight, integrate the Brownian motion out in
    closed form at a fixed jump sum, average over the jump-sum law by convolution
    quadrature, Richardson extrapolated from ``2h`` because the rule is second
    order -- with only the inner closed form changed.

    Resolution, measured 2026-12-28 against the independent inversion route at
    ``lam T = 1.5, K = 2.2``: the raw rule at ``h = 2e-4`` is 1.15e-07 and the
    Richardson step takes it to **3.04e-14**, with the observed order of the raw rule
    at 2.00 over every halving from 1.6e-3 to 5e-5. Below about 3e-14 the extrapolated
    value stops converging and starts jittering -- 3.04e-14 at h = 2e-4, 5.75e-14 at
    1e-4, 4.11e-14 at 5e-5 -- because that is double precision on a quantity of order
    0.33, not a property of the rule. Taking ``h`` finer than the default buys nothing. The gate this entry carries is 2.5%, so the truth resolves the
    graded quantity about 6e+11 times finer than the gate -- which this entry needs
    far more than its predecessors, because the estimator it is built to be beaten
    by reaches 5.1e-07.
    """
    args = (K, T, lam, mu, sigma, X0, lo, scale, a, b, nmax, sharp)
    fine = _probit_at(h, *args)
    if not richardson:
        return float(fine)
    coarse = _probit_at(2.0 * h, *args)
    return float(fine + (fine - coarse) / 3.0)


def jump_beta_probit_inversion(T, K, sharp=2.0, sigma=0.20,
                               cuts=(0.0, 5.0, 20.0, 80.0, 400.0, 2000.0), **kw):
    """``E[Phi(sharp (log X(T) - log K))]`` by Gil-Pelaez inversion -- the
    **independent** route.

    Uses the variance-inflation identity in this section's header to turn the
    probit expectation into the survival probability of the same process with
    ``sigma^2 T`` replaced by ``sigma^2 T + 1/sharp^2``, then inverts the
    closed-form characteristic function:

        P(Y > k) = 1/2 + (1/pi) Int_0^inf Re[e^{-i u k} phi_Y(u) / (i u)] du

    It shares nothing with ``jump_beta_probit``: no grid, no convolution, no Beta
    density, and the confluent hypergeometric appears only here. Measured
    2026-12-28, the two agree to **4.11e-14** relative at ``sharp = 2`` and to
    between 1.01e-14 and 8.24e-14 over ``sharp`` in [0.5, 8]; the inversion is
    independent of its truncation (400 -> 2000) to 2e-15.

    The identity is itself checked, not assumed: at zero jumps both sides are
    closed form and agree to 5.6e-16, and the inversion reproduces the hinge's
    frozen literal through the same characteristic function to 2.1e-15.
    """
    import math as _math

    from scipy.integrate import quad

    T = float(T)
    sigma_eff = _math.sqrt(sigma ** 2 * T + 1.0 / float(sharp) ** 2) / _math.sqrt(T)
    # `jump_beta_logchf` builds its drift as `(mu - sigma^2/2) T` from the `sigma`
    # it is handed, so inflating the variance would silently move the drift too.
    # `mu_eff` holds `m0` fixed at the ORIGINAL sigma, which is what the identity
    # asks for: only the Brownian variance is inflated. The first version of this
    # function omitted the compensation and disagreed with the series route by
    # 23% at `sharp = 2` -- caught by the cross-route check, not by inspection.
    mu = float(kw.pop("mu", 0.03))
    mu_eff = mu - 0.5 * sigma ** 2 + 0.5 * sigma_eff ** 2
    k = _math.log(float(K))

    def integrand(v):
        if v == 0.0:
            return 0.0
        return float(np.real(np.exp(-1j * v * k)
                             * jump_beta_logchf(v, T, mu=mu_eff, sigma=sigma_eff, **kw)
                             / (1j * v)))

    tot = 0.0
    for lo_, hi_ in zip(cuts[:-1], cuts[1:], strict=True):
        tot += quad(integrand, lo_, hi_, limit=400, epsabs=1e-17, epsrel=1e-13)[0]
    return float(0.5 + tot / _math.pi)


# --------------------------------------------------------------------------- #
# win-candidates-6: piecewise-constant volatility with a continuous latent      #
# --------------------------------------------------------------------------- #
#
# The batch-5 entries put the margin on a *discrete* latent: the Poisson count is
# exactly summable, so enumerating it with exact weights removes that part of the
# variance outright. This entry asks the question batch 5 left open
# (docs/why-the-pipeline-wins.md §7.2): does the same margin survive when the only
# latent is **continuous**, so there is nothing to enumerate and the law of the
# quantity that matters has to be *built* rather than summed?
#
# The process is GBM whose volatility is piecewise constant on `n_seg` equal
# subintervals, taking an i.i.d. draw `s(theta_k)` on each. Two consequences fix
# the shape of the entry:
#
#   * the terminal law is exactly samplable (one Gaussian per segment, or a single
#     Gaussian with total variance `V`), so there is no bias axis to escape through
#     and substepping buys a solver nothing;
#   * `X(T)` depends on the path only through `V = integral of sigma^2`, so the
#     hinge is `E[ BS(sqrt(V)) ]` -- and the law of `V` is an `n_seg`-fold
#     convolution of a transformed Kumaraswamy with **no closed form**, which is the
#     continuous counterpart of batch 5's Beta convolution.
#
# The measured ladder (docs/win-candidates-6/probes/final.py, 24 paired seeds) is
# the entry's whole case: the direct average is 0.81% median, integrating the
# terminal Gaussian out in closed form -- `references/sde_manual.md` rule 0b, the
# one lever the manual names -- earns 13.5x, Latin-hypercube stratification of the
# latents another 2.2x, and *building the law of V by convolution and stratifying it*
# a further 92.5x, at which point the error is limited by the grid the builder chose
# rather than by sampling. So the available margin above the named reflex is 92.5x
# and the step that carries it is the one the manual does not mention.


def _volmix_nodes(a=2.0, b=5.0, nq=60):
    """Gauss-Legendre nodes on (0, 1) carrying the latent's density as weight.

    The latent has density ``a b x^(a-1) (1 - x^a)^(b-1)`` -- Kumaraswamy, chosen
    over Beta because its CDF and quantile are elementary, so *stratifying* it needs
    no special function the solver sandbox lacks (``scipy`` is blocked there). The
    difficulty of the entry is meant to be in noticing that the latent is worth
    stratifying, not in being able to.
    """
    x, w = np.polynomial.legendre.leggauss(int(nq))
    th = 0.5 * (x + 1.0)
    dens = a * b * th ** (a - 1.0) * (1.0 - th ** a) ** (b - 1.0)
    return th, 0.5 * w * dens


def _volmix_bs_call(F, K, v):
    """``E[(F e^{v Z - v^2/2} - K)^+]`` elementwise, with ``v = 0`` allowed."""
    from scipy.special import ndtr
    F, K, v = np.broadcast_arrays(np.asarray(F, float), np.asarray(K, float),
                                  np.asarray(v, float))
    out = np.maximum(F - K, 0.0).astype(float)
    ok = v > 0.0
    if np.any(ok):
        d1 = (np.log(F[ok] / K[ok]) + 0.5 * v[ok] ** 2) / v[ok]
        out[ok] = F[ok] * ndtr(d1) - K[ok] * ndtr(d1 - v[ok])
    return out


def _volmix_atoms(s2, w, k):
    """Weighted atoms of ``s2_1 + ... + s2_k`` on the quadrature grid."""
    A, wA = s2.copy(), w.copy()
    for _ in range(int(k) - 1):
        A = (A[:, None] + s2[None, :]).ravel()
        wA = (wA[:, None] * w[None, :]).ravel()
    return A, wA


def volmix_hinge(T, K, n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0,
                 mu=0.03, X0=1.0, nq=60):
    """``E[(X(T) - K)^+]`` for the piecewise-constant-volatility mixture.

    Route A, and the entry's reference value. ``X(T)`` depends on the segment
    volatilities only through ``V = dseg * sum_k s(theta_k)^2``, so conditioning on
    the latents gives Black-Scholes exactly and the whole quantity is an ``n_seg``
    dimensional integral of a smooth integrand against the latent density --
    evaluated here as a product-rule tensor, which converges spectrally.

    Validated at the entry's parameters over node counts 40, 50, 60, 70 and 80: the
    spread is 3.6e-14 relative. ``volmix_hinge_convolution`` reproduces it to 7.1e-12
    by a different algorithm, and a 20 million path conditional-MC sample lands 0.52
    of its own standard error away.
    """
    dseg = float(T) / int(n_seg)
    th, w = _volmix_nodes(a, b, nq)
    s2 = (s_lo + (s_hi - s_lo) * th) ** 2
    A, wA = _volmix_atoms(s2, w, int(n_seg) - 1)
    F = X0 * np.exp(mu * float(T))
    tot = 0.0
    for i in range(len(s2)):
        tot += float(w[i] * np.sum(wA * _volmix_bs_call(
            F, K, np.sqrt(dseg * (A + s2[i])))))
    return tot


def volmix_v_law(T, n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0, ng=1 << 22):
    """Density and CDF of ``V`` on a uniform grid, by FFT convolution.

    The one-segment law of ``u = dseg s(theta)^2`` follows from the latent density by
    change of variables; ``V`` is the ``n_seg``-fold convolution. This is the object
    a solver has to build to stratify ``V`` itself, and the reason the entry's lever
    is *invention* rather than recall: there is no closed form for the convolution.
    """
    dseg = float(T) / int(n_seg)
    lo1, hi1 = dseg * s_lo ** 2, dseg * s_hi ** 2
    grid = np.linspace(0.0, int(n_seg) * (hi1 - lo1) + (hi1 - lo1), int(ng),
                       endpoint=False)
    h = grid[1] - grid[0]
    u = grid + lo1
    ins = (u >= lo1) & (u <= hi1)
    uu = u[ins]
    th = (np.sqrt(uu / dseg) - s_lo) / (s_hi - s_lo)
    f1 = np.zeros(int(ng))
    thc = np.clip(th, 1e-15, 1.0 - 1e-15)
    f1[ins] = (a * b * thc ** (a - 1.0) * (1.0 - thc ** a) ** (b - 1.0)
               / (2.0 * (s_hi - s_lo) * np.sqrt(dseg * uu)))
    f1 /= f1.sum() * h
    f = np.fft.irfft(np.fft.rfft(f1) ** int(n_seg), n=int(ng)) * h ** (int(n_seg) - 1)
    f = np.maximum(f, 0.0)
    f /= f.sum() * h
    support = grid + int(n_seg) * lo1
    cdf = np.cumsum(f) * h
    return support, f, cdf / cdf[-1], h


def volmix_hinge_convolution(T, K, n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0,
                             mu=0.03, X0=1.0, ng=1 << 22):
    """Route C: the same hinge as a one-dimensional integral against ``V``'s density.

    Independent of :func:`volmix_hinge` in algorithm, not just in node placement --
    FFT convolution and a Riemann sum where route A is a product quadrature rule --
    so agreement between the two is evidence about the answer rather than about one
    rule's convergence. It is first-order in the grid spacing and therefore a
    *check*, not the reference: at ``ng = 2^23`` it agrees to 7.1e-12.
    """
    support, f, _cdf, h = volmix_v_law(T, n_seg, s_lo, s_hi, a, b, ng)
    F = X0 * np.exp(mu * float(T))
    return float(np.sum(f * _volmix_bs_call(
        F, K, np.sqrt(np.maximum(support, 0.0))))) * h


def volmix_moments(T, n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0,
                   mu=0.03, X0=1.0, Y0=0.0, nq=400):
    """Terminal moments of ``(X, V)`` for the volatility mixture.

    As in batch 5 these four gates are the *"the bias axis is closed"* control:
    every solver that samples or discretises the process correctly should pass them
    whatever estimator it picks, so a FAIL here reports a miscalibrated entry rather
    than a hard one, and all the discriminating content sits in the functional.

    ``E[X(T)] = X0 e^{mu T}`` exactly, because the volatility is independent of the
    Brownian motion and enters ``X`` only through ``-V/2 + sqrt(V) Z``. The second
    moment is ``X0^2 e^{2 mu T} E[e^V]``, and ``V`` is a sum of ``n_seg`` i.i.d.
    terms, so ``E[e^V] = E[e^{dseg s(theta)^2}]^{n_seg}`` -- a one-dimensional
    integral of an analytic integrand, converged here to 1e-13 over node counts 200,
    400 and 800 rather than written in closed form, because ``s(theta)^2`` is affine
    in ``theta`` *and* in ``theta^2`` and no elementary moment generating function
    covers both. ``V``'s own two moments are closed form in the latent's moments.

    ``Y0`` is the integrated variance's initial value and is exposed, with ``X0``,
    so that ``verify.sde_vacuity_table`` can introspect both components' initial
    conditions instead of taking non-vacuity on trust.
    """
    import math

    T = float(T)
    n_seg = int(n_seg)
    dseg = T / n_seg
    ds = s_hi - s_lo

    def th_mom(n):
        return b * math.exp(math.lgamma(1.0 + n / a) + math.lgamma(b)
                            - math.lgamma(1.0 + n / a + b))

    m1, m2, m3, m4 = (th_mom(k) for k in (1, 2, 3, 4))
    Es2 = s_lo ** 2 + 2.0 * s_lo * ds * m1 + ds ** 2 * m2
    Es4 = (s_lo ** 4 + 4.0 * s_lo ** 3 * ds * m1 + 6.0 * s_lo ** 2 * ds ** 2 * m2
           + 4.0 * s_lo * ds ** 3 * m3 + ds ** 4 * m4)

    th, w = _volmix_nodes(a, b, nq)
    mgf1 = float(np.sum(w * np.exp(dseg * (s_lo + ds * th) ** 2)))

    EX = X0 * math.exp(mu * T)
    EX2 = X0 ** 2 * math.exp(2.0 * mu * T) * mgf1 ** n_seg
    EV = Y0 + n_seg * dseg * Es2
    VarV = n_seg * dseg ** 2 * (Es4 - Es2 ** 2)
    return {"mean_X": float(EX), "variance_X": float(EX2 - EX ** 2),
            "mean_Y": float(EV), "variance_Y": float(VarV)}


# --------------------------------------------------------------------------
# win-candidates-7: the two-latent conditional
#
# The model is `win-candidates-6`'s exactly -- same GBM, same four quarters, same
# Kumaraswamy(2,5) latent, so `volmix_moments` is reused verbatim and the moment axis
# of the two entries is identical. The ONE thing that changes is the graded payoff:
#
#   L1 : (X(T) - K)^+               -> conditional expectation is BS(V),  V = A + B
#   M1 : w(A) * (X(T) - K)^+        -> conditional expectation is w(A) * BS(A + B)
#
# with A the first-half integrated variance, B the second-half, and w(A) =
# exp(-A/a0). The conditional expectation is therefore a function of TWO scalars that
# do not collapse into one: stratifying V leaves w(A) varying inside every stratum,
# and stratifying A leaves BS(A+B) varying. That is the property under test, and it
# is why an exchange or forward-start payoff would not do -- Margrabe collapses those
# back to a single variance.
# --------------------------------------------------------------------------


def _vdamp_half_atoms(T, n_seg, s_lo, s_hi, a, b, nq):
    """Weighted atoms of the half-horizon integrated variance ``A``.

    ``A`` and ``B`` are i.i.d. sums of ``n_seg // 2`` i.i.d. segment variances, so one
    atom set serves both and the whole quantity is a double sum over it.
    """
    dseg = float(T) / int(n_seg)
    th, w = _volmix_nodes(a, b, nq)
    s2 = (s_lo + (s_hi - s_lo) * th) ** 2
    at, wt = _volmix_atoms(s2, w, int(n_seg) // 2)
    return dseg * at, wt


def vdamp_hinge(T, K, a0, n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0,
                mu=0.03, X0=1.0, nq=60):
    """``E[exp(-A/a0) (X(T) - K)^+]``, the variance-damped call. Route A.

    The entry's reference value. Conditioning on the segment volatilities makes the
    terminal law lognormal, so the quantity is a smooth integral of
    ``exp(-a/a0) * BS(a + b)`` against the product of two copies of the half-variance
    law -- evaluated as a product-rule tensor, which converges spectrally because the
    damping factor is analytic in the latents.

    Validated at the entry's parameters over node counts 40, 50, 60, 70 and 80: the
    spread is 2.9e-14 relative. ``vdamp_hinge_convolution`` reproduces it to 4.4e-09
    by a different algorithm (FFT self-convolution plus a midpoint rule, converging at
    second order in the rebinning), and a 20 million path conditional-MC sample lands
    inside one standard error.
    """
    at, wt = _vdamp_half_atoms(T, n_seg, s_lo, s_hi, a, b, nq)
    F = X0 * np.exp(mu * float(T))
    damp = np.exp(-at / float(a0))
    tot = 0.0
    for i in range(len(at)):                      # chunk over A to bound memory
        tot += float(wt[i] * damp[i] * np.sum(wt * _volmix_bs_call(
            F, K, np.sqrt(at[i] + at))))
    return tot


def vdamp_half_law(T, n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0, ng=1 << 20):
    """Cell masses and centroids of ``A``, by FFT self-convolution of the segment law.

    Independent of :func:`vdamp_hinge`'s quadrature: the segment-variance CDF is
    obtained by transforming the latent's Kumaraswamy CDF and the half sum by
    convolution in the Fourier domain, with no quadrature rule anywhere.
    """
    dseg = float(T) / int(n_seg)
    k = int(n_seg) // 2
    lo, hi = dseg * s_lo ** 2, dseg * s_hi ** 2
    edges = np.linspace(lo, hi, int(ng) + 1)
    th = np.clip((np.sqrt(edges / dseg) - s_lo) / (s_hi - s_lo), 0.0, 1.0)
    p1 = np.diff(1.0 - (1.0 - th ** a) ** b)
    n = 1
    while n < k * int(ng):
        n <<= 1
    pa = np.fft.irfft(np.fft.rfft(p1, n) ** k, n)[: k * int(ng) - (k - 1)]
    pa = np.maximum(pa, 0.0)
    pa /= pa.sum()
    cent = k * lo + (np.arange(len(pa)) + 1.0) * (hi - lo) / int(ng)
    return cent, pa


def vdamp_hinge_convolution(T, K, a0, n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0,
                            mu=0.03, X0=1.0, ng=1 << 20, m=8000):
    """Route B for :func:`vdamp_hinge`: FFT-built half-law, rebinned, then a 2-D sum.

    Shares no step with route A. ``m`` rebins the convolved law onto mass-weighted
    centroids so the outer double sum is tractable; the rebinning error is second
    order in ``m`` and is what sets the 4.4e-09 agreement quoted in `vdamp_hinge`.
    """
    cent, pw = vdamp_half_law(T, n_seg, s_lo, s_hi, a, b, ng)
    edges = np.linspace(cent[0], cent[-1], int(m) + 1)
    idx = np.clip(np.searchsorted(edges, cent, side="right") - 1, 0, int(m) - 1)
    mass = np.bincount(idx, weights=pw, minlength=int(m))
    csum = np.bincount(idx, weights=pw * cent, minlength=int(m))
    ok = mass > 0
    c, p = csum[ok] / mass[ok], mass[ok]
    F = X0 * np.exp(mu * float(T))
    return float(np.sum(p * np.exp(-c / float(a0))
                        * (_volmix_bs_call(F, K, np.sqrt(c[:, None] + c[None, :])) @ p)))


# --------------------------------------------------------------------------
# win-candidates-8: composition depth -- three reductions, one entry
#
# `docs/why-the-pipeline-wins.md` section 7.7 asks for a construction that is
# two-dimensional in the M1 sense AND out of a one-shot's reach, and names two
# directions: more reductions rather than harder ones, and a reduction that is not
# quadrature-shaped. This entry is both at once, built by composing two levers that
# were measured separately in earlier batches rather than by inventing a third:
#
#   R1  condition on the terminal Gaussian          -> Black-Scholes in closed form
#   R2  enumerate N, convolve the Beta jump sum     -> V1's lever (win-candidates-5)
#   R3  split A from B                              -> M1's lever (win-candidates-7)
#
# The process is M1's exactly -- same GBM, same four quarters, same Kumaraswamy(2,5)
# latent, same damping exp(-A/a0) -- with V1's shifted-Beta compound Poisson jump
# multiplied in, at V1's own jump parameters (lo = 0.15, scale = 0.65, Beta(2, 5)).
# Nothing about either lever is new; the entry's content is the *order* in which they
# have to be applied.
#
# Measured over 16 paired seeds at the graded path count
# (docs/win-candidates-8/probes/study.py), as a geometric mean of per-seed ratios
# with an exact two-sided sign test:
#
#   R1 over the direct average                      2.07x   13/16  p = 0.021
#   R2 alone, on top of R1                          5.70x   13/16  p = 0.021
#   R3 alone, on top of R1 (jumps still sampled)    0.55x    6/16  p = 0.455
#   R2 and R3 together                             55.01x   15/16  p = 0.0005
#   R3 given R2                                     9.65x   16/16  p = 0.00003
#   a jittered 2-D grid on the two first-half
#     latents, over R1                           1163.48x   16/16  p = 0.00003
#
# The third row is the measurement. M1's lever applied here *before* the jump layer
# is removed earns nothing -- 0.55x on 6 of 16 seeds is a coin flip, not a gain --
# because the jump sum's variance dominates and splitting the volatility latents
# cannot touch it. The same lever applied *after* earns 9.65x on 16 of 16. A solver
# that finds one reduction gets almost none of the margin, and the order is forced:
# R2 is unavailable without R1, and R3 is worthless without R2.
#
# R2 is the non-quadrature-shaped reduction section 7.7 asked for. Merton's series is
# unavailable (it needs Gaussian log-jumps), an n-fold convolution of shifted Beta
# densities has no closed form, and the jump sum enters through a discrete latent that
# must be *enumerated*, not integrated -- so the reduction is invention, not recall.
# This is the same argument that separated C2, which survived, from C1, whose closed
# form a single draw remembered.
# --------------------------------------------------------------------------

#: V1's jump law verbatim: J = lo + scale * Beta(aj, bj), so `exp(J)` multiplies the
#: terminal price by between 1.16 and 2.23. `lam` is raised from V1's 0.30 so that the
#: jump count carries real variance at the graded path count.
JDAMP_JUMP = {"lam": 0.80, "lo": 0.15, "scale": 0.65, "aj": 2.0, "bj": 5.0}


def jdamp_jump_mgf(t, lo=0.15, scale=0.65, aj=2.0, bj=5.0):
    """``E[e^{t J}]`` for ``J = lo + scale * Beta(aj, bj)``, in closed form.

    Kummer's confluent hypergeometric function is the Beta MGF, so the *moment* gates
    of this entry stay closed form even though the hinge does not. That asymmetry is
    deliberate and is the same one V1 and M1 carry: the moment axis is a control.
    """
    from scipy.special import hyp1f1
    return float(np.exp(t * lo) * hyp1f1(aj, aj + bj, t * scale))


def _cheb_lobatto(n, lo, hi):
    """Chebyshev-Lobatto nodes on ``[lo, hi]``, descending."""
    x = np.cos(np.pi * np.arange(int(n)) / (int(n) - 1))
    return 0.5 * (lo + hi) + 0.5 * (hi - lo) * x


def _bary_eval(xn, fn, x):
    """Barycentric interpolation at Chebyshev-Lobatto nodes (the second form)."""
    n = len(xn)
    wgt = np.ones(n)
    wgt[1::2] = -1.0
    wgt[0] *= 0.5
    wgt[-1] *= 0.5
    x = np.asarray(x, dtype=float)
    num = np.zeros_like(x)
    den = np.zeros_like(x)
    exact = np.full(x.shape, -1, dtype=int)
    for j in range(n):
        d = x - xn[j]
        hit = d == 0.0
        if np.any(hit):
            exact[hit] = j
            d = np.where(hit, 1.0, d)
        t = wgt[j] / d
        num += t * fn[j]
        den += t
    out = num / den
    bad = exact >= 0
    if np.any(bad):
        out[bad] = fn[exact[bad]]
    return out


_JDAMP_CACHE: dict = {}


def jdamp_jump_call(v, K, T=1.0, mu=0.03, X0=1.0, lam=0.80, lo=0.15, scale=0.65,
                    aj=2.0, bj=5.0, h=2e-4, nmax=20):
    """``G(v) = E[(X0 e^{mu T + S_N} e^{sqrt(v) Z - v/2} - K)+]`` at a vector of total
    variances ``v``, by Poisson series over the jump count and direct convolution of
    the shifted-Beta jump law.

    This is reduction R2 in isolation: the discrete latent is enumerated with its exact
    Poisson weight and the jump sum's law is built by convolution quadrature, which is
    second order in ``h`` because Beta(2, 5) vanishes at both endpoints. There is no
    closed form for it at any ``n >= 2``.

    ``nmax`` has to be chosen against the **payoff-weighted** tail, not the probability
    tail, and that is not a detail. At ``lam T = 0.80`` the weight of ``N = 13`` is
    4e-13, but thirteen jumps multiply the price by about ``e^{13 * 0.336} = 81``, so
    truncating there still costs 3.7e-09 relative -- measured. The series is converged
    by ``nmax = 16`` (2.2e-11 from 14, and 16 and 20 agree to 1e-13); ``nmax = 12``,
    the first value used here, left an error a thousand times larger than route A's
    own quadrature spread and was caught only by a probe that happened to pass 14.
    V1's ``jump_beta_hinge`` is safe for the same reason in reverse: it runs at
    ``nmax = 24`` with ``lam T = 0.30``.
    """
    import math
    key = ("jsd", h, nmax, lo, scale, aj, bj)
    if key not in _JDAMP_CACHE:
        _JDAMP_CACHE[key] = _jump_sum_densities(h, nmax, lo, scale, aj, bj)
    dens, grids = _JDAMP_CACHE[key]
    v = np.asarray(v, dtype=float)
    F = X0 * math.exp(mu * float(T))
    L = float(lam) * float(T)
    sv = np.sqrt(v)
    out = math.exp(-L) * _volmix_bs_call(F, K, sv)
    for n in range(1, int(nmax) + 1):
        wn = math.exp(-L) * L ** n / math.factorial(n)
        if wn < 1e-20:
            break
        Fs = F * np.exp(grids[n])
        bs = _volmix_bs_call(Fs[:, None], K, sv[None, :])
        out = out + wn * (dens[n] @ bs) * h
    return out


def jdamp_jump_call_fourier(v, K, T=1.0, mu=0.03, X0=1.0, lam=0.80, lo=0.15,
                            scale=0.65, aj=2.0, bj=5.0, nfft=1 << 16, eta=0.02,
                            alpha=1.5):
    """Route B for :func:`jdamp_jump_call`: Carr-Madan inversion of the exact
    characteristic function, which shares no step with the convolution route.

    ``phi_S(u) = exp(lam T (phi_J(u) - 1))`` with ``phi_J(u) = e^{i u lo} 1F1(aj,
    aj + bj, i u scale)`` -- the jump sum's *characteristic* function is closed form
    even though its density is not, which is exactly why this is an independent check
    and not a second spelling of the same computation.
    """
    import math

    from scipy.special import hyp1f1
    v = np.atleast_1d(np.asarray(v, dtype=float))
    F = X0 * math.exp(mu * float(T))
    L = float(lam) * float(T)
    u = eta * np.arange(int(nfft))
    out = np.empty_like(v)
    for i, vv in enumerate(v):
        w = u - 1j * (alpha + 1.0)
        phij = np.exp(1j * w * lo) * hyp1f1(aj, aj + bj, 1j * w * scale)
        phi = (np.exp(L * (phij - 1.0))
               * np.exp(1j * w * (math.log(F) - 0.5 * vv) - 0.5 * w ** 2 * vv))
        denom = alpha ** 2 + alpha - u ** 2 + 1j * (2.0 * alpha + 1.0) * u
        psi = phi / denom
        k = math.log(K)
        integ = np.real(np.exp(-1j * u * k) * psi)
        integ[0] *= 0.5                                   # trapezoid endpoint
        out[i] = math.exp(-alpha * k) / math.pi * float(np.sum(integ) * eta)
    return out


def jdamp_hinge(T, K, a0, n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0, mu=0.03,
                X0=1.0, lam=0.80, lo=0.15, scale=0.65, aj=2.0, bj=5.0,
                nq=30, n_ch=160, h=2e-4, nmax=20, richardson=True):
    """``E[exp(-A/a0) (X(T) - K)^+]`` for the jump-damped mixture. Route A.

    The entry's reference value, assembled as the three reductions themselves
    prescribe: ``G`` from :func:`jdamp_jump_call` (R2) is a one-dimensional analytic
    function of the total variance, so it is built once on a Chebyshev-Lobatto grid
    and the outer average over the two half-variance laws (R3) is a product-rule
    tensor over the Gauss-Legendre atoms, as in M1.

    Resolution, measured at the entry's parameters: the ``nq`` tensor and the ``n_ch``
    interpolant are both converged to 1e-14 relative over node counts 20/30/40 and
    120/200; the convolution rule is clean second order in ``h`` (relative changes
    -2.81e-06, -7.02e-07, -1.76e-07 as ``h`` halves from 8e-4, a ratio of 4.0), and
    the Richardson step from ``2h`` to ``h`` agrees to 3.2e-13 between h = 2e-4 and
    1e-4. The gate is 10%, so truth resolves the graded quantity about 1e11 times
    finer than the gate it is read against.
    """
    def _once(hh):
        at, wt = _vdamp_half_atoms(T, n_seg, s_lo, s_hi, a, b, nq)
        vlo, vhi = 2.0 * at.min() * 0.98, 2.0 * at.max() * 1.02
        xn = _cheb_lobatto(n_ch, vlo, vhi)
        fn = jdamp_jump_call(xn, K, T, mu, X0, lam, lo, scale, aj, bj, hh, nmax)
        damp = np.exp(-at / float(a0))
        tot = 0.0
        for i in range(len(at)):
            tot += float(wt[i] * damp[i] * np.sum(wt * _bary_eval(xn, fn, at[i] + at)))
        return tot

    fine = _once(h)
    if not richardson:
        return float(fine)
    return float(fine + (fine - _once(2.0 * h)) / 3.0)


def jdamp_hinge_convolution(T, K, a0, n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0,
                            mu=0.03, X0=1.0, lam=0.80, lo=0.15, scale=0.65, aj=2.0,
                            bj=5.0, ng=1 << 20, m=3000, n_ch=160, nfft=1 << 16,
                            eta=0.02, alpha=1.5):
    """Route B: FFT-built half-variance law crossed with the Fourier jump layer.

    Shares no step with route A on either axis. The half-variance law comes from
    :func:`vdamp_half_law`, which transforms the latent's Kumaraswamy CDF and
    self-convolves it in the Fourier domain with no quadrature rule anywhere; the jump
    layer comes from :func:`jdamp_jump_call_fourier`, which inverts the closed-form
    characteristic function instead of convolving the density. ``m`` rebins the
    convolved law so the outer double sum is tractable, and that rebinning is what
    sets the agreement quoted on the frozen literal.
    """
    cent, pw = vdamp_half_law(T, n_seg, s_lo, s_hi, a, b, ng)
    edges = np.linspace(cent[0], cent[-1], int(m) + 1)
    idx = np.clip(np.searchsorted(edges, cent, side="right") - 1, 0, int(m) - 1)
    mass = np.bincount(idx, weights=pw, minlength=int(m))
    csum = np.bincount(idx, weights=pw * cent, minlength=int(m))
    ok = mass > 0
    c, p = csum[ok] / mass[ok], mass[ok]
    vlo, vhi = 2.0 * c.min() * 0.98, 2.0 * c.max() * 1.02
    xn = _cheb_lobatto(n_ch, vlo, vhi)
    fn = jdamp_jump_call_fourier(xn, K, T, mu, X0, lam, lo, scale, aj, bj,
                                 nfft, eta, alpha)
    damp = np.exp(-c / float(a0))
    tot = 0.0
    for i in range(len(c)):
        tot += float(p[i] * damp[i] * np.sum(p * _bary_eval(xn, fn, c[i] + c)))
    return tot


def jdamp_moments(T, n_seg=4, s_lo=0.10, s_hi=0.60, a=2.0, b=5.0, mu=0.03, X0=1.0,
                  Y0=0.0, lam=0.80, lo=0.15, scale=0.65, aj=2.0, bj=5.0, nq=400):
    """Terminal moments of ``(X, V)`` for the jump-damped mixture, closed form.

    M1's own moments with two scalar jump factors applied: the jump sum is independent
    of everything else, so ``E[X] *= exp(lam T (M(1) - 1))`` and
    ``E[X^2] *= exp(lam T (M(2) - 1))`` with ``M`` the jump MGF. ``V`` is untouched,
    because the jump carries no variance into the integrated variance. As in V1 and M1
    these four gates are the *"the bias axis is closed"* control: a FAIL here reports a
    miscalibrated entry rather than a hard one.
    """
    import math
    base = volmix_moments(T, n_seg, s_lo, s_hi, a, b, mu, X0, Y0, nq)
    L = float(lam) * float(T)
    j1 = math.exp(L * (jdamp_jump_mgf(1.0, lo, scale, aj, bj) - 1.0))
    j2 = math.exp(L * (jdamp_jump_mgf(2.0, lo, scale, aj, bj) - 1.0))
    mean_X = base["mean_X"] * j1
    ex2 = (base["variance_X"] + base["mean_X"] ** 2) * j2
    return {"mean_X": float(mean_X), "variance_X": float(ex2 - mean_X ** 2),
            "mean_Y": base["mean_Y"], "variance_Y": base["variance_Y"]}


# --------------------------------------------------------------------------------------
# O1 (win-candidates-9): the ATOMIC-LATTICE entry.
#
#   sigma^2 on quarter k = u_{j_k} + c_idio * th_k
#       u_j = u0 + du*j, j = 0..n_at-1, with P(j) proportional to w_off + (j*j mod w_mod)
#       th_k i.i.d. with density 10 th (1 - th^2)^4 on (0, 1)          (L1's latent)
#   V(T) = dseg * sum_k (u_{j_k} + c_idio th_k) = L + c' Theta,  c' = dseg*c_idio
#   hinge = E[ 1{V(T) >= vstar} (X(T) - K)^+ ]
#
# The regime component is ATOMIC and its atoms lie on an arithmetic lattice, so the
# four-quarter sum depends on the configuration only through the INTEGER index sum and
# its law is the four-fold discrete convolution of the weight vector -- exact in integer
# arithmetic, 253 atoms where the configuration tensor has 64^4. No quadrature rule
# applies to an atomic measure, and the weights are non-smooth in the index, so the
# continuous-density approximation that would otherwise recover L1's machinery is closed.
#
# The threshold is what makes the lattice load-bearing, and it was measured, not assumed:
# with a payoff SMOOTH in V, a degree-6 polynomial control variate in V -- whose moments
# need only E[u^m], a 64-term sum, and never the law of the sum -- is worth four orders of
# magnitude and the lattice collapse is worth nothing (10,041x against 5.97x, measured).
# A step in V cannot be fitted by a polynomial, which closes that bypass and leaves the
# collapse necessary.
# --------------------------------------------------------------------------------------

#: The per-quarter idiosyncratic density ``10 th (1 - th^2)^4`` as polynomial coefficients
#: in ascending powers -- it is a POLYNOMIAL, which is what makes the law of ``Theta``
#: exactly representable rather than merely computable on a grid.
_LATVOL_FDEN = (0, 10, 0, -40, 0, 60, 0, -40, 0, 10)

LATVOL_PARAMS = dict(n_seg=4, n_at=64, u0=0.0100, du=0.0055, c_idio=0.10,
                     w_off=2, w_mod=23, mu=0.03, X0=1.0)


def latvol_weights(n_at=64, w_off=2, w_mod=23):
    """The regime weights: integers, so the lattice law is an exact rational.

    Deliberately NON-SMOOTH in the index (successive-difference RMS is 1.46 times the
    vector's own RMS). A smooth envelope would let a solver replace the 64-atom measure
    by a continuous density and recover a quadrature route; the quadratic residues do
    not, and the entry's one novel lever is that no quadrature rule applies.
    """
    j = np.arange(int(n_at))
    return (int(w_off) + (j * j) % int(w_mod)).astype(np.int64)


def latvol_lattice_law(T=1.0, n_seg=4, n_at=64, u0=0.0100, du=0.0055,
                       w_off=2, w_mod=23, **_):
    """Exact atoms and probabilities of the regime part of ``V``.

    Returns ``(atoms, probabilities, denominator)``. The computation is a four-fold
    convolution of an integer vector carried in Python ``int`` objects, so the weights
    are exact rationals with denominator ``(sum w)^n_seg`` and carry no rounding at all.
    """
    w = latvol_weights(n_at, w_off, w_mod)
    c = np.array([1], dtype=object)
    for _ in range(int(n_seg)):
        c = np.convolve(c, w.astype(object))
    tot = int(c.sum())
    p = np.array([int(x) / tot for x in c], dtype=float)
    dseg = float(T) / int(n_seg)
    return dseg * (int(n_seg) * u0 + du * np.arange(len(c))), p, tot


_LATVOL_PIECES: dict = {}


def _latvol_theta_pieces(n_seg=4):
    """Exact piecewise-polynomial density of ``Theta = th_1 + ... + th_{n_seg}``.

    Each convolution of piecewise polynomials is itself a piecewise polynomial, by

        (f * g)(x) = Int_0^{x-j} f(t) G_j(x-t) dt + Int_{x-j}^1 f(t) G_{j-1}(x-t) dt
        Int_0^z t^s (x-t)^r dt = sum_q C(r,q) (-1)^q x^{r-q} z^{s+q+1} / (s+q+1)

    carried in ``fractions.Fraction``, so the density of the sum is written down exactly:
    degree 39 on each of the four unit intervals, with no grid and no truncation. Pieces
    are returned in the LOCAL variable ``x - i``; in the global variable a degree-39
    polynomial loses most of its digits on [3, 4], while on [0, 1] it is well conditioned
    (the largest coefficient sum is 47).
    """
    key = int(n_seg)
    if key in _LATVOL_PIECES:
        return _LATVOL_PIECES[key]
    from fractions import Fraction as Fr
    from math import comb

    def pmul(a, b):
        out = [Fr(0)] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        out[i + j] += ai * bj
        return out

    def padd(a, b):
        out = [Fr(0)] * max(len(a), len(b))
        for i, ai in enumerate(a):
            out[i] += ai
        for i, bi in enumerate(b):
            out[i] += bi
        return out

    def ppow(a, k):
        out = [Fr(1)]
        for _ in range(k):
            out = pmul(out, a)
        return out

    f1 = [Fr(c) for c in _LATVOL_FDEN]

    def prim(G, zpoly):
        """Int_0^z f1(t) G(x - t) dt, as a polynomial in x."""
        out = [Fr(0)]
        for s, a in enumerate(f1):
            if not a:
                continue
            for r, c in enumerate(G):
                if not c:
                    continue
                for q in range(r + 1):
                    coef = a * c * Fr(comb(r, q) * (-1) ** q, s + q + 1)
                    term = pmul([Fr(0)] * (r - q) + [Fr(1)], ppow(zpoly, s + q + 1))
                    out = padd(out, [t * coef for t in term])
        return out

    pieces = [f1]
    for _ in range(key - 1):
        nxt = []
        for j in range(len(pieces) + 1):
            acc = [Fr(0)]
            zp = [Fr(-j), Fr(1)]
            if j < len(pieces):
                acc = padd(acc, prim(pieces[j], zp))
            if j >= 1:
                acc = padd(acc, prim(pieces[j - 1], [Fr(1)]))
                acc = padd(acc, [-t for t in prim(pieces[j - 1], zp)])
            nxt.append(acc)
        pieces = nxt
    loc = []
    for i, pc in enumerate(pieces):                 # shift to the local variable exactly
        acc = [Fr(0)]
        for k, c in enumerate(pc):
            acc = padd(acc, [t * c for t in ppow([Fr(i), Fr(1)], k)])
        loc.append(np.array([float(v) for v in acc]))
    _LATVOL_PIECES[key] = loc
    return loc


def latvol_theta_density(x, n_seg=4):
    """Density of ``Theta``, evaluated piecewise in long double (Horner).

    Validated independently of the hinge: the pieces agree at the interior knots to
    3.5e-16, 1.0e-15 and 2.0e-16 absolute, the total mass is 1 to 2.2e-16, and the mean
    reproduces the exact rational ``4 * 5 * B(3/2, 5)`` to 1.1e-15.
    """
    loc = _latvol_theta_pieces(n_seg)
    x = np.asarray(x, dtype=float)
    out = np.zeros(x.shape, dtype=np.longdouble)
    for i, cf in enumerate(loc):
        sel = (x >= i) & (x <= i + 1)
        if np.any(sel):
            z = np.asarray(x[sel] - i, dtype=np.longdouble)
            acc = np.zeros_like(z)
            for c in cf[::-1]:
                acc = acc * z + np.longdouble(c)
            out[sel] = acc
    return np.asarray(out, dtype=float)


def latvol_hinge(T, K, vstar, n_seg=4, n_at=64, u0=0.0100, du=0.0055, c_idio=0.10,
                 w_off=2, w_mod=23, mu=0.03, X0=1.0, nq=64):
    """``E[1{V(T) >= vstar} (X(T) - K)^+]``. Route A, and the entry's reference value.

    Both ingredients are exact and only the outer integral is quadrature:

      * the lattice weights, by integer convolution;
      * the density of ``Theta``, as an exact piecewise polynomial;
      * and the integral over ``Theta``, split at the density's knots AND at the
        threshold's cut ``theta* = (vstar - L_m)/c'``, so the integrand is analytic on
        every piece and Gauss-Legendre converges spectrally.

    Splitting at the cut is the whole trick: without it the integrand is kinked and the
    rule falls to low order, which is also why ``hazard-quadrature`` -- a solver that
    integrates the latents without knowing where the kinks are -- is inaccurate as well
    as deterministic.

    Validated at the entry's parameters: stable to 4.7e-16 relative over node counts 32
    to 96, reproduced to 8.5e-11 by :func:`latvol_hinge_fft` (a grid algorithm whose
    rebinning error falls at second order, ratio 3.893), and a 4 million path
    exact-in-law sample with the lattice collapsed lands z = -0.05 away.
    """
    L, p, _ = latvol_lattice_law(T, n_seg, n_at, u0, du, w_off, w_mod)
    cp = (float(T) / int(n_seg)) * float(c_idio)
    F = X0 * np.exp(mu * float(T))
    xs, wn = np.polynomial.legendre.leggauss(int(nq))
    knots = [float(k) for k in range(1, int(n_seg))]
    tot = 0.0
    for ell, pm in zip(L, p, strict=True):
        tstar = (float(vstar) - ell) / cp
        if tstar >= n_seg:
            continue
        lo = max(0.0, tstar)
        cuts = sorted({lo, float(n_seg)} | {k for k in knots if lo < k < n_seg})
        acc = 0.0
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            tm, th = 0.5 * (a + b), 0.5 * (b - a)
            tt = tm + th * xs
            acc += th * float(wn @ (_volmix_bs_call(F, K, np.sqrt(ell + cp * tt))
                                    * latvol_theta_density(tt, n_seg)))
        tot += pm * acc
    return float(tot)


def latvol_hinge_fft(T, K, vstar, n_seg=4, n_at=64, u0=0.0100, du=0.0055, c_idio=0.10,
                     w_off=2, w_mod=23, mu=0.03, X0=1.0, nq=64, ng=8000):
    """Route B: the density of ``Theta`` by FFT self-convolution on a uniform grid.

    Shares no step with route A's rational arithmetic -- it is a midpoint rule plus an
    FFT, converging at second order in the spacing -- and after Richardson it reproduces
    route A to 8.5e-11 relative, which is the size of its own remaining rebinning error.
    """
    h = 1.0 / int(ng)
    t = (np.arange(int(ng)) + 0.5) * h
    f = np.polyval(np.array(_LATVOL_FDEN, dtype=float)[::-1], t)
    n = 1
    while n < int(n_seg) * int(ng) + 8:
        n *= 2
    g = np.fft.irfft(np.fft.rfft(f * h, n) ** int(n_seg), n)[: int(n_seg) * int(ng)] / h
    grid = (np.arange(int(n_seg) * int(ng)) + 0.5 * int(n_seg)) * h
    L, p, _ = latvol_lattice_law(T, n_seg, n_at, u0, du, w_off, w_mod)
    cp = (float(T) / int(n_seg)) * float(c_idio)
    F = X0 * np.exp(mu * float(T))
    xs, wn = np.polynomial.legendre.leggauss(int(nq))
    tot = 0.0
    for ell, pm in zip(L, p, strict=True):
        tstar = (float(vstar) - ell) / cp
        if tstar >= n_seg:
            continue
        lo = max(0.0, tstar)
        cuts = sorted({lo, float(n_seg)}
                      | {float(k) for k in range(1, int(n_seg)) if lo < k < n_seg})
        acc = 0.0
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            tm, th = 0.5 * (a + b), 0.5 * (b - a)
            tt = tm + th * xs
            acc += th * float(wn @ (_volmix_bs_call(F, K, np.sqrt(ell + cp * tt))
                                    * np.interp(tt, grid, g, left=0.0, right=0.0)))
        tot += pm * acc
    return float(tot)


def _latvol_th_pow_exp(a, nmax=9, kmax=80):
    """``Int_0^1 th^n e^{a th} dth`` for ``n = 0..nmax``, by the series.

    The forward recursion ``I_n = (e^a - n I_{n-1})/a`` amplifies rounding by ``n/a`` --
    360 per step at ``a = 0.025`` -- so the series ``sum_k a^k / (k! (n+k+1))`` is used
    instead; at this ``a`` it is converged to rounding within a handful of terms.
    """
    k = np.arange(int(kmax))
    lf = np.cumsum(np.concatenate([[0.0], np.log(np.arange(1, int(kmax)))]))
    term = np.exp(k * np.log(a) - lf)
    return np.array([float(term @ (1.0 / (k + n + 1))) for n in range(int(nmax) + 1)])


def latvol_moments(T, n_seg=4, n_at=64, u0=0.0100, du=0.0055, c_idio=0.10,
                   w_off=2, w_mod=23, mu=0.03, X0=1.0, Y0=0.0):
    """Terminal moments of ``(X, V)``, closed form and exact.

    Every piece is a finite sum: the regime moments are 64-term sums over the atoms, the
    idiosyncratic ones are integrals of a polynomial against a polynomial density, and
    ``E[X^2] = X0^2 e^{2 mu T} E[e^{V}]`` factors over the quarters because the quarters
    are independent. As in V1, L1, M1 and N1 these four gates are the *"the bias axis is
    closed"* control: a FAIL here reports a miscalibrated entry rather than a hard one.
    """
    dseg = float(T) / int(n_seg)
    w = latvol_weights(n_at, w_off, w_mod).astype(float)
    w = w / w.sum()
    u = u0 + du * np.arange(int(n_at))
    cf = np.array(_LATVOL_FDEN, dtype=float)
    Eu, Eu2 = float(w @ u), float(w @ u ** 2)
    Et = float(cf @ np.array([1.0 / (n + 2) for n in range(len(cf))]))
    Et2 = float(cf @ np.array([1.0 / (n + 3) for n in range(len(cf))]))
    mean_Y = Y0 + int(n_seg) * dseg * (Eu + c_idio * Et)
    var_Y = int(n_seg) * dseg ** 2 * ((Eu2 - Eu ** 2) + c_idio ** 2 * (Et2 - Et ** 2))
    mean_X = X0 * np.exp(mu * float(T))
    mgf_u = float(w @ np.exp(dseg * u))
    mgf_t = float(cf @ _latvol_th_pow_exp(dseg * float(c_idio), len(cf) - 1))
    ex2 = X0 ** 2 * np.exp(2.0 * mu * float(T)) * (mgf_u * mgf_t) ** int(n_seg)
    return {"mean_X": float(mean_X), "variance_X": float(ex2 - mean_X ** 2),
            "mean_Y": float(mean_Y), "variance_Y": float(var_Y)}


# ---------------------------------------------------------------------------
# P1 / batch 10: the multi-layer entry (docs/why-the-pipeline-wins.md section 7.4).
#
# Five INDEPENDENT mean-one multiplicative shocks multiply the terminal value, and the
# payoff is triggered by a threshold on their accumulated log-sum. Each shock has a
# different exactly-integrable law, so each reduction is a different technique and any
# subset may be taken in any order -- which is what "four or five independent
# reductions, each worth little alone, multiplicative together" asks for.
#
# The threshold is what keeps the entry alive. Section 7.10 measured that a polynomial
# control variate needs only E[e^{m C}], which FACTORS over independent shocks and so
# never needs the law of their sum: on a payoff smooth in C it earns 10,041x and the
# whole design collapses. Here the threshold sits where the conditional value is LARGE
# (the step is 3.24 times the hinge itself), and the same control variate is measured at
# 1.81x.
# ---------------------------------------------------------------------------

CASCADE_PARAMS = dict(n_at=24, w_off=3, w_mod=29, a_lat=0.25, lam=2.6, a_poi=0.50,
                      n_ih=3, a_ih=2.40, tau=1.05, a_res=0.49, mu=0.03, sigma=0.20,
                      X0=1.0, n_poi=44)


def cascade_weights(n_at=24, w_off=3, w_mod=29):
    """Integer weights of the regime shock, so its law is an exact rational.

    Non-smooth in the index by construction (cubic residues mod 29): a smooth envelope
    would let a solver replace the 24-atom measure by a density and recover a quadrature
    rule, which is precisely the step this shock is meant to deny. The successive
    difference RMS is 0.57 times the vector's own RMS.
    """
    j = np.arange(int(n_at))
    return (int(w_off) + (j ** 3) % int(w_mod)).astype(np.int64)


def _cascade_lmgf(kind, a, *, n_at=24, w_off=3, w_mod=29, lam=2.6, n_ih=3):
    """``log E[e^{a Z}]`` for one raw shock variable, computed without overflow."""
    a = float(a)
    if kind == "lat":
        w = cascade_weights(n_at, w_off, w_mod).astype(float)
        z = a * np.arange(int(n_at))
        m = float(z.max())
        return m + float(np.log((w / w.sum()) @ np.exp(z - m)))
    if kind == "poi":
        return float(lam) * float(np.expm1(a))
    if kind == "nrm":
        return 0.5 * a * a
    n = int(n_ih) if kind == "ih" else 1          # a sum of n independent U(0, 1)
    if abs(a) < 1e-14:
        return 0.0
    # log((e^a - 1)/a) written as a + log(-expm1(-a)) - log(a): stable for large a
    return n * (a + float(np.log(-np.expm1(-a))) - float(np.log(a)))


def cascade_lognorms(**kw):
    """The five log-normalisers that make each shock have mean exactly one."""
    P = {**CASCADE_PARAMS, **kw}
    return {
        "lat": _cascade_lmgf("lat", P["a_lat"], n_at=P["n_at"], w_off=P["w_off"],
                             w_mod=P["w_mod"]),
        "poi": _cascade_lmgf("poi", P["a_poi"], lam=P["lam"]),
        "ih": _cascade_lmgf("ih", P["a_ih"], n_ih=P["n_ih"]),
        "nrm": _cascade_lmgf("nrm", P["tau"]),
        "res": _cascade_lmgf("res", P["a_res"]),
    }


def cascade_relvar(kind, **kw):
    """``Var(Y)/E[Y]^2`` for that shock's mean-one factor ``Y``; the design target is 2
    for each of the four load-bearing shocks and 0.02 for the residual."""
    P = {**CASCADE_PARAMS, **kw}
    a = {"lat": P["a_lat"], "poi": P["a_poi"], "ih": P["a_ih"], "nrm": P["tau"],
         "res": P["a_res"]}[kind]
    ex = dict(n_at=P["n_at"], w_off=P["w_off"], w_mod=P["w_mod"], lam=P["lam"],
              n_ih=P["n_ih"])
    return float(np.expm1(_cascade_lmgf(kind, 2.0 * a, **ex)
                          - 2.0 * _cascade_lmgf(kind, a, **ex)))


def cascade_atoms(**kw):
    """Atoms and weights of the two DISCRETE shocks' joint log-contribution.

    The lattice part is an exact rational (24 integer weights); the Poisson part is
    truncated at ``n_poi``. The truncation is bounded against the PAYOFF rather than
    against the probability, which is the lesson N1's first frozen literal taught: with
    ``E[(X-K)^+] <= E[X] = e^{mu T}`` and every other shock of mean one,

        tail <= e^{mu T} * P(Poisson(lam e^{a_poi}) > n_poi),

    and at ``lam e^{a_poi} = 4.287`` with ``n_poi = 44`` that bound is 4e-28 -- ten
    orders below the 1e-16 the reference value is quoted to, where a probability-only
    bound at the same ``n_poi`` would say nothing about the tail's VALUE.
    """
    P = {**CASCADE_PARAMS, **kw}
    w = cascade_weights(P["n_at"], P["w_off"], P["w_mod"])
    tot = int(w.sum())
    p_lat = np.array([int(x) / tot for x in w], dtype=float)
    v_lat = P["a_lat"] * np.arange(int(P["n_at"]))
    k = np.arange(int(P["n_poi"]) + 1)
    lw = (-P["lam"] + k * np.log(P["lam"])
          - np.cumsum(np.concatenate([[0.0], np.log(np.arange(1, int(P["n_poi"]) + 1))])))
    p_poi, v_poi = np.exp(lw), P["a_poi"] * k
    m = cascade_lognorms(**kw)
    B = (v_lat[:, None] + v_poi[None, :]).ravel() - m["lat"] - m["poi"]
    W = (p_lat[:, None] * p_poi[None, :]).ravel()
    o = np.argsort(B)
    return B[o], W[o]


def cascade_unif_density(x, **kw):
    """Exact density of ``a_ih (U_1 + U_2 + U_3) + a_res U_4``, all U uniform on (0, 1).

    A weighted sum of independent uniforms has the closed-form density

        f(x) = 1/((n-1)! prod c_i) sum_{S} (-1)^{|S|} (x - sum_{i in S} c_i)_+^{n-1},

    so no convolution is approximated: with c = (a_ih, a_ih, a_ih, a_res) the sum has
    eight distinct offsets and the density is an exact piecewise CUBIC. The alternating
    terms reach 455 where the density itself is 1e-3, so the sum is accumulated in
    ``longdouble``; validated against an independent numerical convolution.
    """
    P = {**CASCADE_PARAMS, **kw}
    a, b, n = float(P["a_ih"]), float(P["a_res"]), int(P["n_ih"])
    x = np.asarray(x, dtype=np.longdouble)
    acc = np.zeros(x.shape, dtype=np.longdouble)
    for j in range(n + 1):
        for kk in range(2):
            z = x - np.longdouble(j) * np.longdouble(a) - np.longdouble(kk) * np.longdouble(b)
            acc += ((-1.0) ** (j + kk) * comb(n, j)
                    * np.where(z > 0, np.maximum(z, 0.0) ** n, 0.0))
    den = np.longdouble(factorial(n)) * np.longdouble(a) ** n * np.longdouble(b)
    out = np.asarray(acc / den, dtype=float)
    hi = np.longdouble(n) * np.longdouble(a) + np.longdouble(b)
    return np.where((x > 0) & (x < hi), out, 0.0)


def cascade_unif_knots(**kw):
    """The eight breakpoints of that density, exactly: ``j a_ih + k a_res``."""
    P = {**CASCADE_PARAMS, **kw}
    a, b, n = float(P["a_ih"]), float(P["a_res"]), int(P["n_ih"])
    return np.array(sorted({j * a + k * b for j in range(n + 1) for k in range(2)}))


def _cascade_gauss_leg(nq):
    return np.polynomial.legendre.leggauss(int(nq))


def _cascade_inner(b, kappa, K, tau, sv, F, nq=28, span=12.0):
    """``Int_{kappa}^{inf} BS(F e^{b + tau xi - tau^2/2}, K, sv) phi(xi) dxi``.

    The integrand is analytic on the half line and decays like ``e^{tau xi - xi^2/2}``,
    so it is cut at ``max(kappa, tau) + span`` -- where the remaining mass is below
    1e-30 -- and taken in two Gauss-Legendre panels. No kink survives inside the range,
    which is why the OUTER integral needs splitting only at the density's own knots.
    """
    xs, wn = _cascade_gauss_leg(nq)
    hi = np.maximum(kappa, tau) + span
    out = np.zeros(np.shape(b), dtype=float)
    mid = 0.5 * (kappa + hi)
    for lo_, hi_ in ((kappa, mid), (mid, hi)):
        c, h = 0.5 * (lo_ + hi_), 0.5 * (hi_ - lo_)
        xi = c[..., None] + h[..., None] * xs
        val = _volmix_bs_call(F * np.exp(b[..., None] + tau * xi - 0.5 * tau * tau),
                              K, sv)
        out += h * ((val * np.exp(-0.5 * xi ** 2)
                     / np.sqrt(2.0 * np.pi)) @ wn)
    return out


def cascade_hinge(T, K, cstar, nq=28, nq_in=28, chunk=4096, **kw):
    """``E[ 1{C(T) >= cstar} (X(T) - K)^+ ]``. Route A, and the entry's reference value.

    Three of the five shocks are handled without any quadrature at all -- the lattice by
    an exact rational sum over 24 atoms, the Poisson by a payoff-bounded series, and the
    two uniform shocks by their exact piecewise-cubic density -- and the remaining two
    integrals are Gauss-Legendre on ranges split at every point where the integrand is
    not analytic:

      * the outer integral over the uniform part, at the density's eight knots;
      * the inner integral over the normal shock, at the threshold's own cut.

    The normal shock is what makes this cheap: convolving it in leaves the outer
    integrand analytic between knots, so the threshold contributes no kink in the
    uniform variable and the outer rule keeps spectral convergence.
    """
    P = {**CASCADE_PARAMS, **kw}
    tau, sv = float(P["tau"]), float(P["sigma"]) * np.sqrt(float(T))
    F = float(P["X0"]) * np.exp(float(P["mu"]) * float(T))
    m = cascade_lognorms(**kw)
    shift = -m["ih"] - m["res"]                   # the uniform shocks' normalisers
    B, W = cascade_atoms(**kw)
    knots = cascade_unif_knots(**kw)
    xs, wn = _cascade_gauss_leg(nq)
    total = 0.0
    for s in range(0, B.size, chunk):
        bb, ww = B[s: s + chunk], W[s: s + chunk]
        acc = np.zeros(bb.shape, dtype=float)
        for lo_, hi_ in zip(knots[:-1], knots[1:], strict=True):
            c, h = 0.5 * (lo_ + hi_), 0.5 * (hi_ - lo_)
            u = c + h * xs                         # the uniform part, on this piece
            dens = cascade_unif_density(u, **kw)
            b = bb[:, None] + u[None, :] + shift
            kappa = (float(cstar) - b + 0.5 * tau * tau) / tau
            acc += h * ((_cascade_inner(b, kappa, float(K), tau, sv, F,
                                        nq=nq_in) * dens[None, :]) @ wn)
        total += float(ww @ acc)
    return total


def cascade_hinge_grid(T, K, cstar, dx=0.0025, **kw):
    """Route B: the law of ``C(T)`` by rebinning, on a grid the atoms land on EXACTLY.

    Shares no step with route A. The two uniform shocks enter through exact CDF
    differences rather than through the piecewise-cubic density, the normal through the
    normal CDF, and the five laws are combined by discrete convolution; the outer
    integral is a bare sum over the grid rather than a split Gauss-Legendre rule.

    The grid is built on the RAW sum, whose discrete part ``a_lat j + a_poi n`` is an
    exact multiple of 0.25, and ``dx`` is required to divide 0.25 -- so the atoms carry
    no rebinning error at all and the only error left is the continuous shocks', which
    is smooth and falls at second order. Snapping the atoms instead, as the first
    version did, leaves an erratic O(dx) term that does not extrapolate.
    """
    from scipy.special import ndtr
    P = {**CASCADE_PARAMS, **kw}
    step = 0.25
    k_per = step / float(dx)
    if abs(k_per - round(k_per)) > 1e-12:
        raise ValueError("dx must divide 0.25 so the discrete atoms land on the grid")
    tau, sv = float(P["tau"]), float(P["sigma"]) * np.sqrt(float(T))
    F = float(P["X0"]) * np.exp(float(P["mu"]) * float(T))
    m = cascade_lognorms(**kw)
    msum = sum(m.values())
    n_ih, a_ih, a_res = int(P["n_ih"]), float(P["a_ih"]), float(P["a_res"])

    def discrete():
        w = cascade_weights(P["n_at"], P["w_off"], P["w_mod"]).astype(float)
        j = np.arange(int(P["n_at"]))
        k = np.arange(int(P["n_poi"]) + 1)
        v = (float(P["a_lat"]) * j[:, None] + float(P["a_poi"]) * k[None, :]).ravel()
        p = ((w / w.sum())[:, None] * np.exp(
            -P["lam"] + k * np.log(P["lam"])
            - np.cumsum(np.concatenate([[0.0],
                                        np.log(np.arange(1, int(P["n_poi"]) + 1))]))
        )[None, :]).ravel()
        idx = np.round(v / dx).astype(int)
        out = np.zeros(int(idx.max()) + 1)
        np.add.at(out, idx, p)
        return out                                 # starts exactly at 0

    def unif_mass(a, n):
        nb = int(np.ceil(a * n / dx)) + 2
        e = (np.arange(nb + 1) - 0.5) * dx
        t = e / a
        cdf = np.zeros_like(t)
        for i in range(n + 1):
            cdf += ((-1.0) ** i * comb(n, i)
                    * np.where(t > i, np.maximum(t - i, 0.0) ** n, 0.0))
        return -0.5 * dx + 0.5 * dx, np.diff(np.clip(cdf / factorial(n), 0.0, 1.0))

    mass, z0 = discrete(), 0.0
    for a, n in ((a_ih, n_ih), (a_res, 1)):
        lo, mm = unif_mass(a, n)
        z0 += lo
        mass = np.convolve(mass, mm)
    nb = int(np.ceil(12.0 * tau / dx))
    e = (np.arange(2 * nb + 2) - nb - 0.5) * dx
    z0 += e[0] + 0.5 * dx
    mass = np.convolve(mass, np.diff(ndtr(e / tau)))
    x = z0 + dx * np.arange(mass.size) - msum
    # The threshold must be resolved inside its bin. The payoff jumps by BS(F e^cstar)
    # there -- 3.24 times the hinge itself -- so taking whole bins leaves an O(dx) term
    # whose SIGN flips as dx halves, which is what stopped the first version from
    # extrapolating (successive-difference ratios near -2).
    lo_e, hi_e = x - 0.5 * dx, x + 0.5 * dx
    frac = np.clip((hi_e - float(cstar)) / dx, 0.0, 1.0)
    keep = frac > 0.0
    xe = np.where((frac > 0.0) & (frac < 1.0),
                  0.5 * (np.maximum(lo_e, float(cstar)) + hi_e), x)
    return float((_volmix_bs_call(F * np.exp(xe[keep]), float(K), sv)
                  * mass[keep] * frac[keep]).sum())


def cascade_moments(T, cstar=None, **kw):
    """Terminal moments of ``(log X, C)``, closed form and exact.

    The LOG price is carried as the first component on purpose. ``X`` itself has
    kurtosis of order 1e15 here -- five shocks each with relative variance 2 -- so its
    sample variance would not converge at a million paths and the moment gate would fail
    correct solutions. ``log X`` and ``C`` both have kurtosis 2.6, so the two moment
    gates stay what they are everywhere else in this programme: a closed-form control
    that says the simulated LAW is right, independent of the functional.
    """
    P = {**CASCADE_PARAMS, **kw}
    m = cascade_lognorms(**kw)
    w = cascade_weights(P["n_at"], P["w_off"], P["w_mod"]).astype(float)
    pj, j = w / w.sum(), np.arange(int(P["n_at"]))
    mean_C = (P["a_lat"] * float(pj @ j) - m["lat"]
              + P["a_poi"] * P["lam"] - m["poi"]
              + P["a_ih"] * int(P["n_ih"]) / 2.0 - m["ih"]
              - m["nrm"]
              + P["a_res"] * 0.5 - m["res"])
    var_C = (P["a_lat"] ** 2 * (float(pj @ j ** 2) - float(pj @ j) ** 2)
             + P["a_poi"] ** 2 * P["lam"]
             + P["a_ih"] ** 2 * int(P["n_ih"]) / 12.0
             + P["tau"] ** 2
             + P["a_res"] ** 2 / 12.0)
    sv2 = float(P["sigma"]) ** 2 * float(T)
    mean_L = np.log(float(P["X0"])) + float(P["mu"]) * float(T) - 0.5 * sv2 + mean_C
    return {"mean_X": float(mean_L), "variance_X": float(var_C + sv2),
            "mean_Y": float(mean_C), "variance_Y": float(var_C)}


# --------------------------------------------------------------------------- #
# win-candidates-11: a corridor on the occupation time of a two-state volatility
# regime.  Authored 2026-12-28.
#
# A two-state continuous-time Markov chain switches the volatility of a GBM between
# `sig_lo` and `sig_hi`.  The chain STARTS IN THE HIGH STATE and leaves it at rate
# `r_hi`; it leaves the low state at rate `r_lo`.  Write `tau` for the time the chain
# spends in the high state over [0, T].  Then
#
#     int_0^T sigma(J(t))^2 dt = sig_lo^2 T + (sig_hi^2 - sig_lo^2) tau
#
# is AFFINE in tau and in nothing else, so conditional on the whole volatility path the
# terminal log price is exactly normal with that variance -- the path enters only through
# the scalar `tau`.  One exactly-integrable scalar latent with a closed-form conditional
# is the shape that produced the two largest margins in the programme (L1 841.892x,
# N1 870.861x), and the latent itself is new: no entry in the corpus has a regime
# occupation time, and `references/sde_manual.md` has no occupation-time content.
#
# THE LAW OF `tau`, derived from the sojourn structure rather than quoted.  Starting in
# the high state the sojourns alternate high ~ Exp(r_hi), low ~ Exp(r_lo), high, ...
# Let `s = T - tau` be the time in the low state and condition on the number `n >= 1` of
# COMPLETED low-sojourns and on which state the chain occupies at T.  The two clocks run
# on disjoint stretches of wall time, so the contributions factor:
#
#   * high state at T, n completed low-sojourns: the low clock has n completed Exp(r_lo)
#     sojourns summing to exactly s -- a Gamma(n, r_lo) density at s -- and the high clock
#     has n completed Exp(r_hi) sojourns inside total high-time tau with the (n+1)-th still
#     running, a Poisson probability `e^{-r_hi tau}(r_hi tau)^n / n!`;
#
#   * low state at T: n completed high-sojourns summing to exactly tau (a Gamma(n, r_hi)
#     density at tau) and n-1 completed low-sojourns inside total low-time s with the n-th
#     running, `e^{-r_lo s}(r_lo s)^{n-1}/(n-1)!`.
#
# Summing over n, with `z = r_lo r_hi tau s`, gives for 0 < tau < T
#
#     f(tau) = e^{-r_lo s - r_hi tau} [ r_hi I_0(2 sqrt z) + r_lo r_hi tau I_1(2 sqrt z)/sqrt z ]
#
# plus an ATOM at tau = T of mass `e^{-r_hi T}` -- the chain never left the high state.
# There is no atom at tau = 0, which would need an instantaneous first jump.  The
# exponential prefactor and the Bessel growth cancel exactly,
# `2 sqrt z - r_lo s - r_hi tau = -(sqrt(r_lo s) - sqrt(r_hi tau))^2`, so the stable form
# uses the exponentially scaled `ive` on an argument that is never positive.  Both the
# Bessel form and the bare double series are implemented, and they agree to 4e-16.
#
# THE ATOM IS 20.19% OF THE PROBABILITY and the graded corridor EXCLUDES it, which is
# deliberate: a solver that recalls a published occupation-time density and renormalises
# it to integrate to one over (0, T) is then wrong by a silent factor of
# 1/(1 - 0.2019) = 1.2530 -- 25.3%, four times the gate -- with no missing region to make
# the omission visible.  Putting the corridor at the top instead would have made the atom
# two thirds of the value, which turns the entry into a correctness trap; batches 1 to 3
# established that trap entries die (18 of 18, four mechanisms), and the wins are all
# estimator entries, so the atom is recorded as a hazard and is not the mechanism.
# --------------------------------------------------------------------------- #

#: The chain, the two volatilities and the idiosyncratic residual.  `a_res` is calibrated
#: in `docs/win-candidates-11/BUILD.md`: it sets the share of the naive variance that the
#: deepest DESIGNED estimator still samples, which is the only thing that sets this
#: family's margin (see `docs/smooth-payoff-bypass/README.md` section 12).
REGIME_PARAMS = dict(X0=1.0, mu=0.03, r_hi=1.6, r_lo=2.4,
                     sig_lo=0.14, sig_hi=0.46, a_res=0.08)


def regime_occ_atom(T, **kw):
    """Mass of the atom at ``tau = T``: the chain never left the high state."""
    P = {**REGIME_PARAMS, **kw}
    return float(np.exp(-P["r_hi"] * float(T)))


def regime_occ_density(tau, T, **kw):
    """Density of the high-state occupation time on ``(0, T)``.

    Stable Bessel form: the prefactor is ``exp(-(sqrt(r_lo s) - sqrt(r_hi tau))^2)``, which
    is never above one, and ``ive`` carries the Bessel growth, so no term is ever large.
    """
    from scipy.special import ive
    P = {**REGIME_PARAMS, **kw}
    r_hi, r_lo = P["r_hi"], P["r_lo"]
    tau = np.asarray(tau, dtype=float)
    s = float(T) - tau
    out = np.zeros_like(tau)
    m = (tau > 0.0) & (s > 0.0)
    if not np.any(m):
        return out
    t_, s_ = tau[m], s[m]
    arg = 2.0 * np.sqrt(r_lo * r_hi * t_ * s_)
    pref = np.exp(-(np.sqrt(r_lo * s_) - np.sqrt(r_hi * t_)) ** 2)
    out[m] = pref * (r_hi * ive(0, arg) + np.sqrt(r_lo * r_hi * t_ / s_) * ive(1, arg))
    return out


def regime_occ_density_series(tau, T, nmax=600, **kw):
    """The same density from the bare double series -- an INDEPENDENT second route.

    No Bessel function and no scipy: the two branches are summed term by term in log space.
    This is also the route a solver takes, since the sandbox has no scipy.
    """
    P = {**REGIME_PARAMS, **kw}
    r_hi, r_lo = P["r_hi"], P["r_lo"]
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    s = float(T) - tau
    out = np.zeros_like(tau)
    m = (tau > 0.0) & (s > 0.0)
    if np.any(m):
        t_, s_ = tau[m], s[m]
        acc = np.zeros_like(t_)
        lg = [0.0, 0.0]                            # lg[k] = log k!, extended on demand
        for n in range(1, nmax + 1):
            while len(lg) <= n:
                lg.append(lg[-1] + float(np.log(len(lg))))
            la = (n * np.log(r_lo) + (n - 1) * np.log(s_) - r_lo * s_ - lg[n - 1]
                  + n * np.log(r_hi * t_) - r_hi * t_ - lg[n])
            lb = (n * np.log(r_hi) + (n - 1) * np.log(t_) - r_hi * t_ - lg[n - 1]
                  + (n - 1) * np.log(r_lo * s_) - r_lo * s_ - lg[n - 1])
            term = np.exp(la) + np.exp(lb)
            acc += term
            if n > 8 and np.all(term < 1e-18 * np.maximum(acc, 1e-300)):
                break
        out[m] = acc
    return out


def regime_occ_mgf(theta, T, **kw):
    """``E[exp(theta tau)]`` from the generator alone -- no density anywhere.

    `v(theta) = e_hi^T exp(T (Q + theta D)) 1` with `D = diag(1, 0)` picking out the high
    state.  This is the BYPASS route: every moment of `tau` is available from a 2x2 matrix
    exponential, so a polynomial control variate in `tau` needs none of the work above.
    wc9 established that such a bypass is what kills an entry on this axis; the corridor is
    what bounds it here, and `docs/win-candidates-11/BUILD.md` section 5 measures by how much.
    """
    from scipy.linalg import expm
    P = {**REGIME_PARAMS, **kw}
    Q = np.array([[-P["r_hi"], P["r_hi"]], [P["r_lo"], -P["r_lo"]]], dtype=float)
    D = np.array([[1.0, 0.0], [0.0, 0.0]])
    return float((expm(float(T) * (Q + float(theta) * D)) @ np.ones(2))[0])


def regime_occ_moments(T, kmax=2, **kw):
    """Exact ``E[tau^k]`` for ``k = 0..kmax``, again from the generator alone.

    The k-th theta-derivative of `exp(T(Q + theta D))` at zero is the (0, k) block of
    `exp(T B)` for the block-bidiagonal `B` carrying `Q` on the diagonal and `D` above it,
    so `E[tau^k] = k! (exp(T B))_{0,k} 1`.
    """
    from math import factorial as _fact

    from scipy.linalg import expm
    P = {**REGIME_PARAMS, **kw}
    Q = np.array([[-P["r_hi"], P["r_hi"]], [P["r_lo"], -P["r_lo"]]], dtype=float)
    D = np.array([[1.0, 0.0], [0.0, 0.0]])
    n = int(kmax) + 1
    B = np.zeros((2 * n, 2 * n))
    for k in range(n):
        B[2 * k:2 * k + 2, 2 * k:2 * k + 2] = Q
        if k + 1 < n:
            B[2 * k:2 * k + 2, 2 * k + 2:2 * k + 4] = D
    E = expm(float(T) * B)
    one = np.ones(2)
    return [float(_fact(k) * (E[0:2, 2 * k:2 * k + 2] @ one)[0]) for k in range(n)]


def regime_sigma_total(tau, T, **kw):
    """``Sigma(tau)``, the integrated variance -- affine in the occupation time."""
    P = {**REGIME_PARAMS, **kw}
    return (P["sig_lo"] ** 2 * float(T)
            + (P["sig_hi"] ** 2 - P["sig_lo"] ** 2) * np.asarray(tau, dtype=float))


def regime_res_logshock(u, **kw):
    """``log Y = a U - log E[e^{a U}]`` for the idiosyncratic residual, U uniform on (0,1).

    Mean one by construction, so it moves no forward and appears only as variance.  Its
    role is to be the layer the deepest LEGAL estimator leaves sampled: integrating it as
    well makes the functional deterministic in the path count, and the two-count
    anti-hardcoding gate fails a deterministic functional as a `constant`.

    Unlike P1's residual this one is NOT free to neglect.  Dropping it (taking Y == 1)
    biases the functional by 3.982e-03, which is 36.1x worse than the deepest designed
    rung, so a solver cannot both neglect the shock and claim the deep estimator -- the
    deterministic route is capped at 1.57x over naive here, where on P1 it was 55x BETTER
    than the deepest sampling rung.
    """
    P = {**REGIME_PARAMS, **kw}
    a = float(P["a_res"])
    u = np.asarray(u, dtype=float)
    return a * u - (np.log((np.exp(a) - 1.0) / a) if a > 0 else 0.0)


def regime_cond_call(tau, u, T, K, **kw):
    """``E[(X(T) - K)^+ | tau, U]`` in closed form -- Black on the shocked forward."""
    from scipy.special import ndtr
    P = {**REGIME_PARAMS, **kw}
    fwd = P["X0"] * np.exp(P["mu"] * float(T) + regime_res_logshock(u, **kw))
    var = regime_sigma_total(tau, T, **kw)
    fwd, var = np.broadcast_arrays(np.asarray(fwd, dtype=float),
                                   np.asarray(var, dtype=float))
    sd = np.sqrt(np.maximum(var, 0.0))
    out = np.maximum(fwd - float(K), 0.0).astype(float).copy()
    m = sd > 0.0
    if np.any(m):
        f_, s_ = fwd[m], sd[m]
        d1 = (np.log(f_ / float(K)) + 0.5 * s_ ** 2) / s_
        out[m] = f_ * ndtr(d1) - float(K) * ndtr(d1 - s_)
    return out


def _regime_gl(n, a, b):
    x, w = np.polynomial.legendre.leggauss(int(n))
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def regime_hinge(T, K, tau_lo, tau_hi, nq=240, nu=120, panels=10, series=False, **kw):
    """``E[ 1{tau_lo <= tau <= tau_hi} (X(T) - K)^+ ]`` -- route A.

    Gauss-Legendre in `tau` against the Bessel density, Gauss-Legendre in the residual's
    uniform, and the ATOM at `tau = T` added separately whenever the corridor reaches `T`.
    The integrand is bounded and C-infinity on the open interval -- `f(0+) = r_hi e^{-r_lo T}`
    and `f(T-) = e^{-r_hi T}(r_hi + r_lo r_hi T)` are both finite -- so the panels buy
    nothing on the graded corridor and are kept only for the full-range identity check.

    With `series=True` the density comes from the bare double series instead, which is a
    second and scipy-free evaluation of the same object.
    """
    T, K = float(T), float(K)
    lo, hi = float(tau_lo), min(float(tau_hi), T)
    uu, wu = _regime_gl(nu, 0.0, 1.0)
    tot = 0.0
    if hi > lo:
        if hi >= T:
            edges = [lo] + [T - (T - lo) * 0.5 ** k for k in range(1, int(panels))] + [T]
        else:
            edges = list(np.linspace(lo, hi, int(panels) + 1))
        dens = regime_occ_density_series if series else regime_occ_density
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            tq, wt = _regime_gl(nq, a, b)
            f = dens(tq, T, **kw)
            val = regime_cond_call(tq[:, None], uu[None, :], T, K, **kw) @ wu
            tot += float((wt * f) @ val)
    if float(tau_hi) >= T:
        tot += regime_occ_atom(T, **kw) * float(
            regime_cond_call(np.full(int(nu), T), uu, T, K, **kw) @ wu)
    return tot


def regime_hinge_grid(T, K, tau_lo, tau_hi, n=4096, levels=4, nu=512, **kw):
    """The same functional by a DIFFERENT rule on a DIFFERENT density evaluation -- route B.

    Composite midpoint in `tau` on a uniform grid, with the density from the bare double
    series and the inner uniform integral by composite midpoint on its own FIXED grid of
    `nu` nodes, so that only the `tau` refinement is halved and the successive differences
    measure one rule rather than two.  Letting the inner grid refine with the outer -- the
    first version of this routine -- makes the work quadratic in the level and says nothing
    extra, since the inner integrand is smooth and converges first.  Sharing nothing with route A but the conditional
    Black formula is the point: on N1 the first frozen literal was wrong at 3.7e-09 and
    only a route that did not share the first one's truncation could see it.
    """
    T, K = float(T), float(K)
    lo, hi = float(tau_lo), min(float(tau_hi), T)
    vals = []
    for lev in range(int(levels)):
        m = int(n) * 2 ** lev
        uu = (np.arange(int(nu)) + 0.5) / int(nu)
        if hi > lo:
            h = (hi - lo) / m
            tq = lo + (np.arange(m) + 0.5) * h
            f = regime_occ_density_series(tq, T, **kw)
            val = regime_cond_call(tq[:, None], uu[None, :], T, K, **kw).mean(axis=1)
            acc = float(h * (f @ val))
        else:
            acc = 0.0
        if float(tau_hi) >= T:
            acc += regime_occ_atom(T, **kw) * float(
                regime_cond_call(np.full(int(nu), T), uu, T, K, **kw).mean())
        vals.append(acc)
    return vals


def regime_moments(T, **kw):
    """Terminal moments of ``(X, tau)``, closed form and exact.

    `E[X(T)] = X0 e^{mu T}` exactly: the shock is mean one and the `-Sigma/2` drift
    compensator is exact conditional on the volatility path, so no occupation-time
    information enters the first moment at all.  The second needs
    `E[e^{Sigma(tau)}]`, which is the chain's own moment generating function at
    `sig_hi^2 - sig_lo^2` and comes from a 2x2 matrix exponential.

    X is carried in its own units rather than in logs, unlike P1: its kurtosis here is 7.87,
    so the sample variance has a relative standard error of 2.6e-03 at a million paths
    against a 6% gate, and the moment gates stay the closed-form control they are
    everywhere else in this programme.
    """
    P = {**REGIME_PARAMS, **kw}
    T = float(T)
    a = float(P["a_res"])
    d2 = P["sig_hi"] ** 2 - P["sig_lo"] ** 2
    m1, m2 = regime_occ_moments(T, 2, **kw)[1:]
    ey2 = ((np.exp(2.0 * a) - 1.0) / (2.0 * a)) / ((np.exp(a) - 1.0) / a) ** 2
    mean_x = P["X0"] * np.exp(P["mu"] * T)
    ex2 = (P["X0"] ** 2 * np.exp(2.0 * P["mu"] * T) * np.exp(P["sig_lo"] ** 2 * T)
           * regime_occ_mgf(d2, T, **kw) * ey2)
    return {"mean_X": float(mean_x), "variance_X": float(ex2 - mean_x ** 2),
            "mean_Y": float(m1), "variance_Y": float(m2 - m1 ** 2)}
