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
