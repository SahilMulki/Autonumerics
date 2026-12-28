"""Follow-up 2 of probe B -- the same sharpness sweep at V5's jump intensity.

V1 and V5 are the SAME process, the same strike and the same gate multiple; the only
difference in `problems.py` is `lam = 0.30` against `lam = 1.50`, and that single
change halves the authored ladder (35.7x -> 18.4x) while collapsing its crude forms
entirely: rule 0b goes 1.4x -> 0.9x, worse than doing nothing, and enumerating with
the paths spread equally across counts goes 5.6x -> 1.1x. V5 was authored as a
NEGATIVE control that came back positive, and its entry text records the conclusion
that rarity is not the mechanism -- exact summability of a discrete latent is.

That makes it the natural second reading of probe B's question. If the bypass is
blocked by the payoff's sharpness, as `probe_smooth.py` measured at `lam T = 0.30`,
then raising the intensity should not unblock it: the smoothness of `g` in `S` is a
property of the payoff and the Gaussian, not of how many jumps arrive. If instead the
crossover MOVES with the intensity, then the obstruction is partly about how much of
the conditional's variation a polynomial has to track across the support, and the
V1 reading does not generalise even inside its own family.

Two things have to move with the intensity and are not free parameters:

* `nmax`. At `lam T = 0.30` the Poisson weight past 14 counts is below 1e-15; at 1.50
  the weight at 15 alone is 7.5e-08, which would truncate the truth above its own
  resolution. 24 puts the discarded tail at 4e-22.
* `s_hi`, the interval the global Legendre basis is mapped onto. V1 uses 7.2, nine
  jumps at their maximum. The same rule at 1.50 -- the smallest count whose Poisson
  tail is under 1e-12 -- gives sixteen, hence 12.8. Leaving it at 7.2 would evaluate
  the basis outside [-1, 1] on exactly the paths that carry the tail.

Everything else is `probe_smooth.main` unchanged: same code path, same payoff family,
same seeds, same reduction, same truth-floor guard. The hinge self-check is against
V5's own frozen literal `_JUMP_HINGE_COMMON`.
"""
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_smooth as PB  # noqa: E402

if __name__ == "__main__":
    PB.main(lam_t=1.50, nmax=24, s_hi=Fraction(64, 5),
            ref_hinge=2.9337076730347006e-01,
            out_name="probe_v5.json",
            label="V5  lam T = 1.50  (sde_jump_series_common)")
