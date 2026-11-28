"""Cross-plan agreement: the second circularity break Path B can earn without D1.

Findings F2. On Path A the winner early-exit is a scheduling economy -- the 10
was measured against a closed form. On Path B the 10 rests on the kernel's own
estimate, and the strongest cheap evidence about the *answer* is whether an
independently written plan of a different method family agrees with it. That is
the standard the harness uses to certify a Route-R reference ("two independent
method families agreeing far below the problem's tolerance"), and the 2026-09-19
KS run had that evidence in hand and threw it away: the FD4 plan certified at 10
differed from the spectral plan at 9 by 7.6% at the grid the problem names.

``cli.py compare <planA> <planB>`` measures the difference and records it here,
in ``<workspace>/agreements.json``. The driver reads the record back on the next
evaluation **against the current hashes of both solver files**, so an entry that
predates an edit to either plan is stale and ignored, and nothing an agent writes
can raise a score: the kernel measured the agreement, the kernel prices it.

Two consequences are priced separately in ``score.py``:

* agreement between plans of *different* ``scheme_family`` within ``tol`` is a
  circularity break (``agreement_is_break``), which a resolved spectral solver --
  whose D1 is structurally ``unresolved`` -- can actually earn;
* disagreement above ``tol`` caps **both** plans at 8. The difference does not
  say which plan is wrong, and capping the higher score would be a guess dressed
  as a rule.

What it does not break: both plans read the same formulator's operator, so a
mis-transcribed equation passes unanimously. The harness is the only
spec-independent check, and REPORT.md must not imply otherwise.
"""

from __future__ import annotations

import json
import os
import time

AGREEMENTS_FILE = "agreements.json"

#: Below this relative difference **on the shared seed**, two plans are one map.
#:
#: Measured, not chosen. Driven by the same Brownian path, two genuinely different
#: discretisations differ by the difference of their discretisation errors, which is
#: a property of the schemes and does not go to zero with the path count. Across
#: every pair in the frozen notable run:
#:
#: ==========================================  ==========================  ==========
#: pair                                        families                    shared diff
#: ==========================================  ==========================  ==========
#: ``sde_sis_epidemic`` 1 vs 2                 strang / strang             **7.2e-15**
#: ``sde_geometric_asian`` 1 vs 2              milstein / exact-transition    4.2e-03
#: ``sde_langevin_baoab`` 1 vs 2               other / implicit               1.3e-02
#: ``sde_sis_epidemic`` 1 vs 3                 strang / implicit              6.0e-02
#: ``sde_three_halves_vol`` 1 vs 3             milstein / implicit            3.0e-01
#: ``sde_three_halves_vol`` 1 vs 2             milstein / implicit            3.1e-01
#: ``sde_langevin_baoab`` 2 vs 3               implicit / euler-maruyama      3.6e-01
#: ==========================================  ==========================  ==========
#:
#: Twelve orders of magnitude separate the duplicate pair from the tightest genuine
#: one -- and that tightest one, Milstein against an exact lognormal transition on
#: the same bridge, is about as close as two *different* schemes get. This bar sits
#: six orders above the duplicate and six below it, which is as far from both ends
#: as a single number can be.
#:
#: Why it is needed. This module's own first paragraph says the standard being
#: imported is "two independent method families agreeing **far below** the problem's
#: tolerance", and the code then judged the agreement against the tolerance alone.
#: `sde_sis_epidemic` certified on Path B through the resulting hole: two solvers
#: with different hashes, different strategies and (at the time) different declared
#: families, agreeing to thirteen significant figures because the two schemes are
#: the same map on that problem to roundoff. An agreement far tighter than either
#: plan's own error is evidence of **duplication**, not of correctness.
DUPLICATE_REL_DIFF_BAR = 1e-9


def is_duplicate_pair(entry) -> bool:
    """Is this recorded comparison two implementations of one map?

    Read from the record rather than recomputed, so it applies to entries written
    before the check existed -- which is the point: the frozen notable run's ledger
    already carries the number that condemns its own circularity break.

    An explicit ``duplicate_pair`` written by a newer ``cli.py compare`` wins. Older
    entries carry ``rel_diff_shared_seed`` and are judged on it. Entries older than
    D6 carry neither, and absence of evidence is not duplication.
    """
    if not isinstance(entry, dict):
        return False
    recorded = entry.get("duplicate_pair")
    if isinstance(recorded, bool):
        return recorded
    shared = entry.get("rel_diff_shared_seed")
    if not isinstance(shared, (int, float)) or isinstance(shared, bool):
        return False
    return 0.0 <= float(shared) < DUPLICATE_REL_DIFF_BAR


def workspace_of(plan_dir):
    """``workspace/<slug>`` for ``workspace/<slug>/plans/<plan>``."""
    return os.path.dirname(os.path.dirname(os.path.abspath(plan_dir)))


def path_for(plan_dir):
    return os.path.join(workspace_of(plan_dir), AGREEMENTS_FILE)


def load(workspace):
    path = os.path.join(workspace, AGREEMENTS_FILE)
    if not os.path.exists(path):
        return []
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return []
    return [e for e in (data if isinstance(data, list) else []) if isinstance(e, dict)]


def record(workspace, entry):
    """Add ``entry``, replacing any earlier one for the same pair. Returns the
    list as written."""
    key = frozenset((entry["a"], entry["b"]))
    kept = [e for e in load(workspace) if frozenset((e.get("a"), e.get("b"))) != key]
    kept.append({**entry, "recorded_at": time.time()})
    with open(os.path.join(workspace, AGREEMENTS_FILE), "w") as fh:
        json.dump(kept, fh, indent=2)
    return kept


def for_plan(plan_dir, *, sha_of):
    """What the record says about ``plan_dir`` **today**.

    ``sha_of(plan_dir) -> hash | None`` is injected so this module stays free of
    the driver. Returns ``{"agreement": True | None, "disagreement": entry | None,
    "entries": [...], "stale": [...]}``. An entry is live only when both solver
    files still hash to what was compared.
    """
    workspace = workspace_of(plan_dir)
    me = os.path.basename(os.path.abspath(plan_dir))
    my_sha = sha_of(plan_dir)
    live, stale, agreement, disagreement = [], [], None, None
    for entry in load(workspace):
        if me not in (entry.get("a"), entry.get("b")):
            continue
        other = entry["b"] if entry.get("a") == me else entry["a"]
        my_key, other_key = ("sha_a", "sha_b") if entry.get("a") == me else ("sha_b", "sha_a")
        other_sha = sha_of(os.path.join(workspace, "plans", other))
        if my_sha is None or entry.get(my_key) != my_sha or entry.get(other_key) != other_sha:
            stale.append({**entry, "why": "a solver.py changed since the comparison"})
            continue
        view = {"other": other, "other_family": entry.get("family_b" if entry.get("a") == me
                                                          else "family_a"),
                "rel_diff": entry.get("rel_diff"), "tol": entry.get("tol"),
                "N": entry.get("N"), "different_family": entry.get("different_family"),
                "agree": entry.get("agree"), "interpolated": entry.get("interpolated"),
                "duplicate_pair": is_duplicate_pair(entry),
                "rel_diff_shared_seed": entry.get("rel_diff_shared_seed")}
        live.append(view)
        # A pair that is one map cannot break its own circularity, however the two
        # plans label themselves. Checked here as well as in `cli.py compare` on
        # purpose: this half is what makes the rule retroactive over a ledger written
        # before the check existed, and a `scheme_family` is a declaration while
        # `rel_diff_shared_seed` is a measurement.
        if (view["agree"] is True and view["different_family"]
                and not view["interpolated"] and not view["duplicate_pair"]):
            agreement = True
        # D6: a disagreement under *either* seeding caps both plans. `cli.compare`
        # already folds the shared-seed verdict into `agree`, so this reads the
        # recorded field for an entry written before D6 and the new field for one
        # written after.
        if (view["agree"] is False or entry.get("agree_shared_seed") is False) and (
                disagreement is None
                or (view["rel_diff"] or 0) > (disagreement["rel_diff"] or 0)):
            disagreement = {**view, "agree": False}
    return {"agreement": agreement, "disagreement": disagreement, "entries": live,
            "stale": stale}
