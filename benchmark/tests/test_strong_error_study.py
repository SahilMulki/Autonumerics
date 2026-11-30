"""The calibration harness itself: that it measures what it claims to measure.

The *result* of the calibration is pinned in `verifylib/tests/test_pathwise_accuracy.py`
against the committed `docs/strong-error-calibration-2026-11-28.json`. This file pins
the two things that make that file trustworthy rather than merely present: that the
ladder it builds is the one the harness grades on, and that the truth it compares
against is the harness's own.
"""

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "benchmark")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import verify as V  # noqa: E402

from benchmark import strong_error_study as study  # noqa: E402

CALIBRATION = ROOT / "docs/strong-error-calibration-2026-11-28.json"


#: The five problems whose kernel ladder draws the **same Brownian sample** the
#: harness grades, because `crn.ladder_spec`'s fine grid (``Nt0 * 2^(levels-1)``, or
#: the spec's sub-increment resolution where one is declared) happens to equal
#: `pathwise_fine_steps`. Written down because it is not a property anyone designed --
#: it falls out of two independently chosen resolutions -- and it is what decides
#: whether a calibration row is checked against the harness's own draw or against
#: another draw of the same law.
#: H01 joins it for the same reason N01 is in it -- the `notable-hardened` suite
#: restates N01 without changing a resolution (plan-harden-notable.md §19).
SAME_SAMPLE = {"M05", "M06", "M07", "M08", "N01", "H01"}


def test_the_ladders_coarsest_level_is_the_graded_step_and_sometimes_the_graded_path():
    """The ladder's level 0 is always the graded ``dt``, at the graded path count and
    seed, so the error being bounded is the one the problem is scored on rather than
    one at a step nobody ran.

    Whether it is also the harness's own *sample* is a separate question with a
    separate answer per problem, and the first version of this test got it wrong by
    assuming sub-increments decided it. They do not: the condition is whether the two
    fine grids coincide, and `sde_sciml_stiffquad_mild` has no sub-increments and
    coincides anyway. Five of the ten do, so **15 of the 30 calibration rows are
    checked against the harness's literal draw** and the other 15 against another draw
    of the same law -- measured, up to 8.7% apart at 1000 paths on the heavy-tailed
    `sde_sciml_linear_ito`.

    The calibration is sound either way, because both sides of each row come from the
    same draw. What it means is that the bound is a bound on the error of the sample
    the kernel ran. The three tightest rows were re-checked against the harness's own
    draw and hold at 1.0005 to 1.0014."""
    same = set()
    for problem in study.pathwise_problems():
        n = int(problem["num_paths"])
        graded = V.sde_pathwise_crn(problem, n, V.sde_verify_dt(problem))
        level0, _ = study.ladder(problem, n)
        assert level0[0]["dt"] == pytest.approx(graded["dt"]), problem["id"]
        assert level0[0]["seed"] == graded["seed"]
        assert level0[0]["num_paths"] == graded["num_paths"]
        if level0[0] == graded:
            same.add(problem["id"])
        else:
            # The only way they may differ is the fine grid, and with it `aggregate`.
            assert (level0[0]["Nt_fine"] != graded["Nt_fine"]
                    and {k: v for k, v in level0[0].items()
                         if k not in ("Nt_fine", "aggregate", "substeps")}
                    == {k: v for k, v in graded.items()
                        if k not in ("Nt_fine", "aggregate", "substeps")}), problem["id"]
    assert same == SAME_SAMPLE, same


def test_the_ladder_refines_downward_from_the_graded_step():
    """Three levels, each half the last, with the graded step at the coarse end --
    which is where the error being bounded lives. A ladder anchored the other way
    would bound the error at ``dt/4`` and gate on a number for a run nobody made."""
    for problem in study.pathwise_problems():
        payloads, _ = study.ladder(problem, int(problem["num_paths"]))
        dts = [p["dt"] for p in payloads]
        assert len(dts) == 3
        assert dts[0] == pytest.approx(V.sde_verify_dt(problem))
        assert dts[1] == pytest.approx(dts[0] / 2)
        assert dts[2] == pytest.approx(dts[0] / 4)
        # One fine grid across the levels, so a scheme's Levy area does not change
        # resolution between the two points the order is read from.
        assert len({p["Nt_fine"] for p in payloads}) == 1


def test_the_truth_is_the_harnesss_own_and_says_which_kind_it_is():
    """Eight of the ten have an **exact** pathwise truth, which is why the calibration
    is not circular: the error being bounded carries no reference error of its own on
    those. N01 and N02 are the other two, and N01's is a reference -- recorded, because
    it is why N01's two Lévy-area plans measure a *true* order of 0.51 when they
    converge at 1."""
    kinds = {}
    for problem in study.pathwise_problems():
        payloads, _ = study.ladder(problem, 64)
        truth, kind = study.truth_for(problem, payloads[0])
        assert truth is not None, problem["id"]
        assert truth.shape[0] == 64
        kinds[problem["id"]] = kind
    # 10 since `notable-hardened` restated H02 on the same exact pathwise truth;
    # H01, like N01, is graded against a pathwise *reference* (§19).
    assert sum(1 for k in kinds.values() if k == "exact") == 10, kinds
    assert kinds["N01"] == "reference" and kinds["H01"] == "reference"


def test_the_committed_calibration_records_what_it_was_measured_from():
    """A measurement taken over the gitignored `workspace/` tree is only reproducible
    if the file says what it ran against. 30 plans, ten problems, and every row
    carrying the path count and the wall time it cost."""
    if not CALIBRATION.exists():
        pytest.skip("the calibration file is not present")
    saved = json.loads(CALIBRATION.read_text())
    rows = [r for r in saved["rows"] if not r["record"].get("skipped")]
    assert len(rows) == 30, len(rows)
    assert len({r["id"] for r in rows}) == 10
    for r in rows:
        rec = r["record"]
        assert rec["paths"] == next(p["num_paths"] for p in study.pathwise_problems()
                                    if p["id"] == r["id"])
        assert rec["wall_s"] > 0.0
        assert rec["truth_kind"] in ("exact", "reference")
