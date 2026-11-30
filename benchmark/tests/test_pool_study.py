"""`benchmark/pool_study.py` -- the pool-quality replay.

`verifylib/tests/test_pool.py` already tests the checks themselves. What is left to
test here is the *count*: that the 27 committed notable plan directories still produce
the finding set `docs/plan-harden-notable.md` SS12d registers as endpoint 2's baseline,
and that the per-kind breakdown separates the two endpoints the shared `check` slug
runs together. A pre-registered baseline that moves without being noticed is worse
than no baseline, so it is pinned here rather than quoted in prose.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import pool_study  # noqa: E402


def test_the_kind_is_derived_from_the_path_because_the_slug_cannot_separate_them():
    """Every finding `pool.py` returns carries `check: "pool"`, so "nobody sampled
    the declared law" and "two of your three plans are one scheme" arrive under one
    label -- and they are endpoints 2 and 5. The path separates them, and reading it
    out here leaves the graded kernel untouched: re-slugging `pool.py` mid-experiment
    would change the artifacts both arms are compared on."""
    assert pool_study._kind("verification.terminal_law[0]") == "unused-law"
    assert pool_study._kind("verification.generator") == "untractable"
    assert pool_study._kind("plans/1-a + plans/2-b") == "duplicate-scheme"
    assert pool_study._kind("verification.structural_facts[1]") == "boundary-fact"
    assert pool_study._kind("") == "other"


def test_the_notable_corpus_resolves_to_the_committed_snapshot():
    problems = pool_study.corpus_problems("notable")
    assert [pid for pid, _, _, _ in problems] == [f"N0{i}" for i in range(1, 10)]
    for _, slug, directory, arm in problems:
        assert (directory / "problem_spec.json").is_file(), slug
        assert directory.is_relative_to(ROOT / "docs" / "notable-frozen-v5")
        # The arm comes off the frozen record, which is what lets the staging be
        # reconstructed for a run made before `grading.json` existed.
        assert arm == "scheme-matched", slug


def test_the_stage_zero_pool_replay_reproduces_its_registered_baseline():
    """SS12d endpoints 2 and 5: **7 findings over 4 of 9 pools**. Three of them say
    the pool is two schemes wearing three plans -- including N02's, so the suite's
    larger win came out of a two-plan pool -- and three more say a declared transition
    law went unused, two of those on N07, the suite's only loss.

    ``reconstruct=False`` holds this baseline at what the guard said before it could
    read the staging. It is the control for the test below, and it is the number §12d
    registered, so it is kept rather than updated."""
    rows = pool_study.study(pool_study.corpus_problems("notable"), reconstruct=False)
    summary = pool_study.show("test", rows)
    assert summary == {
        "pools": 9, "findings": 7, "dirty_pools": 4,
        "by_check": {"duplicate-scheme": 3, "unused-law": 3, "untractable": 1},
    }
    per_pool = {r["id"]: [f["kind"] for f in r["findings"]] for r in rows}
    assert per_pool["N01"] == ["unused-law", "untractable", "duplicate-scheme"]
    assert per_pool["N02"] == ["duplicate-scheme"]
    assert per_pool["N06"] == ["duplicate-scheme"]
    assert per_pool["N07"] == ["unused-law", "unused-law"]
    # The five the checks have nothing to say about. N05 is the interesting one and
    # the reason endpoint 2 cannot be the only generation metric: its pool ceiling
    # loses to the one-shot, and it reads clean here only because the schema cannot
    # express a Poisson mixture of lognormals, so there is no declaration to find
    # unused (SS11a).
    assert [pid for pid, kinds in per_pool.items() if not kinds] == \
        ["N03", "N04", "N05", "N08", "N09"]


def test_conditioning_on_the_staging_removes_exactly_the_four_false_positives():
    """§13b's verdict, now mechanical. Four of the seven findings asked a pool to
    contain a plan nobody was allowed to write; the conductor read each one, worked out
    that the technique was inadmissible, and declined -- three times recording the same
    reason by hand, because the guard could not see the arm or the route.

    With `grading.json` reconstructed from the frozen run's own recorded arm: **7
    findings over 4 pools becomes 3 over 3**, and the four that go are precisely the
    four §13b classified as false positives."""
    before = pool_study.study(pool_study.corpus_problems("notable"), reconstruct=False)
    after = pool_study.study(pool_study.corpus_problems("notable"))
    summary = pool_study.show("conditioned", after)
    assert summary == {"pools": 9, "findings": 3, "dirty_pools": 3,
                       "by_check": {"duplicate-scheme": 3}}

    def kinds(rows):
        return {r["id"]: [f["kind"] for f in r["findings"]] for r in rows}

    gone = {pid: [k for k in kinds(before)[pid] if k not in kinds(after)[pid]]
            for pid in kinds(before)}
    assert gone["N01"] == ["unused-law", "untractable"]
    assert gone["N07"] == ["unused-law", "unused-law"]
    assert not any(gone[pid] for pid in ("N02", "N03", "N04", "N05", "N06",
                                         "N08", "N09"))
    # What survives is what §13b called real: one duplicate pool at generation (N01)
    # and two created by the refinement loop after the gate had passed (N02, N06).
    assert kinds(after)["N01"] == ["duplicate-scheme"]
    assert [pid for pid, k in kinds(after).items() if k] == ["N01", "N02", "N06"]


def test_the_reconstructed_staging_says_what_it_reconstructed():
    """A replay that silences a finding has to be able to say why it did. Every row
    carries the sidecar it was graded under, so the suppression is attributable rather
    than a count that quietly fell."""
    rows = pool_study.study(pool_study.corpus_problems("notable"))
    by_id = {r["id"]: r["grading"] for r in rows}
    assert by_id["N01"]["ground_truth_kind"] == "pathwise"
    assert by_id["N07"]["ground_truth_kind"] == "exact"
    for pid, entry in by_id.items():
        assert entry["arm"] == "scheme-matched", pid
        assert entry["exact_terminal_law_admissible"] is False, pid
        assert entry["exact_terminal_law_reason"], pid
