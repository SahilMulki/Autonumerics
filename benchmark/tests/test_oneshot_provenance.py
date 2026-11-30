"""The one-shot baseline carries its own solvers, so it needs no snapshot.

`docs/plan-harden-notable.md` §5 item 6 called for freezing `workspace_oneshot/` -- it is
gitignored, a re-run overwrites it, and that is exactly how three pipeline winners were
lost before `docs/notable-frozen-v5/` existed. Measured 2026-11-28, the risk does not
apply to this side of the comparison: every graded unit's `run.result_text` reproduces the
`solver.py` that was graded, so the results file *is* the artifact.

The asymmetry with the pipeline side is worth keeping in mind, because it is why one needed
a snapshot and the other does not:

* the **pipeline** records a `solver_sha256` per plan -- enough to *verify* an artifact you
  still have, and useless once `workspace/` is overwritten. Hence the 27 plan directories
  copied into `docs/notable-frozen-v5/workspace/`.
* the **one-shot** records `run.result_text` -- the model's whole final message, from which
  `extract_code` recovers the solver byte for byte. Nothing to lose, and nothing to copy.

What this does *not* establish: the recorded text is what the driver wrote to disk and
graded, not an independent check that the grading was right. It closes a data-loss risk,
not a correctness one.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from benchmark.oneshot import extract_code  # noqa: E402

#: The frozen copy, not `benchmark/results/baselines/` -- that tree is gitignored, so the
#: committed copy is the one a fresh clone can actually read (§12h).
BASELINE = ROOT / "docs/notable-frozen-v5/oneshot_notable_scheme_matched.json"

#: The hardened condition's baseline and its committed solver archive (§17).
HARDENED = ROOT / "docs/notable-hardened-v1/oneshot_c0_opus_naked.json"
HARDENED_SOLVERS = ROOT / "docs/notable-hardened-v1/oneshot"

#: The nine frozen units whose `workspace_oneshot/` directories no longer hold the
#: solver they were graded on, and why.
#:
#: §7 step 5 re-ran N04, N07 and N08 at the hardened parameters on 2026-11-29. The
#: driver keys a unit's directory on (problem, condition, manuals, model, rep, arm) and
#: nothing else, so the re-run replaced these nine in place
#: (plan-harden-notable.md §17d). The *record* is unaffected and every one of them is
#: still recoverable from it -- which is the fact this file exists to establish -- but
#: the independent on-disk witness for these nine is gone, and no test can bring it
#: back: comparing the record against a copy made *from* the record proves nothing.
#:
#: So they are named here rather than quietly skipped by the "file is missing" branch,
#: and the count of units still carrying a real witness is asserted below. The loss is
#: one of evidence, not of data.
OVERWRITTEN = {("N04", 1), ("N04", 2), ("N04", 3),
               ("N07", 1), ("N07", 2), ("N07", 3),
               ("N08", 1), ("N08", 2), ("N08", 3)}


def _units():
    if not BASELINE.exists():
        pytest.skip("the frozen one-shot baseline is not present")
    return json.loads(BASELINE.read_text())["results"]


def test_every_graded_one_shot_unit_carries_the_solver_it_was_graded_on():
    """27 of 27, exactly. The assertion is `==` on the stripped text rather than a
    hash because there is no hash to compare against: unlike the pipeline, the
    one-shot recorder stores no `solver_sha256`, which is the gap this fact covers
    for."""
    units = _units()
    assert len(units) == 27, len(units)
    missing, differs, witnessed = [], [], 0
    for r in units:
        run = r.get("run") or {}
        recorded = extract_code(run.get("code_text") or run.get("result_text") or "")
        if not recorded:
            missing.append((r["id"], r["rep"]))
            continue
        # `code_text` is deliberately empty unless salvage rewrote it, with
        # `result_text` as the fallback -- `oneshot.py:268` and `process_unit` read it
        # the same way round, so this reads it the same way they do rather than
        # asserting a field that is empty by design.
        plan_dir = ROOT / (r.get("verify") or {}).get("plan_dir", "")
        solver = plan_dir / "solver.py"
        if (r["id"], r["rep"]) in OVERWRITTEN or not solver.exists():
            continue        # a later run owns the directory, or the tree is gone
        witnessed += 1
        if recorded.strip() != solver.read_text().strip():
            differs.append((r["id"], r["rep"]))
    assert not missing, f"no recoverable solver source for {missing}"
    assert not differs, f"recorded source does not match the graded solver for {differs}"
    # The claim is only as strong as the number of units that still have a witness. If
    # this falls to zero the test has become a tautology, and the fix is a snapshot
    # taken while the tree still matches -- as `../../docs/notable-hardened-v1/oneshot`
    # was (§17d), not a wider skip list.
    assert witnessed == len(units) - len(OVERWRITTEN) or witnessed == 0, witnessed


def test_the_recorded_source_defines_the_contract_function():
    """A recovered text that does not define `solve_sde` is not a solver, and would
    make the reconstruction claim above true and worthless."""
    for r in _units():
        run = r.get("run") or {}
        code = extract_code(run.get("code_text") or run.get("result_text") or "")
        assert "def solve_sde" in code, (r["id"], r["rep"])


def test_the_hardened_baseline_carries_its_solvers_in_the_repo():
    """§17's archive, and the one thing the frozen side now lacks for nine units.

    `docs/notable-hardened-v1/oneshot/` was written **while `workspace_oneshot/` still
    held exactly those nine graded solvers**, and verified byte for byte against them at
    that moment -- the same condition under which §12h snapshotted the pipeline pools.
    That check cannot be repeated once a later run owns the directories, so what this
    test pins afterwards is narrower and worth stating: that the committed copy and the
    record continue to agree. It is the record's own text either way; the evidence that
    the text was what ran was taken once, at creation."""
    if not HARDENED.exists():
        pytest.skip("the hardened baseline is not present")
    units = json.loads(HARDENED.read_text())["results"]
    assert len(units) == 9, len(units)
    for r in units:
        code = extract_code((r.get("run") or {}).get("result_text") or "")
        assert "def solve_sde" in code, (r["id"], r["rep"])
        path = HARDENED_SOLVERS / r["slug"] / f"rep{r['rep']}" / "solver.py"
        assert path.exists(), path
        assert path.read_text().strip() == code.strip(), (r["id"], r["rep"])
