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
    missing, differs = [], []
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
        if not solver.exists():
            continue        # the live tree may be gone; the record is the artifact
        if recorded.strip() != solver.read_text().strip():
            differs.append((r["id"], r["rep"]))
    assert not missing, f"no recoverable solver source for {missing}"
    assert not differs, f"recorded source does not match the graded solver for {differs}"


def test_the_recorded_source_defines_the_contract_function():
    """A recovered text that does not define `solve_sde` is not a solver, and would
    make the reconstruction claim above true and worthless."""
    for r in _units():
        run = r.get("run") or {}
        code = extract_code(run.get("code_text") or run.get("result_text") or "")
        assert "def solve_sde" in code, (r["id"], r["rep"])
