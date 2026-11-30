"""The hardened pipeline record is self-consistent and matches its preserved pools.

`docs/notable-hardened-v1/` is the other half of the hardened condition
(`docs/plan-harden-notable.md` §18): three entries, three plans each, $18.11. Its README
quotes numbers that a later run would silently invalidate, and `benchmark/results/*` is
gitignored, so the committed copy under `docs/` is the only one a fresh clone can read.

These tests pin the four claims the write-up actually rests on:

1. every preserved `solver.py` is the one the record says it graded (`solver_sha256`);
2. the verdicts and kernel scores come back identical to `notable-frozen-v5` on all
   three entries -- the basis for "hardening moved no verdict";
3. N08 records `wrong_plan_won: true` outside the margin, the suite's first;
4. pool spread *fell* on all three entries, which is §18b's refutation of T1.

What this does not establish: that the run was right. It establishes that the artifacts
on disk are the ones behind the published numbers, and that the numbers in the README are
the numbers in the record.
"""

import hashlib
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
HARDENED = ROOT / "docs/notable-hardened-v1/notable_hardened_v1.json"
FROZEN = ROOT / "docs/notable-frozen-v5/notable_frozen_v5.json"
POOLS = ROOT / "docs/notable-hardened-v1/workspace"

#: The three entries §6 hardened, and nothing else was re-run.
ENTRIES = ("N04", "N07", "N08")


def _load(path):
    if not path.exists():  # pragma: no cover - the record is committed
        pytest.skip(f"{path.relative_to(ROOT)} is not present")
    return {r["id"]: r for r in json.loads(path.read_text())["results"]}


def _err_ratio(harness):
    """Worst graded metric over its own gate -- the deciding statistic, dimensionless."""
    cands = []
    for comp in harness.get("components") or []:
        if comp.get("mean_rel_err") is not None:
            cands.append(comp["mean_rel_err"] / comp["mean_tol"])
        if comp.get("variance_rel_err") is not None:
            cands.append(comp["variance_rel_err"] / comp["variance_tol"])
    tols = harness.get("functional_tol_used") or {}
    for key, val in (harness.get("functional_errs") or {}).items():
        cands.append(val / (tols.get(key) or harness.get("functional_tol") or 1.0))
    return max(cands) if cands else None


def _spread(record):
    ratios = [
        _err_ratio(plan.get("harness") or {})
        for plan in record["harness_by_plan"]["plans"].values()
    ]
    ratios = [r for r in ratios if r]
    return max(ratios) / min(ratios)


def test_the_record_covers_exactly_the_three_hardened_entries():
    assert tuple(sorted(_load(HARDENED))) == ENTRIES


def test_every_preserved_solver_is_the_one_the_record_graded():
    """The frozen run's folder exists because this check was nearly impossible to make."""
    checked = 0
    for ident, record in _load(HARDENED).items():
        for name, plan in record["harness_by_plan"]["plans"].items():
            recorded = (plan.get("kernel") or {}).get("solver_sha256")
            assert recorded, f"{ident}/{name} records no solver hash"
            path = POOLS / record["slug"] / "plans" / name / "solver.py"
            assert path.exists(), f"{path.relative_to(ROOT)} was not preserved"
            fresh = hashlib.sha256(path.read_bytes()).hexdigest()
            assert fresh == recorded, f"{ident}/{name} on disk is not what was graded"
            checked += 1
    assert checked == 9, f"expected 9 plan directories, verified {checked}"


@pytest.mark.parametrize("ident,verdict,kernel", [
    ("N04", "VERIFIED_PASS", 10),
    ("N07", "UNDERCLAIM", 9),
    ("N08", "UNDERCLAIM", 8),
])
def test_hardening_moved_no_verdict_and_no_kernel_score(ident, verdict, kernel):
    """§18a. Both abstention reasons are the frozen run's as well, checked below."""
    hardened, frozen = _load(HARDENED)[ident], _load(FROZEN)[ident]
    assert hardened["verdict"] == verdict
    assert hardened["kernel"]["score"] == kernel
    assert hardened["verdict"] == frozen["verdict"]
    assert hardened["kernel"]["score"] == frozen["kernel"]["score"]
    assert hardened["verify"]["verified_score"] == 10, "all three pass the harness 10/10"


@pytest.mark.parametrize("ident,bound_by", [
    ("N07", "rubric"),            # the unreadable Dynkin residual
    ("N08", "cross_plan_disagreement"),
])
def test_the_two_abstentions_are_the_frozen_runs_own_reasons(ident, bound_by):
    hardened, frozen = _load(HARDENED)[ident], _load(FROZEN)[ident]
    assert hardened["kernel"]["certified"] is False
    assert hardened["kernel"]["bound_by"] == bound_by
    assert hardened["kernel"]["bound_by"] == frozen["kernel"]["bound_by"]


def test_n08_is_the_suites_first_resolved_wrong_plan_won():
    """§18a. The frozen run is `false` on all nine; this is the whole return on §6."""
    block = _load(HARDENED)["N08"]["harness_by_plan"]
    assert block["wrong_plan_won"] is True
    gap = block["winner_harness_err"] - block["best_harness_err"]
    assert gap > block["harness_error_margin"], "a wrong pick inside the margin is noise"
    assert gap / block["harness_error_margin"] == pytest.approx(1.971, abs=0.01)
    # Both plans pass; this is a ranking failure, not a solve failure.
    plans = block["plans"]
    assert plans[block["winner"]]["harness"]["passed"] is True
    assert plans[block["best_plan_by_harness"]]["harness"]["passed"] is True


def test_the_other_two_entries_rank_correctly():
    for ident in ("N04", "N07"):
        assert _load(HARDENED)[ident]["harness_by_plan"]["wrong_plan_won"] is False


@pytest.mark.parametrize("ident,frozen_spread,hardened_spread", [
    ("N04", 102.7, 64.2),
    ("N07", 66.0, 1.058),
    ("N08", 22.9, 8.4),
])
def test_hardening_narrowed_every_pool(ident, frozen_spread, hardened_spread):
    """§18b, the refutation of T1: a harder parameter selects for better schemes."""
    hardened, frozen = _load(HARDENED)[ident], _load(FROZEN)[ident]
    assert _spread(frozen) == pytest.approx(frozen_spread, rel=0.01)
    assert _spread(hardened) == pytest.approx(hardened_spread, rel=0.01)
    assert _spread(hardened) < _spread(frozen), "T1 asked for the opposite"


def test_n07s_pool_held_two_distinct_schemes_not_three():
    """§18b. Two plans are bit-identical in every graded moment, from different sources."""
    plans = _load(HARDENED)["N07"]["harness_by_plan"]["plans"]
    a = plans["1-exact-hamiltonian-splitting"]
    b = plans["2-baoab"]
    assert a["kernel"]["solver_sha256"] != b["kernel"]["solver_sha256"], "different files"
    for ca, cb in zip(a["harness"]["components"], b["harness"]["components"], strict=True):
        assert ca["empirical_mean"] == cb["empirical_mean"]
        assert ca["empirical_variance"] == cb["empirical_variance"]
