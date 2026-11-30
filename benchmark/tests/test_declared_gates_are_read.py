"""Every per-entry gate declaration must reach the thing that uses it.

Six defects were found while staging the `notable-hardened` suite, and four were one
bug repeated: a value the entry *declares* was read from a module constant instead, so
the entry was documented, graded, scored or ranked against the suite default. The four
were the contract footer, the validator's noise report, the exact-law prohibition and
the grading sidecar. This file is the sweep for the rest of the class, written so the
next one fails here rather than in a staged brief or a paid run.

The class is characterised, not enumerated: each test takes a real entry that declares
a tightened gate and asserts the consumer's output *moves* when the declaration moves.
A consumer that ignores the declaration returns the same answer either way, which is
precisely the failure these catch. See docs/plan-harden-notable.md §23.
"""
import copy

import pytest

import benchmark.verify as V
from benchmark.problems import by_slug


def _hardened_moment_entry():
    """An entry declaring both a tightened `var_tol` and a tightened `mean_tol`."""
    return copy.deepcopy(by_slug("sde_aitsahalia_rate_hardened"))


def test_the_vacuity_table_judges_a_gate_against_the_declared_gate():
    """Rule 6 asks whether a constant can answer the gate. Which constants can depends
    on how wide the gate is, so the table must use the entry's own."""
    p = _hardened_moment_entry()
    assert p["var_tol"] == 0.02 and p["mean_tol"] == 0.01, "fixture drifted"

    tight = V.sde_vacuity_table(p)
    assert tight["gates"], "no gates introspected; the fixture no longer exercises this"

    loose = copy.deepcopy(p)
    loose["var_tol"], loose["mean_tol"] = 0.10, 0.05
    wide = V.sde_vacuity_table(loose)

    tols_tight = {k: g["tol"] for k, g in tight["gates"].items() if "tol" in g}
    tols_wide = {k: g["tol"] for k, g in wide["gates"].items() if "tol" in g}
    assert tols_tight, "the table stopped publishing the tolerance it judged against"
    assert tols_tight != tols_wide, (
        "the vacuity table published the same tolerance for a 2%/1% entry as for a "
        "10%/5% one, so it is reading the module constant, not the declaration",
        tols_tight, tols_wide)
    # And the published value is the declared one, not merely *a* different one.
    for key, tol in tols_tight.items():
        expected = 0.01 if key.startswith("mean") else 0.02
        assert tol == pytest.approx(expected), (key, tol, expected)


def test_a_declared_mean_gate_sets_the_functional_default():
    """An entry with no `functional_tol` must fall back to its own mean gate."""
    p = _hardened_moment_entry()
    p.pop("functional_tol", None)
    assert V._functional_tol(p) == pytest.approx(0.01), (
        "an entry hardened to mean_tol=1% was defaulted to the suite's 5% on its "
        "functional values")

    loose = copy.deepcopy(p)
    loose["mean_tol"] = 0.05
    assert V._functional_tol(loose) == pytest.approx(0.05)

    # An explicit `functional_tol` still wins -- the fallback must not become a cap.
    declared = copy.deepcopy(p)
    declared["functional_tol"] = 0.2
    assert V._functional_tol(declared) == pytest.approx(0.2)


def test_the_pathwise_rubric_bands_on_the_declared_gate():
    """Twelve entries declare `pathwise_tol` over a 350x range. Banding on the fixed
    10% scored a solver 158x over its gate as a perfect 10."""
    # M04's gate. At the absolute bands this was 10/10; it is a hard fail.
    assert V.pathwise_score(0.09, 0.00057) == 2, (
        "a solver 158x over its own gate is still scored as perfect")
    # The verdict and the rubric must now agree on which side of the line a solver is.
    for tol in (0.00057, 0.0012, 0.01, 0.02, 0.095, 0.11, 0.2):
        assert V.pathwise_score(tol * 0.5, tol) == 10, tol
        assert V.pathwise_score(tol * 1.5, tol) < 10, tol
    # An entry declaring nothing is scored exactly as before.
    for rel in (0.01, 0.05, 0.09, 0.15, 0.3, 0.7, 1.5):
        assert V.pathwise_score(rel, None) == V.pathwise_score(rel, V.SDE_PATHWISE_TOL)


def test_the_pathwise_rubric_agrees_with_the_verdict_on_every_declared_gate():
    """The score is a rubric, not a gate -- but a 10 next to a FAIL is incoherent."""
    from benchmark.problems import PROBLEMS
    declared = [p for p in PROBLEMS if p.get("pathwise_tol")]
    assert len(declared) >= 12, f"expected >=12 entries declaring pathwise_tol, got {len(declared)}"
    for p in declared:
        tol = V._pathwise_tol(p)
        for mult in (0.1, 0.9, 1.1, 5.0, 50.0):
            rel = tol * mult
            passed = rel < tol
            top = V.pathwise_score(rel, tol) == 10
            assert passed == top, (p["slug"], tol, mult, passed, top)


def test_the_baseline_error_divides_by_the_gate_the_record_applied():
    """`rank_study` reduces a unit to `error / its own gate`. On the moment route the
    gate must come from the record, which carries the tolerance verify.py applied --
    including both a per-entry override and the reference-error widening."""
    import benchmark.rank_study as R

    rec = {"status": "ok",
           "components": [{"component": "X", "variance_rel_err": 0.02,
                           "mean_rel_err": 0.004, "near_zero_mean": False,
                           "variance_tol": 0.02, "mean_tol": 0.01}]}
    # worst of 0.02/0.02 = 1.0 and 0.004/0.01 = 0.4
    assert R._c0_error(rec) == pytest.approx(1.0), (
        "the recorded tolerances were ignored; at the suite defaults this unit would "
        "read 0.2 instead of 1.0, understating a failing baseline 5x")

    # The module constants remain the fallback, so a record written before verify.py
    # recorded its tolerances stays readable.
    legacy = copy.deepcopy(rec)
    for c in legacy["components"]:
        c.pop("variance_tol"), c.pop("mean_tol")
    assert R._c0_error(legacy) == pytest.approx(0.02 / V.SDE_VAR_TOL)


def test_no_sde_gate_constant_is_read_where_a_declaration_exists():
    """A textual backstop on the class: the four fixed sites plus the ones swept.

    Narrow on purpose -- it names the consumers that must consult the entry, and
    asserts each one mentions the declaration. It cannot prove a new consumer reads
    its gate correctly, but it does stop one of these four regressing to the constant.
    """
    import inspect
    for fn, field in ((V.sde_vacuity_table, "mean_tol"),
                      (V._functional_tol, "mean_tol"),
                      (V.pathwise_score, "tol"),
                      (V._pathwise_tol, "pathwise_tol")):
        src = inspect.getsource(fn)
        assert field in src, (fn.__name__, field)


def test_the_deciding_statistic_divides_by_the_gate_the_record_applied():
    """`run.plan_harness_error` is THE deciding statistic: `wrong_plan_won` ranks on
    it and every head-to-head reads it. It hardcoded 0.10/0.05 as literals, which the
    §23 sweep missed because the sweep grepped for the constants' names.

    On H10 (var_tol 0.03, mean_tol 0.01) that understated the statistic 3.3x and moved
    the pass line off 1.0.
    """
    import benchmark.run as R
    p = copy.deepcopy(by_slug("sde_sphere_brownian_hardened"))
    harness = {"status": "ok", "gt_kind": "exact", "components": [
        {"component": "Z", "variance_rel_err": 0.01064, "mean_rel_err": 0.00357,
         "near_zero_mean": False, "variance_tol": 0.03, "mean_tol": 0.01,
         "exact_mean": 0.6, "exact_variance": 0.1}]}
    err, _ = R.plan_harness_error(p, harness)
    assert err == pytest.approx(0.357, abs=1e-3), (
        "the recorded per-entry gates were ignored; at the hardcoded 0.10/0.05 this "
        "reads 0.1064 instead of 0.357", err)

    # 1.0 must be the pass line for an entry with its own gates: an error exactly at
    # the declared tolerance scales to 1.0, not to tol/0.10.
    at_line = {"status": "ok", "gt_kind": "exact", "components": [
        {"component": "Z", "variance_rel_err": 0.03, "near_zero_mean": True,
         "variance_tol": 0.03, "exact_variance": 0.1}]}
    err2, _ = R.plan_harness_error(p, at_line)
    assert err2 == pytest.approx(1.0), ("1.0 is no longer the pass line", err2)

    # The literals remain the fallback for a record with no recorded tolerances.
    legacy = {"status": "ok", "gt_kind": "exact", "components": [
        {"component": "Z", "variance_rel_err": 0.01, "near_zero_mean": True,
         "exact_variance": 0.1}]}
    err3, _ = R.plan_harness_error(p, legacy)
    assert err3 == pytest.approx(0.1)


def test_no_consumer_hardcodes_a_copy_of_the_sde_gate_values():
    """The §23 sweep keyed on the constants' *names*, so a site that copied their
    *values* was invisible to it. This closes that specific hole: the literal pair
    (0.10, 0.05) must not appear as a gate table in the modules that grade or rank.
    """
    import inspect
    import re

    import benchmark.rank_study as RS
    import benchmark.run as R
    for mod in (R, RS):
        src = inspect.getsource(mod)
        # A tuple/dict pairing "variance" with 0.1 and "mean" with 0.05 is the shape
        # this bug took in both modules.
        bad = re.findall(r'"variance",\s*0\.1\b|"mean",\s*0\.05\b'
                         r'|"variance":\s*0\.1\b|"mean":\s*0\.05\b', src)
        # The fallback dicts are allowed, but only named FALLBACK and only alongside a
        # read of the recorded tolerance.
        if bad:
            assert "FALLBACK" in src or "fallback" in src, (mod.__name__, bad)
            assert "variance_tol" in src and "mean_tol" in src, (
                mod.__name__, "hardcoded gates with no read of the recorded ones")
