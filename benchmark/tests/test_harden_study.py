"""The §7-step-2 harness: that the candidate set is the preserved one and that the
parameter patch cannot silently measure the frozen problem.

The *results* of the calibration live in `docs/plan-harden-notable.md` §16 and in the
per-entry comments in `problems.py`. What this file pins is the one way those results
could be wrong without looking wrong: a patch pattern that stops matching (a solver
spells the parameter differently, or the parameter is hardened a second time) would
grade a solver that still carries the frozen value, and its error would read as a
verdict on the hardening.
"""

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "benchmark")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import problems as P  # noqa: E402

from benchmark import harden_study as H  # noqa: E402

#: Where the live spec keeps the parameter each slug's patch rewrites. The patch
#: replacement must equal this, or the study is measuring neither the frozen problem
#: nor the hardened one.
PATCHED_PARAM = {
    "sde_kubo_oscillator": lambda: P.KUBO_PARAMS["sigma"],
    "sde_langevin_baoab": lambda: P.LANGEVIN_PARAMS["omega"],
}


def test_every_notable_entry_has_its_frozen_pool_and_the_one_shot_reps():
    """An entry whose artifacts were not preserved would silently be studied on fewer
    candidates. The two halves come from different places and both are committed: the
    plans from the snapshotted workspace, the one-shot reps from the baseline file's
    recorded final messages."""
    for problem in P.notable_problems():
        labels = [label for label, _ in H.candidates(problem["slug"])]
        plans = [x for x in labels if x.startswith("plan:")]
        reps = [x for x in labels if x.startswith("oneshot:")]
        assert len(plans) == 3, (problem["id"], labels)
        assert len(reps) == 3, (problem["id"], labels)


@pytest.mark.parametrize("slug", sorted(H.PARAM_PATCHES))
def test_the_patch_matches_every_candidate_of_the_slug_it_is_declared_for(slug):
    """A pattern is an alternative spelling, not a requirement, so the rule is that
    each candidate matches at least one of them. The failure this catches is a
    candidate that matches none: it would be graded at the frozen parameter."""
    for label, source in H.candidates(slug):
        _, applied, missed = H.patch(slug, source)
        assert applied and not missed, (slug, label, missed)


@pytest.mark.parametrize("slug", sorted(H.PARAM_PATCHES))
def test_the_patch_carries_the_candidate_to_the_live_spec_value(slug):
    """The patch's replacement is the spec's current value, not a number that was
    current when the patch was written. Hardening the same parameter twice without
    updating the patch is the failure mode, and it is invisible in the output."""
    # Checked as a token rather than by parsing the assignment, because the six
    # candidates spell it four ways, including `A, SIGMA, X0, Y0 = 1.0, 1.0, 1.0, 0.0`
    # where the parameter is the second value on the line. Two conditions together are
    # what make the check meaningful: the live value must appear *after* the patch and
    # must not have been there before, so neither a stale replacement nor a pattern
    # that matched something unrelated passes.
    want = repr(float(PATCHED_PARAM[slug]()))
    for label, source in H.candidates(slug):
        patched, _, _ = H.patch(slug, source)
        assert want in patched, (slug, label, want)
        assert want not in source, (slug, label, want, "already at the hardened value")


def test_a_candidate_that_does_not_carry_the_parameter_is_refused_rather_than_graded():
    """The fail-closed rule, on a source that spells the parameter nowhere. Graded at
    the hardened spec, such a solver would answer the frozen question."""
    slug = sorted(H.PARAM_PATCHES)[0]
    source = "import numpy as np\n\n\ndef solve_sde(num_paths, dt, T, seed=42):\n    pass\n"
    _, applied, missed = H.patch(slug, source)
    assert not applied and missed
    rec = H.grade(P.by_slug(slug), "synthetic", source)
    assert rec["status"] == "patch_miss" and rec["patch_missed"]
    assert "harness_error" not in rec


def test_no_patch_means_no_rewrite_at_all():
    """`--no-patch` is the baseline reading and must leave the source untouched, since
    the baseline is only valid while the spec still carries the frozen parameter."""
    slug = sorted(H.PARAM_PATCHES)[0]
    _, source = H.candidates(slug)[0]
    out, applied, missed = H.patch(slug, source, apply_patches=False)
    assert out == source and not applied and not missed


def test_an_entry_with_no_declared_patch_is_graded_verbatim():
    """A hardening that moves only `T`, `dt`, `num_paths` or a tolerance reaches the
    solver through its arguments, so the absence of a patch is correct rather than an
    omission -- and the entries that have none must not be rewritten."""
    unpatched = [p["slug"] for p in P.notable_problems()
                 if p["slug"] not in H.PARAM_PATCHES]
    unpatched = [sl for sl in unpatched if sl not in H.REPLACED]
    assert len(unpatched) == 7, unpatched
    for slug in unpatched:
        for _label, source in H.candidates(slug):
            out, applied, missed = H.patch(slug, source)
            assert out == source and not applied and not missed


def test_the_one_shot_sources_come_from_the_committed_file_not_the_mutable_tree():
    """The defect §17 found by causing it: `workspace_oneshot/` is gitignored and a
    re-run overwrites a unit's directory in place, keyed on
    (problem, condition, manuals, model, rep, arm). §7 step 5's re-run of N04, N07 and
    N08 therefore replaced their 2026-11-14 artifacts -- after which a study reading
    that tree would have graded the *hardened* answers while reporting the frozen
    comparison. Nothing durable was lost (the baseline file carries each graded
    solver's text), and this pins where the study reads from."""
    frozen = H.candidates("sde_langevin_baoab")
    reps = {label: src for label, src in frozen if label.startswith("oneshot:")}
    assert sorted(reps) == ["oneshot:rep1", "oneshot:rep2", "oneshot:rep3"]
    # The frozen units are the ones written for omega = 4, so none of them can already
    # carry the hardened value -- which is the same property the patch test relies on.
    for label, src in reps.items():
        assert "7.25" not in src, label
        assert "4.0" in src or "4 " in src or "omega" in src, label
    tree = pathlib.Path(H.REPO) / "workspace_oneshot" / "opus" / "sde_langevin_baoab"
    if tree.exists():
        # Present or not, it must not be what `candidates` returned.
        on_disk = sorted(p.read_text() for p in tree.glob("c0-naked/rep*/solver.py"))
        if on_disk and any("7.25" in t for t in on_disk):
            assert not any("7.25" in s for s in reps.values()), (
                "the study is reading the overwritten tree")
